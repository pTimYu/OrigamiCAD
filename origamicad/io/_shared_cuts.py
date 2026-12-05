"""Post-process straight laser cuts in millimetres.

``merge_shared_cuts`` emits a cut shared by touching parts once,
``remove_gaps`` leaves uncut bridges, and ``chain_segments`` joins cuts that
meet end to end into paths.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import product
import math


_Point = tuple[float, float]
_Segment = tuple[_Point, _Point]
_LineKey = tuple[int, int, int]
_CUT_TOLERANCE_MM = 1e-7
_DIRECTION_TOLERANCE = 1e-7
_NEIGHBOR_BUCKETS = tuple(product((-1, 0, 1), repeat=3))


@dataclass
class _CutLine:
    anchor: _Point
    direction: _Point
    cuts: list[tuple[int, _Segment]] = field(default_factory=list)


def _offset(direction: _Point, origin: _Point, point: _Point) -> float:
    return direction[0] * (point[1] - origin[1]) - direction[1] * (point[0] - origin[0])


def _line_key(direction: _Point, offset: float, offset_bucket: float) -> _LineKey:
    return (
        math.floor(direction[0] / _DIRECTION_TOLERANCE),
        math.floor(direction[1] / _DIRECTION_TOLERANCE),
        math.floor(offset / offset_bucket),
    )


def _find_line(
    buckets: dict[_LineKey, list[_CutLine]],
    key: _LineKey,
    direction: _Point,
    start: _Point,
    end: _Point,
) -> _CutLine | None:
    for di, dj, dk in _NEIGHBOR_BUCKETS:
        for line in buckets.get((key[0] + di, key[1] + dj, key[2] + dk), ()):
            ux, uy = line.direction
            if abs(ux * direction[1] - uy * direction[0]) > _DIRECTION_TOLERANCE:
                continue
            if (
                abs(_offset(line.direction, line.anchor, start)) <= _CUT_TOLERANCE_MM
                and abs(_offset(line.direction, line.anchor, end)) <= _CUT_TOLERANCE_MM
            ):
                return line
    return None


def _project(point: _Point, line: _CutLine) -> float:
    return (
        (point[0] - line.anchor[0]) * line.direction[0]
        + (point[1] - line.anchor[1]) * line.direction[1]
    )


def _unique_intervals(line: _CutLine) -> Iterable[tuple[int, _Segment]]:
    if len(line.cuts) == 1:
        yield line.cuts[0]
        return

    intervals = []
    for index, (start, end) in line.cuts:
        left, right = _project(start, line), _project(end, line)
        reverse = left > right
        if reverse:
            left, right = right, left
            start, end = end, start
        intervals.append((left, -right, index, start, end, reverse))

    covered_until = -math.inf
    covered_end = None
    for left, negative_right, index, start, end, reverse in sorted(intervals):
        right = -negative_right
        if covered_end is not None and left < covered_until:
            if right <= covered_until + _CUT_TOLERANCE_MM:
                continue
            start = covered_end
        covered_until, covered_end = right, end
        yield index, (end, start) if reverse else (start, end)


def _collinear_groups(segments: list[_Segment]) -> list[_CutLine]:
    """Group segments by the straight line they lie on, within tolerance.

    Each group lists ``(index, segment)`` pairs, longest segment first.
    Zero-length segments belong to no group.
    """
    if not segments:
        return []

    origin = segments[0][0]
    extent = max(
        max(abs(point[0] - origin[0]), abs(point[1] - origin[1]))
        for segment in segments
        for point in segment
    )
    # A small change in direction can move the offset of a distant line.
    # Widen the search bucket to account for it, then check each endpoint.
    offset_bucket = _CUT_TOLERANCE_MM + 2.0 * extent * _DIRECTION_TOLERANCE
    buckets: dict[_LineKey, list[_CutLine]] = {}
    lines = []

    lengths = [math.dist(start, end) for start, end in segments]
    # Long segments give the most stable direction for a group of cuts.
    for index in sorted(range(len(segments)), key=lengths.__getitem__, reverse=True):
        start, end = segments[index]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = lengths[index]
        if length == 0.0:
            continue
        direction = dx / length, dy / length
        offset = _offset(direction, origin, start)
        key = _line_key(direction, offset, offset_bucket)
        line = _find_line(buckets, key, direction, start, end)
        if line is None:
            line = _CutLine(start, direction)
            lines.append(line)
            reverse_key = _line_key((-direction[0], -direction[1]), -offset, offset_bucket)
            buckets.setdefault(key, []).append(line)
            buckets.setdefault(reverse_key, []).append(line)
        line.cuts.append((index, (start, end)))
    return lines


def merge_shared_cuts(segments: Iterable[_Segment]) -> list[_Segment]:
    """Deduplicate common cuts in millimetres, keeping adjacent cuts separate."""
    segments = list(segments)
    cuts: list[_Segment | None] = [None] * len(segments)
    for line in _collinear_groups(segments):
        for index, segment in _unique_intervals(line):
            cuts[index] = segment
    return [segment for segment in cuts if segment is not None]


def remove_gaps(segments: Iterable[_Segment], gaps: Iterable[_Segment]) -> list[_Segment]:
    """Cut each gap interval out of every cut on the same straight line.

    The gaps become uncut bridges. Apply this after ``merge_shared_cuts``:
    a bridge on a cut shared by touching parts then stays open, because no
    coincident copy of that cut can fill it again.
    """
    segments = list(segments)
    gaps = [gap for gap in gaps if gap[0] != gap[1]]
    if not segments or not gaps:
        return segments

    pieces = [[segment] for segment in segments]
    for line in _collinear_groups(segments + gaps):
        gap_intervals = sorted(
            _interval(segment, line)
            for index, segment in line.cuts
            if index >= len(segments)
        )
        if not gap_intervals:
            continue
        for index, segment in line.cuts:
            if index < len(segments):
                pieces[index] = _subtract_intervals(segment, line, gap_intervals)
    return [piece for group in pieces for piece in group]


def _interval(segment: _Segment, line: _CutLine) -> tuple[float, float]:
    first, second = _project(segment[0], line), _project(segment[1], line)
    return (first, second) if first <= second else (second, first)


def _subtract_intervals(
    segment: _Segment,
    line: _CutLine,
    gaps: list[tuple[float, float]],
) -> list[_Segment]:
    """Return the pieces of ``segment`` outside the sorted gap intervals."""
    start, end = segment
    first, second = _project(start, line), _project(end, line)
    low, high = min(first, second), max(first, second)
    kept = []
    cursor = low
    for gap_low, gap_high in gaps:
        if gap_high <= cursor + _CUT_TOLERANCE_MM:
            continue
        if gap_low >= high - _CUT_TOLERANCE_MM:
            break
        if gap_low > cursor + _CUT_TOLERANCE_MM:
            kept.append((cursor, gap_low))
        cursor = gap_high
    if cursor < high - _CUT_TOLERANCE_MM:
        kept.append((cursor, high))
    if kept == [(low, high)]:
        return [segment]

    def point_at(position: float) -> _Point:
        if position == first:
            return start
        if position == second:
            return end
        t = (position - first) / (second - first)
        return start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])

    pieces = [(point_at(left), point_at(right)) for left, right in kept]
    if first > second:
        # Keep the direction of the original cut.
        pieces = [(right, left) for left, right in reversed(pieces)]
    return pieces


class _NodeIndex:
    """Identify endpoints that lie within the cut tolerance of each other."""

    def __init__(self, tolerance: float):
        self.tolerance = tolerance
        self.points: list[_Point] = []
        self._cells: dict[tuple[int, int], list[int]] = {}

    def find(self, point: _Point) -> int:
        cell = (
            math.floor(point[0] / self.tolerance),
            math.floor(point[1] / self.tolerance),
        )
        for dx, dy in product((-1, 0, 1), repeat=2):
            for node in self._cells.get((cell[0] + dx, cell[1] + dy), ()):
                if math.dist(self.points[node], point) <= self.tolerance:
                    return node
        self.points.append(point)
        self._cells.setdefault(cell, []).append(len(self.points) - 1)
        return len(self.points) - 1


def chain_segments(segments: Iterable[_Segment]) -> list[tuple[list[_Point], bool]]:
    """Join cuts that meet end to end into ``(points, closed)`` paths.

    A path continues through every point shared by exactly two cuts and
    stops at free ends and junctions. A path that returns to its first point
    is closed and lists that point once. Every cut belongs to one path.
    """
    nodes = _NodeIndex(_CUT_TOLERANCE_MM)
    ends = []
    for start, end in segments:
        first, second = nodes.find(start), nodes.find(end)
        if first != second:
            ends.append((first, second))
    incident: dict[int, list[int]] = defaultdict(list)
    for index, (first, second) in enumerate(ends):
        incident[first].append(index)
        incident[second].append(index)
    used = [False] * len(ends)

    def walk(node: int, index: int) -> tuple[list[_Point], bool]:
        path = [node]
        while True:
            used[index] = True
            first, second = ends[index]
            node = second if first == node else first
            path.append(node)
            if node == path[0] or len(incident[node]) != 2:
                break
            index = next((other for other in incident[node] if not used[other]), None)
            if index is None:
                break
        closed = path[0] == path[-1]
        if closed:
            path.pop()
        return [nodes.points[node] for node in path], closed

    paths = []
    # Open paths start at free ends and junctions; the remaining cuts form loops.
    for node, members in incident.items():
        if len(members) != 2:
            for index in members:
                if not used[index]:
                    paths.append(walk(node, index))
    for index, (first, _) in enumerate(ends):
        if not used[index]:
            paths.append(walk(first, index))
    return paths
