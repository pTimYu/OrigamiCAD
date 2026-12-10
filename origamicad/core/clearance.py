"""Gaps and intersections between the panels of a folded model."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .topology import panels_by_edge
from .triangulation import panel_triangles

if TYPE_CHECKING:
    from .cadder import Cadder

# Every test compares like with like, a product of lengths with the same
# product of the lengths involved, so the result does not depend on the unit.
# Two directions whose squared sine is below this count as parallel.
_PARALLEL = 1e-24


class PanelClearance(NamedTuple):
    """Result of :func:`minimum_panel_clearance`; unpacks like a tuple."""

    gap: float
    closest_pair: tuple[str, str] | None
    clipping: bool


def _cross(a, b) -> np.ndarray:
    """The cross product of two 3-vectors, without np.cross's overhead."""
    return np.array((
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ))


def _point_segment_distance(point, start, end) -> float:
    direction = end - start
    length_squared = float(np.dot(direction, direction))
    if length_squared == 0.0:
        return float(np.linalg.norm(point - start))
    parameter = float(np.dot(point - start, direction) / length_squared)
    parameter = min(1.0, max(0.0, parameter))
    return float(np.linalg.norm(point - (start + parameter * direction)))


def _segment_segment_distance(a0, a1, b0, b1) -> float:
    """Return the shortest distance between two closed 3D segments."""
    da, db, offset = a1 - a0, b1 - b0, a0 - b0
    aa, bb, ab = float(np.dot(da, da)), float(np.dot(db, db)), float(np.dot(da, db))
    a_offset, b_offset = float(np.dot(da, offset)), float(np.dot(db, offset))
    if aa == 0.0:
        return _point_segment_distance(a0, b0, b1)
    if bb == 0.0:
        return _point_segment_distance(b0, a0, a1)

    denominator = aa * bb - ab * ab
    s = (ab * b_offset - bb * a_offset) / denominator if denominator > _PARALLEL * aa * bb else 0.0
    s = min(1.0, max(0.0, s))
    t = (ab * s + b_offset) / bb
    if t < 0.0:
        t = 0.0
        s = min(1.0, max(0.0, -a_offset / aa))
    elif t > 1.0:
        t = 1.0
        s = min(1.0, max(0.0, (ab - a_offset) / aa))
    return float(np.linalg.norm((a0 + s * da) - (b0 + t * db)))


def _point_triangle_distance(point, a, b, c) -> float:
    """Return point-to-triangle distance using Voronoi-region tests."""
    ab, ac = b - a, c - a
    ap = point - a
    d1, d2 = float(np.dot(ab, ap)), float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(ap))

    bp = point - b
    d3, d4 = float(np.dot(ab, bp)), float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(bp))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return float(np.linalg.norm(point - (a + d1 / (d1 - d3) * ab)))

    cp = point - c
    d5, d6 = float(np.dot(ab, cp)), float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(cp))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return float(np.linalg.norm(point - (a + d2 / (d2 - d6) * ac)))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        parameter = (d4 - d3) / (d4 - d3 + d5 - d6)
        return float(np.linalg.norm(point - (b + parameter * (c - b))))

    # The denominator is |ab x ac|^2: zero only for a triangle without area.
    denominator = vc + vb + va
    if abs(denominator) <= _PARALLEL * float(np.dot(ab, ab)) * float(np.dot(ac, ac)):
        return min(
            _point_segment_distance(point, a, b),
            _point_segment_distance(point, b, c),
            _point_segment_distance(point, c, a),
        )
    inverse = 1.0 / denominator
    return float(np.linalg.norm(point - (a + ab * (vb * inverse) + ac * (vc * inverse))))


def _plane_section(distances, along, tolerance, diagonals):
    """Interval where the triangle meets the other plane, and whether it is interior."""
    on_plane = np.abs(distances) <= tolerance
    if all(on_plane):
        return None
    cuts = list(along[on_plane])
    interior = False
    for i in range(3):
        j = i - 1
        if on_plane[i] and on_plane[j]:
            # The intersection follows an edge. A triangulation diagonal is
            # inside the physical panel, while its perimeter is only contact.
            interior = diagonals[i]
        elif not on_plane[i] and not on_plane[j] and (distances[i] < 0) != (distances[j] < 0):
            fraction = distances[i] / (distances[i] - distances[j])
            cuts.append(along[i] + fraction * (along[j] - along[i]))
            interior = True
    return (min(cuts), max(cuts), interior) if cuts else None


def _triangle_contact(first, second, diagonals_a, diagonals_b):
    """Classify the overlap of the two sections along the planes' intersection line."""
    a, b = first - first[0], second - second[0]
    normal_a, normal_b = _cross(a[1], a[2]), _cross(b[1], b[2])
    norm_a, norm_b = np.linalg.norm(normal_a), np.linalg.norm(normal_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return False, False
    normal_a /= norm_a
    normal_b /= norm_b
    axis = _cross(normal_a, normal_b)
    length = np.linalg.norm(axis)
    if length <= 1e-10:
        return False, False  # parallel planes: only the distance is needed
    axis /= length
    extent_a, extent_b = np.max(np.abs(a)), np.max(np.abs(b))
    section_a = _plane_section(
        (first - second[0]) @ normal_b, a @ axis, 1e-10 * extent_a, diagonals_a,
    )
    if section_a is None:
        return False, False
    section_b = _plane_section(
        (second - first[0]) @ normal_a, (second - first[0]) @ axis,
        1e-10 * extent_b, diagonals_b,
    )
    if section_b is None:
        return False, False
    lo_a, hi_a, inside_a = section_a
    lo_b, hi_b, inside_b = section_b
    overlap = min(hi_a, hi_b) - max(lo_a, lo_b)
    tolerance = 1e-10 * min(extent_a, extent_b)
    return bool(overlap >= -tolerance), bool(overlap > tolerance and inside_a and inside_b)


def _triangle_distance(first, second, diagonals_a=(False,) * 3, diagonals_b=(False,) * 3):
    """Return the gap and whether the two panel interiors cross transversely."""
    contact, proper = _triangle_contact(first, second, diagonals_a, diagonals_b)
    if contact:
        return 0.0, proper

    first_edges = [(first[i], first[(i + 1) % 3]) for i in range(3)]
    second_edges = [(second[i], second[(i + 1) % 3]) for i in range(3)]
    distances = [_point_triangle_distance(point, *second) for point in first]
    distances.extend(_point_triangle_distance(point, *first) for point in second)
    distances.extend(
        _segment_segment_distance(a0, a1, b0, b1)
        for a0, a1 in first_edges
        for b0, b1 in second_edges
    )
    return min(distances), False


def _surface_triangles(model: Cadder, surface_id: str) -> list[np.ndarray]:
    """The triangles of one panel, concave or not. Its holes are covered."""
    return list(panel_triangles(surface_id, model._corners(surface_id)))


def _diagonals(triangles):
    """Mark each triangle edge shared by two triangles of this panel."""
    edges = [[frozenset((tuple(tri[i - 1]), tuple(tri[i]))) for i in range(3)]
             for tri in triangles]
    uses = Counter(edge for triangle in edges for edge in triangle)
    return [[uses[edge] == 2 for edge in triangle] for triangle in edges]


def _box_distances(lower_a, upper_a, lower_b, upper_b) -> np.ndarray:
    """Distances between every box of one set and every box of another."""
    separation = np.maximum(
        0.0,
        np.maximum(lower_a[:, None, :] - upper_b[None, :, :], lower_b[None, :, :] - upper_a[:, None, :]),
    )
    return np.sqrt(np.sum(separation * separation, axis=-1))


def _pair_clearance(first, second, limit: float) -> tuple[float, bool]:
    """The gap between two panels' triangles, up to ``limit``, and whether any cross.

    ``first`` and ``second`` are (triangles, lower corners, upper corners, diagonal flags).
    Triangle pairs are tested nearest box first. A pair whose boxes are
    farther apart than the best gap found, or than ``limit``, can neither
    improve the gap nor cross, so the tests stop there; crossing pairs
    have touching boxes and come first. The gap is infinite when no pair
    is within ``limit``.
    """
    triangles_a, lower_a, upper_a, diagonals_a = first
    triangles_b, lower_b, upper_b, diagonals_b = second
    boxes = _box_distances(lower_a, upper_a, lower_b, upper_b)
    best = float("inf")
    for flat in np.argsort(boxes, axis=None, kind="stable"):
        if boxes.flat[flat] > min(best, limit):
            break
        index_a, index_b = divmod(int(flat), boxes.shape[1])
        gap, proper = _triangle_distance(
            triangles_a[index_a], triangles_b[index_b], diagonals_a[index_a], diagonals_b[index_b],
        )
        if proper:
            return 0.0, True
        best = min(best, gap)
    return best, False


def minimum_panel_clearance(model: Cadder) -> PanelClearance:
    """Return the closest non-adjacent panel gap and clipping diagnostic.

    Panels sharing a complete edge are direct hinge/boundary neighbors and
    are excluded because their edge contact is intentional. Panels sharing
    isolated corners are still tested for transverse intersection; their
    permanent point contact is omitted only from the minimum-gap statistic.
    Panels may be concave. Holes count as solid panel. The tests are
    relative to the sizes involved, so the result does not depend on the
    unit: panels drawn in metres give the same answer as in millimetres.

    Returns a :class:`PanelClearance` with ``gap``, ``closest_pair`` (two
    surface IDs, or None), and ``clipping``. It also unpacks as
    ``gap, closest_pair, clipping = minimum_panel_clearance(model)``.
    """
    surface_ids = list(model.surfaces)
    vertices = [set(model._surface_vertices(sid)) for sid in surface_ids]
    neighbors = {sid: set() for sid in surface_ids}
    for panels in panels_by_edge(model).values():
        for sid in panels:
            neighbors[sid].update(panels)
    triangles = [np.asarray(_surface_triangles(model, sid)) for sid in surface_ids]
    pieces = [(parts, parts.min(axis=1), parts.max(axis=1), _diagonals(parts)) for parts in triangles]
    lower = np.array([parts.min(axis=(0, 1)) for parts in triangles])
    upper = np.array([parts.max(axis=(0, 1)) for parts in triangles])

    minimum_gap = float("inf")
    closest_pair: tuple[str, str] | None = None
    clipping = False
    for first in range(len(surface_ids) - 1):
        # The distance between two bounding boxes never exceeds the distance
        # between the panels inside them. A pair whose boxes are farther
        # apart than the best gap so far can neither intersect nor improve
        # that gap, so the exact test is needed only for the remaining pairs.
        separation = np.maximum(
            0.0,
            np.maximum(lower[first] - upper[first + 1:], lower[first + 1:] - upper[first]),
        )
        box_gaps = np.sqrt(np.sum(separation * separation, axis=1))
        for offset in np.flatnonzero(box_gaps <= minimum_gap):
            if box_gaps[offset] > minimum_gap:
                continue
            second = first + 1 + int(offset)
            if surface_ids[second] in neighbors[surface_ids[first]]:
                continue
            common_vertices = vertices[first] & vertices[second]
            # Panels that share a corner touch there, so only crossing counts.
            pair_gap, proper = _pair_clearance(
                pieces[first], pieces[second], 0.0 if common_vertices else minimum_gap,
            )
            clipping = clipping or proper
            if not common_vertices and pair_gap < minimum_gap:
                minimum_gap = pair_gap
                closest_pair = (surface_ids[first], surface_ids[second])

    return PanelClearance(minimum_gap, closest_pair, clipping)
