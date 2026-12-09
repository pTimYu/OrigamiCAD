from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Tuple

from .._json import json_ready, read_json, write_json
from .._units import length_unit
from .._validation import finite
from .holes import (
    Hole,
    PanelHole,
    center_from_frame,
    frame_polygon,
    hole_misfit,
    inside_polygon,
    loaded_holes,
    panel_frame,
    position_in_frame,
    read_holes,
)
from .triangulation import outline_problem

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Matplotlib is imported inside the drawing functions, so that importing
# origamicad does not load the plotting stack.

LineKind = Literal["valley", "mountain", "side", "rigid", "construction"]

# Top-level entries of the 2D JSON format. Files written before holes
# belonged to panels also have "hole_punches" and "surface_holes", which the
# readers turn into panel holes, and files written before "attrs" had its own
# entry keep the entries of attrs at the top level, where they are read from.
PATTERN_JSON_KEYS = frozenset({
    "metadata", "points", "lines", "surfaces", "attrs", "hole_punches", "surface_holes",
})

# The "format" entries of the 2D and 3D JSON files' metadata.
PATTERN_FORMAT = "OrigamiCAD 2D"
MODEL_FORMAT = "OrigamiCAD 3D"

# Matplotlib style of every line kind, and the legend labels in legend order.
LINE_STYLES = {
    "valley": {"color": "blue", "linestyle": "--", "linewidth": 1.8},
    "mountain": {"color": "red", "linestyle": "-.", "linewidth": 1.8},
    "side": {"color": "black", "linestyle": "-", "linewidth": 2.2},
    "rigid": {"color": "black", "linestyle": "-", "linewidth": 1.0},
    "construction": {"color": "gray", "linestyle": ":", "linewidth": 1.0},
}
_LINE_LABELS = {
    "side": "Side",
    "valley": "Valley crease",
    "mountain": "Mountain crease",
    "rigid": "Rigid line",
    "construction": "Construction line",
}


def line_style(kind: str) -> dict:
    """Return the drawing style shared by the 2D and 3D previews."""
    try:
        return LINE_STYLES[kind]
    except KeyError:
        raise ValueError(f"Unknown line kind: {kind}") from None


def add_line_legend(ax, kinds) -> None:
    """Add a legend for the line kinds that are present."""
    from matplotlib.lines import Line2D as MplLine2D

    handles = [
        MplLine2D([0], [0], label=label, **LINE_STYLES[kind])
        for kind, label in _LINE_LABELS.items()
        if kind in kinds
    ]
    if handles:
        ax.legend(handles=handles, loc="best")


# Checks of the records read from 2D and 3D JSON data. They raise ValueError
# naming the record, so a damaged file fails when it is loaded rather than
# later, in a drawing, fold, or export.

def _loaded_info(metadata) -> Mapping:
    """The ``metadata`` entry of loaded JSON data."""
    if not isinstance(metadata, Mapping):
        raise ValueError("The data must be a JSON object (a dict).")
    info = metadata.get("metadata", {})
    if not isinstance(info, Mapping):
        raise ValueError("The 'metadata' entry must be a JSON object.")
    return info


def _loaded_table(metadata: Mapping, key: str) -> Mapping:
    table = metadata.get(key, {})
    if not isinstance(table, Mapping):
        raise ValueError(f"The '{key}' entry must be a JSON object.")
    return table


def _loaded_coordinates(point_id, coords, size: int) -> list[float]:
    """A point's ``size`` finite coordinates."""
    if isinstance(coords, (str, bytes)) or not hasattr(coords, "__len__") or len(coords) != size:
        raise ValueError(f"Point '{point_id}' must be a list of {size} coordinates.")
    return [finite(f"Point '{point_id}' coordinate", value) for value in coords]


def _loaded_line(line_id, line, points) -> Tuple[str, str, str]:
    """A loaded line's start, end, and kind; a line without a kind is a side."""
    if not isinstance(line, Mapping) or "start" not in line or "end" not in line:
        raise ValueError(f"Line '{line_id}' needs a start and an end point.")
    start, end, kind = line["start"], line["end"], line.get("kind", "side")
    if not isinstance(kind, str) or kind not in LINE_STYLES:
        raise ValueError(
            f"Line '{line_id}' has the unknown kind {kind!r}. "
            f"Allowed: {', '.join(LINE_STYLES)}."
        )
    for point_id in (start, end):
        if not isinstance(point_id, str) or point_id not in points:
            raise ValueError(f"Line '{line_id}' uses the missing point {point_id!r}.")
    if start == end:
        raise ValueError(f"Line '{line_id}' starts and ends at point '{start}'.")
    return start, end, kind


def _loaded_vertices(surface_id, surface, points) -> List[str]:
    """A loaded surface's vertex IDs: at least 3 distinct existing points."""
    vertices = surface.get("vertices") if isinstance(surface, Mapping) else None
    if not isinstance(vertices, list) or not all(isinstance(pid, str) for pid in vertices):
        raise ValueError(f"Surface '{surface_id}' needs a list of vertex point IDs.")
    if len(vertices) < 3 or len(set(vertices)) != len(vertices):
        raise ValueError(f"Surface '{surface_id}' needs at least 3 distinct vertices.")
    for point_id in vertices:
        if point_id not in points:
            raise ValueError(f"Surface '{surface_id}' uses the missing point '{point_id}'.")
    return list(vertices)


def _check_outline(surface_id, vertices, corners) -> None:
    """Raise ValueError unless a loaded panel's corners outline a panel.

    ``corners`` are the coordinates of ``vertices``, 2 or 3 per point; see
    :func:`outline_problem` for what a panel needs.
    """
    problem = outline_problem(corners, vertices)
    if problem is not None:
        raise ValueError(f"Panel '{surface_id}' {problem}.")


def _loaded_surface_holes(holes, surfaces, points) -> dict:
    """Loaded hole loops: lists of 3 or more existing points per surface."""
    if not isinstance(holes, Mapping):
        raise ValueError("The 'surface_holes' entry must be a JSON object.")
    loaded = {}
    for surface_id, loops in holes.items():
        if surface_id not in surfaces:
            raise ValueError(f"Holes are recorded for the missing surface {surface_id!r}.")
        if not isinstance(loops, list):
            raise ValueError(f"The holes of surface '{surface_id}' must be a list of loops.")
        loaded[surface_id] = []
        for loop in loops:
            if (
                not isinstance(loop, list) or len(loop) < 3
                or not all(isinstance(pid, str) and pid in points for pid in loop)
            ):
                raise ValueError(
                    f"A hole of surface '{surface_id}' needs a loop of at least 3 "
                    "existing points."
                )
            loaded[surface_id].append(list(loop))
    return loaded


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _loaded_hole_records(records) -> list[dict]:
    """Copies of loaded hole-punch records.

    Each record has a string ``id``, a ``center`` of two finite numbers, a
    positive finite ``diameter``, and, if it has ``segments``, an integer
    of at least 3.
    """
    if not isinstance(records, list):
        raise ValueError("The 'hole_punches' entry must be a list.")
    for record in records:
        valid = isinstance(record, Mapping) and isinstance(record.get("id"), str)
        if valid:
            center, diameter = record.get("center"), record.get("diameter")
            valid = (
                isinstance(center, (list, tuple)) and len(center) == 2
                and all(_is_number(value) and math.isfinite(value) for value in center)
                and _is_number(diameter) and math.isfinite(diameter) and diameter > 0.0
                and (
                    "segments" not in record
                    or (type(record["segments"]) is int and record["segments"] >= 3)
                )
            )
        if not valid:
            raise ValueError(
                f"Hole punch record {record!r} needs an id, a center [x, y], a "
                "positive diameter, and, if it has segments, at least 3 of them."
            )
    return copy.deepcopy(records)


def _loaded_attrs(metadata: Mapping, known_keys) -> dict:
    """The ``attrs`` of loaded data, as new data.

    Files written before ``attrs`` had its own entry keep its entries at the
    top level: every entry that is not one of ``known_keys``.
    """
    stored = metadata.get("attrs", {})
    if not isinstance(stored, Mapping):
        raise ValueError("The 'attrs' entry must be a JSON object.")
    attrs = {
        key: copy.deepcopy(value) for key, value in metadata.items() if key not in known_keys
    }
    attrs.update(copy.deepcopy(dict(stored)))
    return attrs


def _loaded_flat_points(metadata: Mapping, points) -> dict:
    """The flat (x, y) coordinates of a 3D file's points, by point ID."""
    flat = {}
    for point_id, coords in _loaded_table(metadata, "flat_points").items():
        if point_id not in points:
            raise ValueError(f"Flat coordinates are given for the missing point {point_id!r}.")
        if isinstance(coords, (str, bytes)) or not hasattr(coords, "__len__") or len(coords) != 2:
            raise ValueError(
                f"The flat coordinates of point '{point_id}' must be a list of 2 numbers."
            )
        flat[point_id] = tuple(
            finite(f"Flat coordinate of point '{point_id}'", value) for value in coords
        )
    return flat


def _loaded_layers(metadata: Mapping, surfaces) -> list[list[str]]:
    """The layers of a 3D file: lists of the panel IDs of each layer."""
    layers = metadata.get("layers", [])
    if not isinstance(layers, list) or not all(
        isinstance(layer, list) and all(isinstance(sid, str) for sid in layer) for layer in layers
    ):
        raise ValueError("The 'layers' entry must be a list of lists of panel IDs.")
    for index, layer in enumerate(layers):
        missing = [sid for sid in layer if sid not in surfaces]
        if missing:
            raise ValueError(f"Layer {index} lists missing panels: {missing[:5]}.")
    return [list(layer) for layer in layers]


def _check_loadable(data: Mapping) -> None:
    """Raise ValueError for data that the readers would refuse.

    The savers run this, so a file that is written can be read back.
    """
    points, surfaces = data["points"], data["surfaces"]
    dimension = data["metadata"]["dimension"]
    for line_id, line in data["lines"].items():
        _loaded_line(line_id, line, points)
    for surface_id, surface in surfaces.items():
        vertices = _loaded_vertices(surface_id, surface, points)
        corners = [points[pid] for pid in vertices]
        _check_outline(surface_id, vertices, corners)
        read_holes(surface_id, surface, corners, dimension)
    _loaded_flat_points(data, points)
    _loaded_layers(data, surfaces)


_AUTO_ID = re.compile(r"(\d+)")


def _next_auto_number(prefix: str, ids) -> int:
    """One more than the largest number in the IDs ``<prefix><number>``."""
    numbers = [
        int(key[len(prefix):]) for key in ids
        if isinstance(key, str) and key.startswith(prefix)
        and _AUTO_ID.fullmatch(key, len(prefix))
    ]
    return max(numbers, default=-1) + 1


# Which kind a stretch keeps when lines of two kinds are drawn along it: the
# higher one. A side line is the edge of one panel, so the lines between two
# panels replace it, and a rigid line only marks the sheet, so a crease drawn
# along it folds there. A valley and a mountain line cannot share a stretch.
_KIND_RANK = {"construction": 0, "side": 1, "rigid": 2, "valley": 3, "mountain": 3}


def _line_entry(line_id, a, b, tol: float) -> tuple:
    """A line's ID, bounding box widened by tol, direction from a to b, and tol."""
    x0, x1 = (a.x, b.x) if a.x < b.x else (b.x, a.x)
    y0, y1 = (a.y, b.y) if a.y < b.y else (b.y, a.y)
    return line_id, x0 - tol, y0 - tol, x1 + tol, y1 + tol, b.x - a.x, b.y - a.y, tol


class _LineGrid:
    """Lines bucketed by the grid cells their bounding boxes cover.

    It finds the lines near a new line while a layout operation adds many
    lines. Each entry is a line's ``_line_entry``, so most lines are ruled
    out without looking them up. Cells are twice as wide as a typical line:
    the median of the first 64 when the grid is built, otherwise the first
    one added. A line that would cover more than ``MAX_CELLS`` cells goes to
    a list that every lookup includes.
    """

    MAX_CELLS = 64

    def __init__(self, entries):
        # The cell size only affects speed, so a sample of widths will do.
        widths = sorted(max(e[3] - e[1], e[4] - e[2]) for e in entries[:64])
        self.size = 2.0 * widths[len(widths) // 2] if widths else None
        self.cells: dict = {}
        self.wide: list = []
        add = self.add
        for entry in entries:
            add(entry)

    def _span(self, x0, y0, x1, y1):
        """The cell index ranges of a box, or None if they are too many."""
        size = self.size
        try:
            i0, i1 = math.floor(x0 / size), math.floor(x1 / size)
            j0, j1 = math.floor(y0 / size), math.floor(y1 / size)
        except (OverflowError, ValueError):  # infinite or undefined coordinates
            return None
        if (i1 - i0 + 1) * (j1 - j0 + 1) > self.MAX_CELLS:
            return None
        return range(i0, i1 + 1), range(j0, j1 + 1)

    def add(self, entry) -> None:
        _, x0, y0, x1, y1, _, _, _ = entry
        size = self.size
        if not size:
            size = self.size = 2.0 * max(x1 - x0, y1 - y0) or None
            if size is None:
                self.wide.append(entry)
                return
        try:
            i0, i1 = math.floor(x0 / size), math.floor(x1 / size)
            j0, j1 = math.floor(y0 / size), math.floor(y1 / size)
        except (OverflowError, ValueError):  # infinite or undefined coordinates
            self.wide.append(entry)
            return
        if (i1 - i0 + 1) * (j1 - j0 + 1) > self.MAX_CELLS:
            self.wide.append(entry)
            return
        cells = self.cells
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                cell = cells.get((i, j))
                if cell is None:
                    cells[i, j] = [entry]
                else:
                    cell.append(entry)

    def near(self, x0, y0, x1, y1) -> Optional[list]:
        """Entries whose cells meet the box, or None to look at every line.

        An entry in several cells is listed once for each.
        """
        if not self.size:
            return list(self.wide)
        span = self._span(x0, y0, x1, y1)
        if span is None:
            return None
        found = list(self.wide)
        cells = self.cells
        for i in span[0]:
            for j in span[1]:
                found.extend(cells.get((i, j), ()))
        return found


@dataclass
class Point2D:
    id: str
    x: float
    y: float


@dataclass
class Line2D:
    id: str
    start: str
    end: str
    kind: LineKind = "side"


@dataclass
class Surface2D:
    """A rigid panel: its corners in order, and the holes punched through it."""

    id: str
    vertices: List[str]
    holes: List[PanelHole] = field(default_factory=list)


class TwoDDrawer:
    """
    2D origami/kirigami pattern drawer.

    Core objects:
        point   -> 2D vertex
        line    -> valley crease, mountain crease, side, rigid line, or construction line
        surface -> rigid physical panel

    Notes:
        - There is no "void" surface type.
        - A void/cavity is represented by simply not adding a surface there.
        - Boundary lines around a void can still be drawn as "side" lines.
        - A hole punch is a circle that belongs to its panel
          (:meth:`add_hole_punch`); it has no points or lines.

    ``unit`` is a supported length unit, stored as its abbreviation ("mm",
    "in", ...). A point added within ``point_tol + rel_tol * max(|x|, |y|)``
    of an existing point is that point. ``point_tol`` is a distance in the
    pattern's unit; the ``rel_tol`` part grows with the distance from the
    origin, as floating-point rounding does, so a pattern far from the
    origin still merges the points it computes twice. Lines are compared
    with the same tolerance, at least 1e-9.
    """

    # Lines this close still overlap when point_tol is zero.
    _MIN_LINE_TOL = 1e-9

    def __init__(self, unit: str = "mm", point_tol: float = 1e-9, rel_tol: float = 1e-12):
        self.unit = unit
        self.point_tol = point_tol
        self.rel_tol = rel_tol

        self.points: Dict[str, Point2D] = {}
        self.lines: Dict[str, Line2D] = {}
        self.surfaces: Dict[str, Surface2D] = {}
        # Data of the pattern family that drew this pattern, such as the
        # hexagon unit cells. It travels with the pattern through conversions,
        # copies, and JSON files; the core does not interpret it.
        self.attrs: dict = {}

        self._point_count = 0
        self._line_count = 0
        self._surface_count = 0
        self._geometry_indexes = None
        self._point_index = None
        self._line_grid = None
        self._undo_log = None
        self._undo_snapshot = None

    @property
    def unit(self) -> str:
        """The length unit, as its abbreviation ("mm", "in", ...)."""
        return self._unit

    @unit.setter
    def unit(self, value) -> None:
        self._unit = length_unit(value)

    @property
    def point_tol(self) -> float:
        """The distance within which two points are one, near the origin."""
        return self._point_tol

    @point_tol.setter
    def point_tol(self, value) -> None:
        self._point_tol = finite("point_tol", value, nonnegative=True)

    @property
    def rel_tol(self) -> float:
        """How much the point tolerance grows per unit of distance from the origin."""
        return self._rel_tol

    @rel_tol.setter
    def rel_tol(self, value) -> None:
        self._rel_tol = finite("rel_tol", value, nonnegative=True)

    def _merge_tolerance(self, x: float, y: float) -> float:
        """How far from (x, y) another point may be and still be the same point."""
        return self._point_tol + self._rel_tol * max(abs(x), abs(y))

    def _line_tolerance(self, a, b) -> float:
        """The tolerance for comparing the line from point a to point b with others."""
        magnitude = max(abs(a.x), abs(a.y), abs(b.x), abs(b.y))
        return max(self._point_tol, self._MIN_LINE_TOL) + self._rel_tol * magnitude

    def _bucket_points(self, width: float):
        """Index every point by square cells of ``width``; None if no width fits."""
        if not (math.isfinite(width) and width > 0.0):
            return None
        buckets = {}
        for order, (pid, point) in enumerate(self.points.items()):
            bucket = self._point_bucket(point.x, point.y, width)
            if bucket is not None:
                buckets.setdefault(bucket, []).append((order, pid))
        return width, buckets

    @contextmanager
    def _all_or_nothing(self):
        """Undo everything a drawing operation did if it raises.

        Drawing operations append points, lines, surfaces, holes of panels,
        and ``attrs`` entries, and may give an existing line another kind,
        which :meth:`add_line` records. Dictionaries and lists keep their
        order, so their sizes say what was appended. Nested operations share
        the outermost record.
        """
        if self._undo_log is not None:
            yield
            return
        self._undo_snapshot = None
        record = (
            len(self.points), len(self.lines), len(self.surfaces),
            {sid: len(surface.holes) for sid, surface in self.surfaces.items()},
            (self._point_count, self._line_count, self._surface_count),
            {key: (value, len(value) if isinstance(value, (list, dict)) else None)
             for key, value in self.attrs.items()},
        )
        self._undo_log = []
        try:
            yield
        except BaseException:
            self._undo(record, self._undo_log)
            raise
        finally:
            self._undo_log = None
            self._undo_snapshot = None

    def _keep_for_undo(self) -> None:
        """Keep a copy to undo from before removing or moving geometry.

        Appends and kind changes are undone from the record alone; an
        operation that removes or moves geometry inside an all-or-nothing
        operation first keeps a copy of the points, lines, and panels.
        """
        if self._undo_log is not None and self._undo_snapshot is None:
            self._undo_snapshot = copy.deepcopy((self.points, self.lines, self.surfaces))

    def _undo(self, record, kinds) -> None:
        num_points, num_lines, num_surfaces, holes, counters, attrs = record
        if self._undo_snapshot is not None:
            self.points, self.lines, self.surfaces = self._undo_snapshot
        for line, kind in reversed(kinds):
            restored = self.lines.get(line.id)
            if restored is not None:
                restored.kind = kind
        for table, size in ((self.points, num_points), (self.lines, num_lines),
                            (self.surfaces, num_surfaces)):
            for key in list(table)[size:]:
                del table[key]
        for sid, count in holes.items():
            if sid in self.surfaces:
                del self.surfaces[sid].holes[count:]
        self._point_count, self._line_count, self._surface_count = counters
        for key in [key for key in self.attrs if key not in attrs]:
            del self.attrs[key]
        for key, (value, size) in attrs.items():
            self.attrs[key] = value
            if isinstance(value, list):
                del value[size:]
            elif isinstance(value, dict):
                for item in list(value)[size:]:
                    del value[item]

    def _set_line_kind(self, line: Line2D, kind: str) -> None:
        """Change a line's kind, noting the old one for an active undo record."""
        if line.kind != kind:
            if self._undo_log is not None:
                self._undo_log.append((line, line.kind))
            line.kind = kind

    @contextmanager
    def batch(self):
        """Draw many things fast, and all or nothing.

        Inside ``with pattern.batch():`` the drawing methods find existing
        points, lines, and panels through indexes built once for the block,
        so adding the thousandth costs about as much as adding the first.
        If the block raises, the pattern is left as it was before it. Blocks
        nest; the outermost decides. Change the pattern only through its
        methods inside a block: the indexes do not see direct edits.
        """
        with self._all_or_nothing(), self._index_geometry():
            yield self

    @contextmanager
    def _index_geometry(self):
        """Index append-only layout construction, then discard the indexes.

        Public geometry stays mutable: later direct dictionary or vertex edits
        are observed by ordinary lookups and by the next layout operation.
        """
        if self._geometry_indexes is not None:
            yield
            return
        self._build_indexes()
        try:
            yield
        finally:
            self._geometry_indexes = None
            self._point_index = None
            self._line_grid = None

    def _reindex(self) -> None:
        """Rebuild the indexes of an active batch after geometry moved or went."""
        if self._geometry_indexes is not None:
            self._build_indexes()

    def _build_indexes(self) -> None:
        line_index, surface_index, entries = {}, {}, []
        points = self.points
        base, rel = max(self._point_tol, self._MIN_LINE_TOL), self._rel_tol
        for lid, line in self.lines.items():
            line_index.setdefault(self._canonical_line_key(line.start, line.end), lid)
            if line.kind != "construction":
                a, b = points.get(line.start), points.get(line.end)
                if a is not None and b is not None:
                    tol = base + rel * max(abs(a.x), abs(a.y), abs(b.x), abs(b.y))
                    entries.append(_line_entry(lid, a, b, tol))
        for sid, surface in self.surfaces.items():
            surface_index.setdefault(self._canonical_surface_key(surface.vertices), sid)
        # Cells as wide as the tolerance of the point farthest from the origin.
        magnitude = max(
            (max(abs(point.x), abs(point.y)) for point in points.values()), default=0.0,
        )
        self._geometry_indexes = line_index, surface_index
        self._point_index = self._bucket_points(self._merge_tolerance(magnitude, 0.0))
        self._line_grid = _LineGrid(entries)

    @staticmethod
    def _point_bucket(x, y, width):
        """Return a spatial cell, or use ordinary lookup for extreme values."""
        scaled_x, scaled_y = x / width, y / width
        if not (math.isfinite(scaled_x) and math.isfinite(scaled_y)):
            return None
        return math.floor(scaled_x), math.floor(scaled_y)

    @classmethod
    def from_metadata(cls, metadata: dict) -> "TwoDDrawer":
        """
        Build a 2D drawer from metadata produced by to_dict() or save_json().

        The data is checked as it is read: a 3D model, coordinates that are
        not finite numbers, unknown line kinds, references to missing
        points or surfaces, panels that are not simple polygons (see
        :meth:`add_surface`), and holes that do not fit in their panels
        raise ValueError. The drawer owns copies of everything it reads, and its
        new IDs continue after the largest ones in the data. In files
        written before holes belonged to panels, the hole punches of panels
        become panel holes, and their outline points and lines are left out.
        """
        info = _loaded_info(metadata)
        if info.get("dimension") == 3 or info.get("format") == MODEL_FORMAT:
            raise ValueError(
                "This is a 3D model, not a 2D pattern. Load it with "
                "Cadder.from_json() or Cadder.from_3d_metadata()."
            )
        drawer = cls(
            unit=info.get("unit", "mm"),
            point_tol=info.get("point_tol", 1e-9),
            rel_tol=info.get("rel_tol", 1e-12),
        )

        for point_id, coords in _loaded_table(metadata, "points").items():
            three = isinstance(coords, list) and len(coords) == 3
            x, y, *z = _loaded_coordinates(point_id, coords, 3 if three else 2)
            if z and z[0] != 0.0:
                raise ValueError(
                    f"Point '{point_id}' has the height z = {z[0]:g}, but a 2D "
                    "pattern is flat. Load 3D models with Cadder.from_json()."
                )
            drawer.points[point_id] = Point2D(point_id, x, y)

        for line_id, line in _loaded_table(metadata, "lines").items():
            start, end, kind = _loaded_line(line_id, line, drawer.points)
            drawer.lines[line_id] = Line2D(line_id, start, end, kind)

        for surface_id, surface in _loaded_table(metadata, "surfaces").items():
            vertices = _loaded_vertices(surface_id, surface, drawer.points)
            _check_outline(
                surface_id, vertices,
                [(drawer.points[pid].x, drawer.points[pid].y) for pid in vertices],
            )
            drawer.surfaces[surface_id] = Surface2D(surface_id, vertices)

        holes, ring_points, ring_lines = loaded_holes(
            metadata,
            {pid: (point.x, point.y) for pid, point in drawer.points.items()},
            {lid: (line.start, line.end) for lid, line in drawer.lines.items()},
            {sid: surface.vertices for sid, surface in drawer.surfaces.items()},
            2,
        )
        for surface_id, panel_holes in holes.items():
            drawer.surfaces[surface_id].holes = panel_holes
        for line_id in ring_lines:
            del drawer.lines[line_id]
        used = {pid for surface in drawer.surfaces.values() for pid in surface.vertices}
        used.update(pid for line in drawer.lines.values() for pid in (line.start, line.end))
        for point_id in ring_points - used:
            del drawer.points[point_id]

        drawer.attrs = _loaded_attrs(metadata, PATTERN_JSON_KEYS)
        drawer._sync_id_counters()

        return drawer

    @classmethod
    def from_json(cls, filename: str) -> "TwoDDrawer":
        """
        Load 2D metadata from JSON and build a TwoDDrawer.

        A 3D model file raises ValueError; load it with ``Cadder.from_json``.
        """
        return cls.from_metadata(read_json(filename))

    def _sync_id_counters(self) -> None:
        """Continue the automatic IDs after the largest ones in use."""
        self._point_count = _next_auto_number("p", self.points)
        self._line_count = _next_auto_number("l", self.lines)
        self._surface_count = _next_auto_number("s", self.surfaces)

    # ------------------------------------------------------------
    # ID helpers
    # ------------------------------------------------------------

    # Automatic IDs skip IDs that are already taken, such as custom ones.

    def _new_point_id(self) -> str:
        while True:
            pid = f"p{self._point_count}"
            self._point_count += 1
            if pid not in self.points:
                return pid

    def _new_line_id(self) -> str:
        while True:
            lid = f"l{self._line_count}"
            self._line_count += 1
            if lid not in self.lines:
                return lid

    def _new_surface_id(self) -> str:
        while True:
            sid = f"s{self._surface_count}"
            self._surface_count += 1
            if sid not in self.surfaces:
                return sid

    # ------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------

    def _check_point_exists(self, point_id: str) -> None:
        if point_id not in self.points:
            raise ValueError(f"Point '{point_id}' does not exist.")

    def _check_line_kind(self, kind: str) -> None:
        if kind not in LINE_STYLES:
            raise ValueError(f"Invalid line kind '{kind}'. Allowed: {set(LINE_STYLES)}")

    @staticmethod
    def _canonical_line_key(start: str, end: str) -> Tuple[str, str]:
        """
        Return a direction-independent key for a line.

        Example:
            ("p0", "p1") and ("p1", "p0") both become ("p0", "p1").
        """
        return tuple(sorted((start, end)))

    @staticmethod
    def _canonical_surface_key(vertices: List[str]) -> Tuple[str, ...]:
        """
        Return an order-independent key for a surface.

        Example:
            ["p0", "p1", "p2"] and ["p2", "p0", "p1"]
            are treated as the same surface.
        """
        return tuple(sorted(vertices))

    @staticmethod
    def _resolve_overlapped_line_kind(
        existing_kind: LineKind,
        new_kind: LineKind,
        line_id: str = "",
    ) -> LineKind:
        """
        Decide the kind of a line drawn again along the same stretch.

        The higher kind stays, whichever is drawn first, in the order
        construction, side, rigid, crease (valley or mountain). A side line
        is the edge of one panel, so a line between two panels drawn along
        it, as where a neighboring panel is attached, replaces it. A rigid
        line only marks the sheet, so a crease drawn along it folds there.
        A valley and a mountain line are an error.
        """
        if existing_kind == new_kind:
            return existing_kind
        existing_rank, new_rank = _KIND_RANK[existing_kind], _KIND_RANK[new_kind]
        if existing_rank != new_rank:
            return existing_kind if existing_rank > new_rank else new_kind
        raise ValueError(
            f"Mountain/valley mismatch: line '{line_id}' is {existing_kind}, but "
            f"the new line with the same endpoints is {new_kind}."
        )

    # ------------------------------------------------------------
    # Find existing objects
    # ------------------------------------------------------------

    def find_point_by_coordinate(
        self,
        x: float,
        y: float,
        tol: Optional[float] = None,
    ) -> Optional[str]:
        """
        Find an existing point with the same coordinate within tolerance.

        Args:
            x: x coordinate.
            y: y coordinate.
            tol: coordinate tolerance. If None, use the pattern's tolerance
                at (x, y), ``point_tol + rel_tol * max(|x|, |y|)``.

        Returns:
            The ID of the first point added within the tolerance; otherwise None.
        """
        automatic = tol is None
        if automatic:
            tol = self._point_tol + self._rel_tol * max(abs(x), abs(y))

        index = self._point_index
        if index is not None and math.isfinite(tol) and tol >= 0.0:
            width, buckets = index
            if automatic and tol > width:
                # Points farther from the origin than the indexed ones have a
                # larger tolerance: index again with cells that fit it.
                index = self._point_index = self._bucket_points(2.0 * tol)
                width, buckets = index
            # One cell more than the tolerance needs covers floating-point
            # rounding at exact tolerance boundaries (e.g. -tiny versus +tol).
            reach = 2 if tol <= width else math.ceil(tol / width) + 1
            bucket = self._point_bucket(x, y, width)
            if bucket is not None and reach <= 4:
                # Nearby cells include points across cell boundaries. Keep the
                # exact circular tolerance and the first inserted match, even
                # when candidates are visited in a different spatial order.
                best = None
                bx, by = bucket
                for ix in range(bx - reach, bx + reach + 1):
                    for iy in range(by - reach, by + reach + 1):
                        for order, pid in buckets.get((ix, iy), ()):
                            if best is not None and order >= best[0]:
                                continue
                            point = self.points[pid]
                            if math.hypot(point.x - x, point.y - y) <= tol:
                                best = order, pid
                return None if best is None else best[1]

        for pid, point in self.points.items():
            distance = math.hypot(point.x - x, point.y - y)

            if distance <= tol:
                return pid

        return None

    def find_line_by_points(self, start: str, end: str) -> Optional[str]:
        """
        Find an existing line with the same two endpoints.

        The direction does not matter:
            start-end is considered the same as end-start.

        Returns:
            Existing line ID if found; otherwise None.
        """
        target_key = self._canonical_line_key(start, end)
        if self._geometry_indexes is not None:
            return self._geometry_indexes[0].get(target_key)

        for lid, line in self.lines.items():
            line_key = self._canonical_line_key(line.start, line.end)

            if line_key == target_key:
                return lid

        return None

    def find_surface_by_vertices(self, vertices: List[str]) -> Optional[str]:
        """
        Find an existing surface with the same vertex set.

        The vertex order does not matter.

        Returns:
            Existing surface ID if found; otherwise None.
        """
        target_key = self._canonical_surface_key(vertices)
        if self._geometry_indexes is not None:
            return self._geometry_indexes[1].get(target_key)

        for sid, surface in self.surfaces.items():
            surface_key = self._canonical_surface_key(surface.vertices)

            if surface_key == target_key:
                return sid

        return None

    # ------------------------------------------------------------
    # Add geometry
    # ------------------------------------------------------------

    def add_point(
        self,
        x: float,
        y: float,
        point_id: Optional[str] = None,
        merge_if_duplicate: bool = True,
    ) -> str:
        """
        Add one 2D point.

        Args:
            x: x coordinate.
            y: y coordinate.
            point_id: optional custom point ID.
            merge_if_duplicate:
                If True, return the existing point ID when another point
                with the same coordinate already exists.
                If False, raise an error when the coordinate is repeated.

        Returns:
            point_id
        """
        try:
            x, y = finite("x", x), finite("y", y)  # refuses booleans and text too
        except ValueError:
            raise ValueError(f"Point coordinates must be finite numbers; got ({x!r}, {y!r}).") from None

        existing_id = self.find_point_by_coordinate(x, y)

        if existing_id is not None:
            if merge_if_duplicate:
                return existing_id

            raise ValueError(
                f"Point coordinate ({x}, {y}) already exists as point '{existing_id}'."
            )

        if point_id is None:
            point_id = self._new_point_id()

        if point_id in self.points:
            raise ValueError(f"Point id '{point_id}' already exists.")

        self.points[point_id] = Point2D(point_id, x, y)
        if self._point_index is not None:
            width, buckets = self._point_index
            bucket = self._point_bucket(x, y, width)
            if bucket is not None:
                buckets.setdefault(bucket, []).append((len(self.points) - 1, point_id))
        return point_id

    def add_line(
        self,
        start: str,
        end: str,
        kind: LineKind = "side",
        line_id: Optional[str] = None,
    ) -> str:
        """
        Add one line segment.

        A line along the stretch of an existing line, even between other
        point IDs, is the same line: it merges, and that line's ID is
        returned. Their kinds combine, and every line along the stretch takes
        the combined kind, the higher one in the order construction, side,
        rigid, crease, whichever was drawn first: a side line is the edge of
        one panel, so the lines between panels replace it, and a rigid line
        only marks the sheet, so a crease drawn along it folds there. A
        valley and a mountain line that share any stretch raise ValueError
        (mountain/valley mismatch). Other lines that share only part of
        their length raise ValueError (length mismatch); construction lines
        may overlap anything. After an error the pattern is unchanged.

        Args:
            start: start point ID.
            end: end point ID.
            kind:
                valley       -> valley crease
                mountain     -> mountain crease
                side         -> exterior boundary edge
                rigid        -> internal rigid line, no folding
                construction -> helper drawing line
            line_id: optional custom line ID.

        Returns:
            line_id
        """
        self._check_point_exists(start)
        self._check_point_exists(end)
        self._check_line_kind(kind)

        if start == end:
            raise ValueError("A line cannot start and end at the same point.")

        existing_line_id = self.find_line_by_points(start, end)

        if existing_line_id is not None:
            existing_line = self.lines[existing_line_id]
            resolved = self._resolve_overlapped_line_kind(
                existing_line.kind, kind, existing_line_id,
            )
            if resolved != existing_line.kind:
                # The line takes the new kind, so compare it again with the
                # lines it overlaps. Lines along the same stretch between
                # other point IDs take the combined kind as well.
                entry, same = self._check_overlap(start, end, resolved, existing_line_id)
                resolved = self._combined_kind(resolved, same)
                if existing_line.kind == "construction":
                    self._index_line(existing_line_id, entry)
                for line in (existing_line, *(self.lines[lid] for lid in same)):
                    self._set_line_kind(line, resolved)
            return existing_line_id

        if kind != "construction":
            entry, same = self._check_overlap(start, end, kind)
            if same:
                combined = self._combined_kind(kind, same)
                for lid in same:
                    self._set_line_kind(self.lines[lid], combined)
                return same[0]

        if line_id is None:
            line_id = self._new_line_id()

        if line_id in self.lines:
            raise ValueError(f"Line id '{line_id}' already exists.")

        self.lines[line_id] = Line2D(line_id, start, end, kind)
        if self._geometry_indexes is not None:
            self._geometry_indexes[0][self._canonical_line_key(start, end)] = line_id
        if kind != "construction":
            self._index_line(line_id, entry)
        return line_id

    def _combined_kind(self, kind: str, line_ids) -> str:
        """The kind that ``kind`` and the kinds of ``line_ids`` combine into."""
        for lid in line_ids:
            kind = self._resolve_overlapped_line_kind(self.lines[lid].kind, kind, lid)
        return kind

    def _overlap(
        self,
        first: Tuple[str, str],
        second: Tuple[str, str],
    ) -> Optional[Tuple[float, float, float, float]]:
        """How two lines overlap: None, or the shared length, both lengths, and tol.

        Two lines overlap when the shorter lies within ``tol`` of the longer
        one and they share more than ``tol`` of it; lines that only meet at
        an end do not overlap. ``tol`` is the larger of the two lines'
        tolerances.
        """
        (a, b), (c, d) = ([self.points[pid] for pid in line] for line in (first, second))
        tol = max(self._line_tolerance(a, b), self._line_tolerance(c, d))
        lengths = (math.hypot(b.x - a.x, b.y - a.y), math.hypot(d.x - c.x, d.y - c.y))
        if lengths[0] < lengths[1]:
            a, b, c, d = c, d, a, b
        length = max(lengths)
        if length <= tol:
            return None
        ux, uy = (b.x - a.x) / length, (b.y - a.y) / length
        along = []
        for point in (c, d):
            dx, dy = point.x - a.x, point.y - a.y
            if abs(dx * uy - dy * ux) > tol:
                return None
            along.append(dx * ux + dy * uy)
        shared = min(length, max(along)) - max(0.0, min(along))
        return (shared, *lengths, tol) if shared > tol else None

    def _check_overlap(
        self,
        start: str,
        end: str,
        kind: str,
        skip: Optional[str] = None,
    ) -> Tuple[tuple, List[str]]:
        """Compare a new line with the lines it overlaps.

        Lines with the same two endpoint IDs are handled by :meth:`add_line`;
        this finds the lines that share a stretch with the new one in any
        other way, leaving out construction lines. A line along the same
        stretch is the same line, and the two kinds combine as for equal
        endpoints. Lines that share only part of their length are a length
        mismatch, or a mountain/valley mismatch for a valley and a mountain
        line. ``skip`` is the line taking this kind. Return the new
        line's ``_line_entry`` and the lines along the same stretch, in the
        order they were added.
        """
        a, b = self.points[start], self.points[end]
        tol = self._line_tolerance(a, b)
        entry = _line_entry(None, a, b, tol)
        _, bx0, by0, bx1, by1, dx, dy, _ = entry
        length2 = dx * dx + dy * dy
        grid = self._line_grid
        candidates = grid.near(bx0, by0, bx1, by1) if grid is not None else None
        if candidates is None:
            candidates = self._line_entries()
        lines, points = self.lines, self.points
        same, partial = [], None
        seen = set()
        for lid, x0, y0, x1, y1, ex, ey, etol in candidates:
            if x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1:
                continue
            # Lines that overlap are parallel: the cross product of their
            # directions is at most 2 tol times the longer length.
            t = etol if etol > tol else tol
            cross = dx * ey - dy * ex
            if cross * cross > 4.04 * t * t * max(length2, ex * ex + ey * ey):
                continue
            if lid in seen:
                continue
            seen.add(lid)
            line = lines.get(lid)
            if (line is None or lid == skip or line.kind == "construction"
                    or line.start not in points or line.end not in points):
                continue
            overlap = self._overlap((start, end), (line.start, line.end))
            if overlap is None:
                continue
            shared, new_length, old_length, pair_tol = overlap
            if max(new_length, old_length) - shared <= pair_tol:
                self._resolve_overlapped_line_kind(line.kind, kind, lid)
                same.append(lid)
            elif {line.kind, kind} == {"valley", "mountain"}:
                raise ValueError(
                    f"Mountain/valley mismatch: the new {kind} line "
                    f"{start}-{end} overlaps {line.kind} line '{lid}'."
                )
            elif partial is None:
                partial = lid, line.kind, overlap
        if partial is not None:
            lid, other, (shared, new_length, old_length, _) = partial
            raise ValueError(
                f"Length mismatch: the new {kind} line {start}-{end} "
                f"(length {new_length:.9g}) overlaps {other} line '{lid}' "
                f"(length {old_length:.9g}) along {shared:.9g} only, leaving "
                f"{max(new_length, old_length) - shared:.3g} unshared; lines "
                "merge only when they are the same line."
            )
        if len(same) > 1:
            order = {lid: index for index, lid in enumerate(lines)}
            same.sort(key=order.__getitem__)
        return entry, same

    def _line_entries(self):
        """The ``_line_entry`` of every line but construction lines."""
        points = self.points
        for lid, line in self.lines.items():
            if line.kind != "construction":
                a, b = points.get(line.start), points.get(line.end)
                if a is not None and b is not None:
                    yield _line_entry(lid, a, b, self._line_tolerance(a, b))

    def _index_line(self, line_id: str, entry) -> None:
        """Enter a line in the index of the layout operation, if one is active."""
        if self._line_grid is not None:
            self._line_grid.add((line_id, *entry[1:]))

    def add_surface(
        self,
        vertices: List[str],
        surface_id: Optional[str] = None,
        auto_boundary: bool = False,
        boundary_kind: LineKind = "side",
    ) -> str:
        """
        Add one polygonal rigid panel.

        If the same surface already exists, the surface is merged instead
        of creating a duplicate. The corners must outline a simple polygon:
        corners that are collinear, so that the panel has no area, and an
        outline that crosses or touches itself raise ValueError. A straight
        corner, one on the line between its neighbours, is fine.

        Args:
            vertices:
                Ordered point IDs. Prefer counterclockwise order.
            surface_id:
                Optional custom surface ID.
            auto_boundary:
                If True, automatically creates boundary lines around the surface.
            boundary_kind:
                Line kind for automatically created boundary lines.

        Returns:
            surface_id
        """
        if len(vertices) < 3:
            raise ValueError("A surface requires at least 3 vertices.")

        if len(set(vertices)) != len(vertices):
            raise ValueError(
                f"Surface vertices contain duplicates: {vertices}"
            )

        for pid in vertices:
            self._check_point_exists(pid)

        self._check_line_kind(boundary_kind)

        existing_surface_id = self.find_surface_by_vertices(vertices)

        if existing_surface_id is not None:
            if auto_boundary:
                self._add_boundary_lines(vertices, boundary_kind)

            return existing_surface_id

        problem = outline_problem(
            [(self.points[pid].x, self.points[pid].y) for pid in vertices], vertices,
        )
        if problem is not None:
            raise ValueError(f"The panel {list(vertices)} {problem}.")

        # A boundary line that is refused takes the new panel away with it.
        with self._all_or_nothing():
            if surface_id is None:
                surface_id = self._new_surface_id()

            if surface_id in self.surfaces:
                raise ValueError(f"Surface id '{surface_id}' already exists.")

            self.surfaces[surface_id] = Surface2D(surface_id, list(vertices))
            if self._geometry_indexes is not None:
                self._geometry_indexes[1][self._canonical_surface_key(vertices)] = surface_id
            if auto_boundary:
                self._add_boundary_lines(vertices, boundary_kind)

        return surface_id

    def _add_boundary_lines(
        self,
        vertices: List[str],
        boundary_kind: LineKind = "side",
    ) -> None:
        """
        Add boundary lines around a polygonal surface, all or none of them.

        Existing overlapped lines are automatically merged by add_line().
        """
        n = len(vertices)

        with self._all_or_nothing():
            for i in range(n):
                self.add_line(
                    vertices[i],
                    vertices[(i + 1) % n],
                    kind=boundary_kind,
                )

    # ------------------------------------------------------------
    # Convenience geometry
    # ------------------------------------------------------------

    def add_triangle(
        self,
        p1: str,
        p2: str,
        p3: str,
        surface_id: Optional[str] = None,
        auto_boundary: bool = False,
    ) -> str:
        """
        Add a triangular rigid panel.
        """
        return self.add_surface(
            [p1, p2, p3],
            surface_id=surface_id,
            auto_boundary=auto_boundary,
        )

    def add_quadrilateral(
        self,
        p1: str,
        p2: str,
        p3: str,
        p4: str,
        surface_id: Optional[str] = None,
        auto_boundary: bool = False,
    ) -> str:
        """
        Add a four-cornered rigid panel, its corners in order.
        """
        return self.add_surface(
            [p1, p2, p3, p4],
            surface_id=surface_id,
            auto_boundary=auto_boundary,
        )

    def add_hole_punch(
        self,
        center: Tuple[float, float],
        diameter: float,
        surface_id: Optional[str] = None,
    ) -> str:
        """Punch a circular hole through a panel; return the panel's ID.

        The hole belongs to its panel: it moves with the panel through
        folding, stacking, and other transformations, and it adds no points
        or lines. Exporters cut it as a circle. Without ``surface_id`` the
        panel is the one the circle lies in. The circle must lie inside the
        panel and apart from the panel's other holes; it may touch them, or
        the panel's edge, at single points, as long as no piece of the panel
        would fall out. Otherwise ValueError names the problem and the
        pattern is left as it was. To cut outside the panels, draw the cut
        with side lines.
        """
        diameter = finite("diameter", diameter, positive=True)
        try:
            cx, cy = center
        except (TypeError, ValueError):
            raise ValueError(f"center must be a pair (x, y); got {center!r}.") from None
        cx, cy = finite("center x", cx), finite("center y", cy)
        if surface_id is None:
            surface_id = self._host_panel(cx, cy, diameter)
        elif surface_id not in self.surfaces:
            raise ValueError(f"Surface '{surface_id}' does not exist.")
        hole = self._fitted_hole(surface_id, cx, cy, diameter)
        self.surfaces[surface_id].holes.append(hole)
        return surface_id

    def remove_surfaces(self, surface_ids) -> None:
        """Cut panels out of the pattern.

        A valley, mountain, or rigid line that a removed panel shared with a
        panel that stays becomes a side line, the cut edge of that panel.
        Lines along edges no panel keeps go, except construction lines, and
        so do points of the removed panels that no panel or line uses any
        more. Holes go with their panels. A missing panel ID raises
        ValueError, and then nothing is removed.
        """
        surface_ids = list(dict.fromkeys(surface_ids))
        missing = [sid for sid in surface_ids if sid not in self.surfaces]
        if missing:
            raise ValueError(f"These panels do not exist: {missing[:5]}.")
        self._keep_for_undo()

        def edges(corners):
            return {tuple(sorted((a, b))) for a, b in zip(corners, corners[1:] + corners[:1])}

        removed_edges, candidates = set(), set()
        for surface_id in surface_ids:
            corners = self.surfaces.pop(surface_id).vertices
            removed_edges |= edges(corners)
            candidates.update(corners)
        uses = {}
        for surface in self.surfaces.values():
            for edge in edges(surface.vertices):
                uses[edge] = uses.get(edge, 0) + 1
        for line_id, line in list(self.lines.items()):
            edge = tuple(sorted((line.start, line.end)))
            if edge not in removed_edges or line.kind == "construction":
                continue
            if uses.get(edge, 0) == 0:
                del self.lines[line_id]
                candidates.update(edge)
            elif uses[edge] == 1 and line.kind != "side":
                line.kind = "side"
        used = {pid for surface in self.surfaces.values() for pid in surface.vertices}
        used.update(pid for line in self.lines.values() for pid in (line.start, line.end))
        for point_id in candidates - used:
            del self.points[point_id]
        self._reindex()

    def transform(
        self,
        *,
        rotation: float = 0.0,
        center: Tuple[float, float] = (0.0, 0.0),
        offset: Tuple[float, float] = (0.0, 0.0),
        mirror: bool = False,
        unit: Literal["deg", "rad"] = "deg",
    ) -> None:
        """Move the whole pattern rigidly.

        Every point is mirrored across the vertical line through ``center``
        when ``mirror`` is true, turned by ``rotation`` counterclockwise
        about ``center``, and shifted by ``offset``. Holes keep their places
        on their panels. Mountain and valley labels stay as they are, so a
        mirrored pattern folds into the mirror image of the shape; exchange
        them as well to fold the same shape from the other side of the sheet.
        """
        if unit not in ("deg", "rad"):
            raise ValueError("unit must be 'deg' or 'rad'.")
        if not isinstance(mirror, bool):
            raise ValueError("mirror must be a boolean.")
        angle = finite("rotation", rotation)
        if unit == "deg":
            angle = math.radians(angle)
        try:
            cx, cy = center
            dx, dy = offset
        except (TypeError, ValueError):
            raise ValueError("center and offset must be pairs (x, y).") from None
        cx, cy = finite("center x", cx), finite("center y", cy)
        dx, dy = finite("offset x", dx), finite("offset y", dy)
        cosine, sine = math.cos(angle), math.sin(angle)
        self._keep_for_undo()
        for point in self.points.values():
            relative_x = point.x - cx
            relative_y = point.y - cy
            if mirror:
                relative_x = -relative_x
            point.x = cx + cosine * relative_x - sine * relative_y + dx
            point.y = cy + sine * relative_x + cosine * relative_y + dy
        self._reindex()

    def _fitted_hole(self, surface_id: str, cx: float, cy: float, diameter: float) -> PanelHole:
        """The hole as it would be added to a panel; ValueError if it does not fit."""
        surface = self.surfaces[surface_id]
        corners = self._corners(surface_id)
        frame = panel_frame(surface_id, corners)
        hole = PanelHole(position_in_frame(frame, (cx, cy)), diameter)
        reason = hole_misfit(
            frame_polygon(frame, corners),
            [(h.position, 0.5 * h.diameter) for h in (*surface.holes, hole)],
        )
        if reason is not None:
            raise ValueError(
                f"Hole punch at ({cx:g}, {cy:g}) with diameter {diameter:g} does not "
                f"fit in panel '{surface_id}': {reason}."
            )
        return hole

    def _host_panel(self, cx: float, cy: float, diameter: float) -> str:
        """The one panel a hole at (cx, cy) lies in and fits in."""
        fits, refusals = [], []
        for surface_id, surface in self.surfaces.items():
            corners = self._corners(surface_id)
            if not inside_polygon((cx, cy), corners):
                continue
            try:
                self._fitted_hole(surface_id, cx, cy, diameter)
            except ValueError as error:
                refusals.append(error)
            else:
                fits.append(surface_id)
        if len(fits) == 1:
            return fits[0]
        if fits:
            raise ValueError(
                f"Hole punch at ({cx:g}, {cy:g}) lies in several panels, {fits[:5]}; "
                "give surface_id."
            )
        if refusals:
            raise refusals[0]
        raise ValueError(
            f"Hole punch at ({cx:g}, {cy:g}) lies in no panel. Give surface_id, or "
            "draw a cut outside the panels with side lines."
        )

    def _corners(self, surface_id: str) -> List[Tuple[float, float]]:
        """A panel's corner coordinates in order."""
        corners = []
        for point_id in self.surfaces[surface_id].vertices:
            point = self.points.get(point_id)
            if point is None:
                raise ValueError(f"Surface '{surface_id}' uses the missing point '{point_id}'.")
            corners.append((point.x, point.y))
        return corners

    def _hole_records(self, surface_id: str) -> List[dict]:
        """A panel's holes as file data: center where it is now, and diameter."""
        holes = self.surfaces[surface_id].holes
        if not holes:
            return []
        frame = panel_frame(surface_id, self._corners(surface_id))
        return [
            {
                "center": [float(value) for value in center_from_frame(frame, hole.position)[:2]],
                "diameter": float(hole.diameter),
            }
            for hole in holes
        ]

    def holes(self) -> List[Hole]:
        """Every hole punch where it is now: its panel, center, and diameter."""
        return [
            Hole(surface_id, tuple(record["center"]), record["diameter"])
            for surface_id in self.surfaces
            for record in self._hole_records(surface_id)
        ]

    # ------------------------------------------------------------
    # Counters / summary
    # ------------------------------------------------------------

    @property
    def num_points(self) -> int:
        return len(self.points)

    @property
    def num_lines(self) -> int:
        return len(self.lines)

    @property
    def num_surfaces(self) -> int:
        return len(self.surfaces)

    @property
    def line_counts(self) -> Dict[str, int]:
        """Number of lines of each kind, including kinds with no lines."""
        counts = dict.fromkeys(LINE_STYLES, 0)
        for line in self.lines.values():
            counts[line.kind] += 1
        return counts

    @property
    def num_creases(self) -> int:
        """Number of valley and mountain lines."""
        counts = self.line_counts
        return counts["valley"] + counts["mountain"]

    def print_summary(self) -> None:
        """
        Print a readable summary of the current pattern.
        """
        line_counts = self.line_counts

        print("Pattern summary")
        print("----------------")
        print(f"Points:             {self.num_points}")
        print(f"Lines:              {self.num_lines}")
        print(f"Surfaces:           {self.num_surfaces}")
        print(f"Creases:            {line_counts['valley'] + line_counts['mountain']}")
        print(f"  Valley creases:   {line_counts['valley']}")
        print(f"  Mountain creases: {line_counts['mountain']}")
        print("")
        print("Line counts:")
        for kind, count in line_counts.items():
            print(f"  {kind}: {count}")

    # ------------------------------------------------------------
    # Query / export
    # ------------------------------------------------------------

    def copy(self) -> "TwoDDrawer":
        """Return an independent copy, like ``ndarray.copy()``."""
        return copy.deepcopy(self)

    def _data(self, attrs: bool) -> dict:
        """The pattern as new plain data, with ``attrs`` as JSON data or without them."""
        data = {
            "metadata": {
                "format": PATTERN_FORMAT,
                "dimension": 2,
                "unit": self.unit,
                "point_tol": self.point_tol,
                "rel_tol": self.rel_tol,
            },
            "points": {
                pid: [float(p.x), float(p.y)]
                for pid, p in self.points.items()
            },
            "lines": {
                lid: {
                    "start": line.start,
                    "end": line.end,
                    "kind": line.kind,
                }
                for lid, line in self.lines.items()
            },
            "surfaces": {
                sid: {"vertices": list(surface.vertices)}
                for sid, surface in self.surfaces.items()
            },
        }
        for sid, record in data["surfaces"].items():
            holes = self._hole_records(sid)
            if holes:
                record["holes"] = holes

        if attrs and self.attrs:
            data["attrs"] = json_ready(self.attrs, "attrs")

        return data

    def to_dict(self) -> dict:
        """
        Convert the pattern into a JSON-friendly dictionary.

        The dictionary is new data: changing it leaves the pattern as it is.
        ``attrs``, when there are any, is its ``"attrs"`` entry. Tuples and
        NumPy arrays in it become lists and NumPy scalars numbers, as in a
        JSON file; other values that JSON cannot hold, and dictionary keys
        that are not strings, raise TypeError. Coordinates that are not
        finite, and anything :meth:`from_metadata` would refuse, such as a
        line to a missing point after a direct edit, raise ValueError, so the
        data can always be read back.
        """
        data = self._data(attrs=True)
        for pid, (x, y) in data["points"].items():
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(
                    f"Point '{pid}' has the coordinates ({x}, {y}); JSON data "
                    "needs finite numbers."
                )
        _check_loadable(data)
        return data

    def save_json(self, filename: str) -> None:
        """
        Save the current pattern as a JSON file.

        Anything :meth:`to_dict` refuses raises before the file is written,
        so an existing file is left as it was.
        """
        write_json(self.to_dict(), filename)

    def to_dxf_string(self, **options) -> str:
        """Convert the current pattern to an ASCII DXF string.

        ``options`` are the keyword options of :meth:`save_dxf`.
        """
        from ..io.dxf_export import dxf_string_from_metadata

        return dxf_string_from_metadata(self._data(attrs=False), **options)

    def save_dxf(self, filename: str, **options):
        """
        Save the current 2D pattern as a DXF file.

        Options (see :func:`origamicad.io.dxf_string_from_metadata`):
        ``include_creases=True``, ``crease_style="dashed"``,
        ``include_construction=False``, ``include_rigid=True``,
        ``include_side=True``, and ``connecting_dots=False``.

        Crease lines are exported on valley/mountain crease layers. Use
        crease_style="dashed" for a CAD linetype, or
        crease_style=["real dashed", dash_length, gap_length] for separate
        continuous LINE entities with gaps at both crease endpoints. Dash and
        gap lengths use the pattern's length unit. Use include_creases=False
        to export only cut/rigid geometry. Set connecting_dots=True to replace
        closed side boundaries with evenly distributed 0.6 mm blank gaps,
        leaving solid cut lines over the remaining approximately 99% of the
        boundary perimeter. DXF output uses a complete AutoCAD 2000 document
        that preserves and declares the pattern's length unit for AutoCAD and
        SolidWorks.
        """
        from ..io.dxf_export import save_dxf

        return save_dxf(self._data(attrs=False), filename, **options)

    # ------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------

    def draw(
        self,
        show_points: bool = False,
        show_point_ids: bool = False,
        show_line_ids: bool = False,
        show_surface_ids: bool = False,
        equal_axis: bool = True,
        figsize: Tuple[float, float] = (10, 10),
        *,
        save_path: Optional[str] = None,
        dpi: int = 300,
        show: bool = True,
    ) -> Tuple["Figure", "Axes"]:
        """
        Draw the 2D pattern using matplotlib and return ``(fig, ax)``.

        Args:
            save_path:
                If given, save the figure there with fig.savefig(), creating
                missing folders.
            dpi:
                Image resolution of the saved figure.
            show:
                If True, call plt.show(). Pass False to keep the figure open
                for further changes, or to draw without a display; the caller
                then owns the figure and closes it with plt.close(fig).
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PatchCollection, PolyCollection
        from matplotlib.patches import Circle

        fig, ax = plt.subplots(figsize=figsize)

        def xy(point_id):
            point = self.points[point_id]
            return point.x, point.y

        # Surfaces first: every surface is a rigid physical panel, tinted from
        # the color cycle. Panels, outlines, and each line kind are drawn as
        # one collection each instead of one artist per panel and line.
        polygons = [
            [xy(pid) for pid in surface.vertices] for surface in self.surfaces.values()
        ]
        if polygons:
            ax.add_collection(PolyCollection(
                polygons, alpha=0.15, edgecolors="none", zorder=1,
                facecolors=[f"C{index % 10}" for index in range(len(polygons))],
            ))
            ax.add_collection(LineCollection(
                [polygon + polygon[:1] for polygon in polygons],
                colors="black", linewidths=0.8, zorder=2,
            ))
        if show_surface_ids:
            for surface, polygon in zip(self.surfaces.values(), polygons):
                cx, cy = (sum(values) / len(polygon) for values in zip(*polygon))
                ax.text(cx, cy, surface.id, ha="center", va="center")

        # Hole punches: white disks with the outline of a side line, above
        # the panel tint and below the lines.
        holes = self.holes()
        if holes:
            side = LINE_STYLES["side"]
            ax.add_collection(PatchCollection(
                [Circle(hole.center, hole.diameter / 2.0) for hole in holes],
                facecolors="white", edgecolors=side["color"],
                linewidths=side["linewidth"], zorder=1.5,
            ))

        # Draw lines
        segments = {}
        for line in self.lines.values():
            p0, p1 = xy(line.start), xy(line.end)
            segments.setdefault(line.kind, []).append((p0, p1))
            if show_line_ids:
                ax.text(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), line.id, fontsize=8)
        for kind, kind_segments in segments.items():
            style = line_style(kind)
            ax.add_collection(LineCollection(
                kind_segments, colors=style["color"], linestyles=style["linestyle"],
                linewidths=style["linewidth"], zorder=2,
            ))

        # Draw points
        if show_points and self.points:
            ax.scatter(
                [point.x for point in self.points.values()],
                [point.y for point in self.points.values()],
                s=20, color="black",
            )
            if show_point_ids:
                for point in self.points.values():
                    ax.text(
                        point.x, point.y, f" {point.id}",
                        fontsize=8, ha="left", va="bottom",
                    )

        ax.autoscale_view()
        if equal_axis:
            ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel(f"x [{self.unit}]")
        ax.set_ylabel(f"y [{self.unit}]")
        ax.grid(True, alpha=0.3)
        add_line_legend(ax, set(segments))

        if save_path is not None:
            save_path = Path(save_path).expanduser()
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi)

        if show:
            plt.show()
        return fig, ax
