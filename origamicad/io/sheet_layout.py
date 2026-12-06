"""Nest flat origami patterns on rectangular stock for DXF export."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path

from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import polygonize, unary_union

from .._validation import finite, integer
from ..core.two_d_drawer import TwoDDrawer
from ._shared_cuts import chain_segments, merge_shared_cuts, remove_gaps
from ._sheet_packing import pack_sheet
from ._units import mm_per_unit
from .dxf_export import (
    _CONNECTING_DOT_COVERAGE,
    _CONNECTING_DOT_LENGTH_MM,
    CreaseStyle,
    _add_circle_entity,
    _add_line_entities,
    _add_line_entity,
    _add_polyline_entity,
    _document_string,
    _finite_xy,
    _loop_gap_segments,
    _new_document,
    _parse_crease_style,
    hole_circles,
)


_DEFAULT_ROTATIONS = (0.0, 90.0, 180.0, 270.0)
_DEFAULT_SHEET_CREASE_STYLE = ("real dashed", 2.0, 2.0)
_OUTLINE_TOLERANCE_MM = 1e-8
# Seen from the other face of the stock, every mountain fold is a valley fold.
_FLIPPED_KIND = {"mountain": "valley", "valley": "mountain"}
_SHEET_LAYER = "SHEET"
_SHEET_COLOR = 3
_Point = tuple[float, float]
_Segment = tuple[_Point, _Point]


@dataclass(frozen=True)
class SheetPattern:
    """A named flat drawing or its 2D metadata, with an optional copy limit.

    A non-negative integer requests that many copies. Zero skips the pattern.
    ``None`` fills available space after the numbered requests, taking turns
    among fill patterns.
    """

    name: str
    pattern: TwoDDrawer | dict
    quantity: int | None = None


@dataclass(frozen=True)
class SheetPlacement:
    """Transform for one copy from source coordinates converted to millimetres.

    A ``flipped`` copy lies face-down: negate the source x coordinate first
    and exchange its mountain and valley creases, so the copy folds into the
    same part with the back of the stock facing up. Then rotate
    counterclockwise about the source origin and add the translation.
    Bounds are ``(xmin, ymin, xmax, ymax)`` in sheet coordinates.
    """

    name: str
    rotation_deg: float
    translation_mm: _Point
    bounds_mm: tuple[float, float, float, float]
    flipped: bool = False


@dataclass(frozen=True)
class _PatternGeometry:
    outline: Polygon | MultiPolygon
    segments: tuple[tuple[str, _Segment], ...]
    quantity: int | None
    # Hole punches as (center, radius), cut as circles.
    circles: tuple[tuple[_Point, float], ...] = ()


@dataclass(frozen=True)
class SheetLayout:
    """Placements on a sheet with origin at its lower-left corner."""

    width_mm: float
    height_mm: float
    margin_mm: float
    spacing_mm: float
    placements: tuple[SheetPlacement, ...]
    _patterns: dict[str, _PatternGeometry] = field(repr=False, compare=False)

    @property
    def counts(self) -> dict[str, int]:
        """Copies placed per pattern, including patterns with zero copies."""
        placed = Counter(placement.name for placement in self.placements)
        return {name: placed[name] for name in self._patterns}

    @property
    def unplaced(self) -> dict[str, int]:
        """Outstanding copies for patterns with a finite requested quantity."""
        counts = self.counts
        return {
            name: pattern.quantity - counts[name]
            for name, pattern in self._patterns.items()
            if pattern.quantity is not None and counts[name] < pattern.quantity
        }

    @property
    def utilization(self) -> float:
        """Fraction of the full sheet occupied by footprints, including voids."""
        area = sum(
            self._patterns[name].outline.area * count for name, count in self.counts.items()
        )
        return area / (self.width_mm * self.height_mm)

    def save_dxf(
        self,
        filename: str | Path,
        *,
        include_creases: bool = True,
        crease_style: CreaseStyle = _DEFAULT_SHEET_CREASE_STYLE,
        include_rigid: bool = False,
        allow_partial: bool = False,
        connecting_dots: bool = False,
        join_cuts: bool = False,
        include_sheet_outline: bool = False,
    ) -> Path:
        """Write a millimetre DXF with cut, crease, and optional rigid layers.

        Creases default to separate 2 mm DXF line segments with 2 mm gaps
        between them. Use ``crease_style=("real dashed", dash_mm, gap_mm)``
        to change the lengths. Hole cuts are preserved, and a common cut
        between touching patterns is emitted once. Use ``allow_partial`` to
        export a layout with outstanding numbered requests.

        ``connecting_dots=True`` leaves 0.6 mm uncut bridges on the outer
        contour of every copy, about 1% of its perimeter, so the parts stay
        attached to the stock. Cavity and hole-punch cuts stay continuous.
        ``join_cuts=True`` writes connected cuts as LWPOLYLINE paths instead
        of separate LINE entities. ``include_sheet_outline=True`` draws the
        stock rectangle on a separate ``SHEET`` layer that is not a cut.
        """
        for name, value in (
            ("connecting_dots", connecting_dots),
            ("join_cuts", join_cuts),
            ("include_sheet_outline", include_sheet_outline),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean.")
        unplaced = self.unplaced
        if unplaced and not allow_partial:
            missing = ", ".join(f"{name} ({count})" for name, count in unplaced.items())
            raise ValueError(f"The layout is missing requested copies: {missing}.")
        if not self.placements:
            raise ValueError("No patterns fit on the sheet.")
        crease_spec = _parse_crease_style(crease_style)

        included_kinds = {"side"}
        if include_creases:
            included_kinds.update(("valley", "mountain"))
        if include_rigid:
            included_kinds.add("rigid")
        cuts: list[_Segment] = []
        circles: list[tuple[_Point, float]] = []
        marks: list[tuple[str, _Segment]] = []
        gaps: list[_Segment] = []
        outline_gaps: dict[str, list[_Segment]] = {}
        for placement in self.placements:
            transform = _placement_transform(placement)
            pattern = self._patterns[placement.name]
            for kind, (start, end) in pattern.segments:
                if kind not in included_kinds:
                    continue
                segment = transform(start), transform(end)
                if kind == "side":
                    cuts.append(segment)
                else:
                    if placement.flipped:
                        kind = _FLIPPED_KIND.get(kind, kind)
                    marks.append((kind, segment))
            circles.extend((transform(center), radius) for center, radius in pattern.circles)
            if connecting_dots:
                if placement.name not in outline_gaps:
                    outline_gaps[placement.name] = _outline_gaps(pattern.outline)
                gaps.extend(
                    (transform(start), transform(end))
                    for start, end in outline_gaps[placement.name]
                )

        if self.spacing_mm == 0.0:
            cuts = merge_shared_cuts(cuts)
        # Bridges are cut out after merging so a shared cut cannot fill them.
        cuts = remove_gaps(cuts, gaps)

        document = _new_document(
            "mm",
            crease_spec,
            include_creases=include_creases,
            include_construction=False,
            include_rigid=include_rigid,
            include_side=True,
        )
        modelspace = document.modelspace()
        if join_cuts:
            for points, closed in chain_segments(cuts):
                _add_polyline_entity(modelspace, points, "side", crease_spec, closed=closed)
        else:
            for start, end in cuts:
                _add_line_entity(modelspace, start, end, "side", crease_spec)
        for center, radius in circles:
            _add_circle_entity(modelspace, center, radius, "side", crease_spec)
        for kind, (start, end) in marks:
            _add_line_entities(modelspace, start, end, kind, crease_spec)
        if include_sheet_outline:
            document.layers.add(_SHEET_LAYER, color=_SHEET_COLOR, linetype="CONTINUOUS")
            modelspace.add_lwpolyline(
                [
                    (0.0, 0.0),
                    (self.width_mm, 0.0),
                    (self.width_mm, self.height_mm),
                    (0.0, self.height_mm),
                ],
                close=True,
                dxfattribs={
                    "layer": _SHEET_LAYER,
                    "color": _SHEET_COLOR,
                    "linetype": "CONTINUOUS",
                },
            )

        path = Path(filename)
        path.write_text(_document_string(document), encoding="ascii", newline="")
        return path


def layout_sheet(
    patterns: Sequence[SheetPattern],
    width_mm: float,
    height_mm: float,
    *,
    margin_mm: float = 0.0,
    spacing_mm: float = 0.0,
    rotations_deg: Sequence[float] = _DEFAULT_ROTATIONS,
    allow_flip: bool = True,
) -> SheetLayout:
    """Find a compact, non-overlapping layout using the actual cut outlines.

    Sheet size, edge margin, and inter-pattern spacing are in millimetres.
    Inter-pattern spacing defaults to zero. The search can flip copies
    face-down: a flipped copy is mirrored and its mountain and valley creases
    are exchanged, so it folds into the same part with the back of the stock
    facing up. Set ``allow_flip=False`` to keep every copy face-up.
    Each drawing can declare its own supported length unit and is converted
    to millimetres before layout. Each needs a closed outer ``side`` contour.
    Cavities and punch holes are reserved within the footprint. The search is
    heuristic and reports any unplaced numbered copies on the result.
    """
    width_mm = finite("width_mm", width_mm, positive=True)
    height_mm = finite("height_mm", height_mm, positive=True)
    margin_mm = finite("margin_mm", margin_mm, nonnegative=True)
    spacing_mm = finite("spacing_mm", spacing_mm, nonnegative=True)
    if not isinstance(allow_flip, bool):
        raise ValueError("allow_flip must be a boolean.")
    if 2.0 * margin_mm >= min(width_mm, height_mm):
        raise ValueError("margin_mm must leave a positive usable sheet width and height.")
    rotations = tuple(dict.fromkeys(
        finite("rotation angle", angle) % 360 for angle in rotations_deg
    ))
    if not rotations:
        raise ValueError("At least one rotation angle is required.")

    geometries = {}
    for request in patterns:
        if not isinstance(request, SheetPattern):
            raise TypeError("patterns must contain SheetPattern objects.")
        if not isinstance(request.name, str) or not request.name.strip():
            raise ValueError("Each sheet pattern must have a non-empty name.")
        if request.name in geometries:
            raise ValueError(f"Sheet pattern name {request.name!r} is duplicated.")
        geometries[request.name] = _prepare_pattern(request)
    if not geometries:
        raise ValueError("At least one sheet pattern is required.")

    names = tuple(geometries)
    packed = pack_sheet(
        [geometry.outline for geometry in geometries.values()],
        [geometry.quantity for geometry in geometries.values()],
        width_mm,
        height_mm,
        margin=margin_mm,
        spacing=spacing_mm,
        rotations=rotations,
        allow_flip=allow_flip,
    )
    placements = tuple(
        SheetPlacement(
            names[item.pattern_index], item.rotation, item.translation, item.geometry.bounds,
            item.flipped,
        )
        for item in packed
    )
    return SheetLayout(width_mm, height_mm, margin_mm, spacing_mm, placements, geometries)


def save_sheet_dxf(
    patterns: Sequence[SheetPattern],
    filename: str | Path,
    width_mm: float,
    height_mm: float,
    *,
    margin_mm: float = 0.0,
    spacing_mm: float = 0.0,
    rotations_deg: Sequence[float] = _DEFAULT_ROTATIONS,
    allow_flip: bool = True,
    include_creases: bool = True,
    crease_style: CreaseStyle = _DEFAULT_SHEET_CREASE_STYLE,
    include_rigid: bool = False,
    allow_partial: bool = False,
    connecting_dots: bool = False,
    join_cuts: bool = False,
    include_sheet_outline: bool = False,
) -> SheetLayout:
    """Lay out patterns, write one laser-cut DXF, and return the layout.

    See :func:`layout_sheet` for the layout options and
    :meth:`SheetLayout.save_dxf` for the export options.
    """
    layout = layout_sheet(
        patterns,
        width_mm,
        height_mm,
        margin_mm=margin_mm,
        spacing_mm=spacing_mm,
        rotations_deg=rotations_deg,
        allow_flip=allow_flip,
    )
    layout.save_dxf(
        filename,
        include_creases=include_creases,
        crease_style=crease_style,
        include_rigid=include_rigid,
        allow_partial=allow_partial,
        connecting_dots=connecting_dots,
        join_cuts=join_cuts,
        include_sheet_outline=include_sheet_outline,
    )
    return layout


def _placement_transform(placement: SheetPlacement) -> Callable[[_Point], _Point]:
    """Return the map from a copy's source millimetres to sheet coordinates."""
    radians = math.radians(placement.rotation_deg)
    cosine, sine = math.cos(radians), math.sin(radians)
    if abs(cosine) < 1e-15:
        cosine = 0.0
    if abs(sine) < 1e-15:
        sine = 0.0
    cos_x, sin_x = (-cosine, -sine) if placement.flipped else (cosine, sine)
    tx, ty = placement.translation_mm

    def transform(point: _Point) -> _Point:
        x, y = point
        return cos_x * x - sine * y + tx, sin_x * x + cosine * y + ty

    return transform


def _outline_gaps(outline: Polygon | MultiPolygon) -> list[_Segment]:
    """Place connecting-dot gaps on every outer contour of one pattern."""
    polygons = outline.geoms if isinstance(outline, MultiPolygon) else (outline,)
    return [
        gap
        for polygon in polygons
        for gap in _loop_gap_segments(
            polygon.exterior.coords[:-1],
            dot_length=_CONNECTING_DOT_LENGTH_MM,
            coverage=_CONNECTING_DOT_COVERAGE,
        )
    ]


def _prepare_pattern(request: SheetPattern) -> _PatternGeometry:
    quantity = request.quantity
    if quantity is not None:
        quantity = integer(f"quantity for {request.name!r}", quantity, minimum=0)
    metadata = request.pattern
    if isinstance(metadata, TwoDDrawer):
        # The geometry alone: attrs need not be JSON data to be cut.
        metadata = metadata._data(attrs=False)
    elif not isinstance(metadata, dict):
        metadata = metadata.to_dict()
    scale = mm_per_unit(metadata.get("metadata", {}).get("unit", "mm"))
    points = {}
    for point_id, coords in metadata.get("points", {}).items():
        x, y = _finite_xy(coords)
        points[point_id] = _finite_xy((x * scale, y * scale))

    segments = []
    cuts = []
    for line_id, line in metadata.get("lines", {}).items():
        kind = line.get("kind", "side")
        if kind == "construction":
            continue
        if kind not in {"side", "rigid", "mountain", "valley"}:
            raise ValueError(f"Pattern {request.name!r}, line {line_id!r} has unknown kind {kind!r}.")
        try:
            segment = points[line["start"]], points[line["end"]]
        except KeyError as error:
            raise ValueError(
                f"Pattern {request.name!r}, line {line_id!r} references a missing endpoint."
            ) from error
        if segment[0] == segment[1]:
            continue
        segments.append((kind, segment))
        if kind == "side":
            cuts.append(LineString(segment))

    faces = polygonize(unary_union(cuts))
    # Fill holes for collision detection while retaining their original cuts.
    outline = unary_union([Polygon(face.exterior) for face in faces])
    if outline.is_empty:
        raise ValueError(f"Pattern {request.name!r} needs a closed outer side contour.")
    coverage = outline.buffer(_OUTLINE_TOLERANCE_MM)
    for _, segment in segments:
        if not coverage.covers(LineString(segment)):
            raise ValueError(f"Pattern {request.name!r} has lines outside its closed side contours.")
    circles = tuple(
        ((center[0] * scale, center[1] * scale), radius * scale)
        for center, radius in hole_circles(metadata)
    )
    for center, radius in circles:
        if not coverage.covers(Point(center).buffer(radius)):
            raise ValueError(f"Pattern {request.name!r} has a hole outside its closed side contours.")

    return _PatternGeometry(outline, tuple(segments), quantity, circles)
