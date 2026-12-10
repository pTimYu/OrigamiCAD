"""Stacks of folded layers, bonded where their level panels meet.

A layer is a folded model whose lowest and highest panels lie level: its
bottom and top contact panels. Layers stack bottom to top. Even layers keep
their folded orientation; odd layers are reflected in height and exchange
their valley and mountain lines, so each layer's top panels meet the top
panels of the layer above it, and its bottom panels the bottom panels of
the layer below. Contact panels are matched by geometry rather than by ID,
so a layer with a cavity can bond to the matching part of a filled layer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np
from scipy.spatial import cKDTree

from .._validation import finite, integer
from .topology import canonical_panel_cycle

if TYPE_CHECKING:
    from .cadder import Cadder
    from .two_d_drawer import TwoDDrawer

Side = Literal["bottom", "top"]


@dataclass(frozen=True)
class LayerInterfaceResult:
    """Adhesive-contact diagnostics for two adjacent stacked layers.

    ``contact_side`` names the panels that meet, as both layers have them
    before the stack reflects the odd one: the top panels when the lower
    layer is even, the bottom panels when it is odd.
    ``adhesive_area`` is the matched area covered by material on both sides,
    excluding the union of their hole punches.
    """

    lower_layer: int
    upper_layer: int
    contact_side: Side
    num_lower_surfaces: int
    num_upper_surfaces: int
    num_matched_surfaces: int
    unmatched_upper_surface_ids: list[str]
    adhesive_area: float
    max_interface_error: float


@dataclass(frozen=True)
class MixedLayerStackResult:
    """Geometry and diagnostics returned by :func:`stack_mixed_layers`."""

    model: Cadder
    num_layers: int
    layer_height: float
    layer_heights: list[float]
    bottom_levels: list[float]
    interfaces: list[LayerInterfaceResult]
    max_interface_error: float


@dataclass(frozen=True)
class LayerStackResult:
    """Geometry and diagnostics returned by :func:`stack_layers`."""

    model: Cadder
    num_layers: int
    layer_height: float
    bottom_level: float
    max_interface_error: float


def contact_panels(model: Cadder, tolerance: float = 1e-6) -> dict[Side, list[str]]:
    """The panels that lie level at a folded layer's lowest and highest heights.

    Return ``{"bottom": [...], "top": [...]}`` in panel order. A panel is on
    a side when each of its corners lies within ``tolerance`` of that
    height. Raise ValueError when a side has no such panel, or when the two
    heights are not more than ``tolerance`` apart.
    """
    tolerance = finite("tolerance", tolerance, positive=True)
    heights = {
        sid: np.array([model.point_array(pid)[2] for pid in model._surface_vertices(sid)])
        for sid in model.surfaces
    }
    if not heights:
        raise ValueError("The layer has no panels.")
    lowest = min(float(z.min()) for z in heights.values())
    highest = max(float(z.max()) for z in heights.values())
    if highest - lowest <= tolerance:
        raise ValueError(
            "The top panels must lie above the bottom panels by more than "
            f"the stacking tolerance ({tolerance})."
        )
    contacts = {
        side: [sid for sid, z in heights.items() if np.all(np.abs(z - level) <= tolerance)]
        for side, level in (("bottom", lowest), ("top", highest))
    }
    for side, panels in contacts.items():
        if not panels:
            raise ValueError(f"No panel of the layer lies level at its {side} height.")
    return contacts


def _levels(model: Cadder, contacts: dict[Side, list[str]]) -> dict[Side, float]:
    """The mean height of each side's panel centers."""
    return {
        side: float(np.mean([
            np.mean([model.point_array(pid)[2] for pid in model._surface_vertices(sid)])
            for sid in panels
        ]))
        for side, panels in contacts.items()
    }


def panel_levels(model: Cadder, tolerance: float = 1e-6) -> dict[Side, float]:
    """The heights of a folded layer's bottom and top contact panels."""
    return _levels(model, contact_panels(model, tolerance))


def _panel_model_from_pattern(pattern: TwoDDrawer, include_holes: bool) -> Cadder:
    """Return a model of a pattern's panels, with or without their holes.

    Points and lines that belong to no panel, such as construction geometry
    or cuts drawn with side lines outside the panels, are left out.
    """
    from .cadder import Cadder

    model = Cadder.from_drawer(pattern)
    kept_points = {
        point_id
        for surface_id in model.surfaces
        for point_id in model._surface_vertices(surface_id)
    }
    if not include_holes:
        for surface in model.surfaces.values():
            surface.pop("holes", None)

    model._select_points(pid for pid in model.point_ids if pid in kept_points)
    model.lines = {
        line_id: line
        for line_id, line in model.lines.items()
        if line["start"] in kept_points and line["end"] in kept_points
    }
    return model


def _inherit_folded_geometry(
    subset_pattern: TwoDDrawer,
    reference_pattern: TwoDDrawer,
    reference_model: Cadder,
    tolerance: float,
    include_holes: bool,
) -> Cadder:
    """Create a folded subset model from an already solved reference pattern.

    Every panel vertex and surface in ``subset_pattern`` must also occur in
    ``reference_pattern``. Coordinates are copied from ``reference_model`` so
    common panels are exactly congruent and can serve as adhesive contacts.
    Holes follow their own panels. This is useful for cavity/no-cavity
    variants generated from one layout.
    """
    if subset_pattern.unit != reference_pattern.unit:
        raise ValueError("The subset and reference patterns must use one unit.")
    if reference_model.unit != reference_pattern.unit:
        raise ValueError("The reference model and pattern must use one unit.")

    subset_model = _panel_model_from_pattern(subset_pattern, include_holes)
    panel_point_ids = list(subset_model.points)
    reference_ids = list(reference_pattern.points)
    distances, nearest = cKDTree(
        [(point.x, point.y) for point in reference_pattern.points.values()]
    ).query(
        [
            (subset_pattern.points[pid].x, subset_pattern.points[pid].y)
            for pid in panel_point_ids
        ]
    )

    point_mapping: dict[str, str] = {}
    for point_id, distance, index in zip(panel_point_ids, distances, nearest):
        reference_point = reference_model.points.get(reference_ids[index])
        if distance > tolerance or reference_point is None:
            raise ValueError(
                "The subset pattern has no reference-panel match for point "
                f"{point_id!r}."
            )
        point_mapping[point_id] = reference_ids[index]
        point = subset_model.points[point_id]
        point.x, point.y, point.z = reference_point.x, reference_point.y, reference_point.z

    reference_surface_keys = {
        canonical_panel_cycle(reference_model._surface_vertices(surface_id))
        for surface_id in reference_model.surfaces
    }
    for surface_id in subset_model.surfaces:
        mapped_vertices = [
            point_mapping[point_id]
            for point_id in subset_model._surface_vertices(surface_id)
        ]
        if canonical_panel_cycle(mapped_vertices) not in reference_surface_keys:
            raise ValueError(
                "The subset pattern has no reference-panel match for surface "
                f"{surface_id!r}."
            )

    return subset_model


def _polygon_area(coordinates: np.ndarray) -> float:
    """The area of a planar polygon in 3D, from its Newell normal."""
    offsets = coordinates - coordinates[0]
    return 0.5 * float(np.linalg.norm(np.cross(offsets, np.roll(offsets, -1, axis=0)).sum(axis=0)))


def _boundary_error(first: np.ndarray, second: np.ndarray, tolerance: float) -> float:
    """Smallest maximum corner distance over cyclic alignments in either winding."""
    if first.shape != second.shape:
        return math.inf
    indices = np.arange(len(first))
    starts = np.flatnonzero(np.linalg.norm(second - first[0], axis=1) <= tolerance)
    best = math.inf
    for start in starts:
        for step in (1, -1):
            aligned = second[(start + step * indices) % len(first)]
            best = min(best, float(np.max(np.linalg.norm(first - aligned, axis=1))))
    return best


def _circle_overlap(r: float, s: float, distance: float) -> float:
    """Common area of two circular punches at the given center distance."""
    if distance >= r + s:
        return 0.0
    if distance <= abs(r - s):
        return math.pi * min(r, s) ** 2
    # The common chord divides the lens into a circular segment of each disk.
    offset = 0.5 * (distance + (r - s) * (r + s) / distance)
    half_chord = math.sqrt(max(0.0, (r - offset) * (r + offset)))
    area = 0.0
    for radius, chord_offset in ((r, offset), (s, distance - offset)):
        angle = 2.0 * math.atan2(half_chord, chord_offset)
        area += 0.5 * radius ** 2 * (angle - math.sin(angle))
    return area


def _punch_area(assembly: Cadder, lower_id: str, upper_id: str) -> float:
    """Area of the union of both sets of holes on a level contact face."""
    lower, upper = (
        [(hole["center"][:2], 0.5 * hole["diameter"]) for hole in assembly._hole_records(sid)]
        for sid in (lower_id, upper_id)
    )
    # Holes on one face cannot overlap, so each cross-face intersection
    # was counted exactly twice in the sum of the individual areas.
    total = sum(math.pi * radius ** 2 for _, radius in lower + upper)
    common = sum(
        _circle_overlap(r, s, math.dist(a, b))
        for a, r in lower for b, s in upper
    )
    return total - common


def _interface_diagnostics(
    assembly: Cadder,
    layer_contacts: list[dict[Side, list[str]]],
    lower_index: int,
    tolerance: float,
) -> LayerInterfaceResult:
    upper_index = lower_index + 1
    contact_side: Side = "top" if lower_index % 2 == 0 else "bottom"
    lower_surface_ids = layer_contacts[lower_index][contact_side]
    upper_surface_ids = layer_contacts[upper_index][contact_side]

    available_lower = set(lower_surface_ids)
    lower_coordinates = {
        surface_id: assembly._corners(f"layer_{lower_index}::{surface_id}")
        for surface_id in lower_surface_ids
    }
    lower_ids = list(lower_coordinates)
    lower_bounds = np.array([
        (coordinates.min(axis=0), coordinates.max(axis=0))
        for coordinates in lower_coordinates.values()
    ])
    # The exact norm can underflow for extremely small separations. A loose
    # bound in that range keeps the existing distance/tolerance decision.
    bound_tolerance = max(np.nextafter(tolerance, np.inf), np.sqrt(np.finfo(float).tiny))
    unmatched_upper = []
    matched_errors = []
    adhesive_area = 0.0

    for upper_surface_id in sorted(upper_surface_ids):
        upper_id = f"layer_{upper_index}::{upper_surface_id}"
        upper_coordinates = assembly._corners(upper_id)
        best_lower_id = None
        best_error = float("inf")
        # A vertex match within tolerance requires both coordinate bounds to
        # agree within tolerance. Keep the panel order for tie breaking.
        upper_bounds = np.array((upper_coordinates.min(axis=0), upper_coordinates.max(axis=0)))
        candidates = np.flatnonzero(np.all(
            np.abs(lower_bounds - upper_bounds) <= bound_tolerance, axis=(1, 2),
        ))
        for index in candidates:
            lower_surface_id = lower_ids[index]
            if lower_surface_id not in available_lower:
                continue
            error = _boundary_error(
                lower_coordinates[lower_surface_id], upper_coordinates, tolerance,
            )
            if error < best_error:
                best_error = error
                best_lower_id = lower_surface_id

        if best_lower_id is None or best_error > tolerance:
            unmatched_upper.append(upper_surface_id)
            continue

        available_lower.remove(best_lower_id)
        matched_errors.append(best_error)
        lower_id = f"layer_{lower_index}::{best_lower_id}"
        adhesive_area += _polygon_area(upper_coordinates) - _punch_area(assembly, lower_id, upper_id)

    return LayerInterfaceResult(
        lower_layer=lower_index,
        upper_layer=upper_index,
        contact_side=contact_side,
        num_lower_surfaces=len(lower_surface_ids),
        num_upper_surfaces=len(upper_surface_ids),
        num_matched_surfaces=len(matched_errors),
        unmatched_upper_surface_ids=unmatched_upper,
        adhesive_area=adhesive_area,
        max_interface_error=max(matched_errors, default=0.0),
    )


def _prepare_layer_models(
    layers: list[Cadder | TwoDDrawer],
    *,
    reference_layer: int,
    reference_model: Optional[Cadder],
    solve: Optional[Callable],
    solve_options: Optional[dict[str, Any]],
    include_hole_punches: bool,
    tolerance: float,
) -> list[Cadder]:
    """Turn either folded models or compatible 2D patterns into layer models."""
    from .cadder import Cadder
    from .two_d_drawer import TwoDDrawer

    if all(isinstance(layer, Cadder) for layer in layers):
        if reference_model is not None or solve_options is not None:
            raise ValueError(
                "reference_model and solve_options apply only when layers "
                "contains TwoDDrawer patterns."
            )
        return layers

    if not all(isinstance(layer, TwoDDrawer) for layer in layers):
        raise ValueError(
            "layers must contain either only Cadder models or only "
            "TwoDDrawer patterns."
        )
    reference_layer = integer("reference_layer", reference_layer)
    if not 0 <= reference_layer < len(layers):
        raise ValueError(
            f"reference_layer must be between 0 and {len(layers) - 1}."
        )

    reference_pattern = layers[reference_layer]
    prepared: dict[int, Cadder] = {}
    if reference_model is None:
        if solve is None:
            from .folding import fold_creases as solve
        result = solve(
            _panel_model_from_pattern(reference_pattern, include_hole_punches),
            **(solve_options or {}),
        )
        if not (result.report.success and result.report.feasible):
            raise RuntimeError(
                f"The reference layer did not fold: {result.report.message} "
                f"(largest residual {result.report.max_abs_residual:.3g})."
            )
        reference_model = result.model
        prepared[id(reference_pattern)] = reference_model
    elif solve_options is not None:
        raise ValueError("solve_options cannot be supplied with reference_model.")

    for pattern in layers:
        if id(pattern) not in prepared:
            prepared[id(pattern)] = _inherit_folded_geometry(
                pattern, reference_pattern, reference_model,
                tolerance, include_hole_punches,
            )
    return [prepared[id(pattern)] for pattern in layers]


def stack_mixed_layers(
    layers: Sequence[Cadder] | Sequence[TwoDDrawer],
    tolerance: float = 1e-6,
    require_upper_support: bool = True,
    reference_layer: int = 0,
    reference_model: Optional[Cadder] = None,
    solve_options: Optional[dict[str, Any]] = None,
    include_hole_punches: bool = True,
    layer_counts: Optional[Sequence[int]] = None,
    *,
    solve: Optional[Callable] = None,
) -> MixedLayerStackResult:
    """Prepare and stack a bottom-to-top sequence of layers.

    Even layers keep their folded orientation. Odd layers are reflected in
    height and exchange their mountain and valley lines. Each layer's
    contact panels, see :func:`contact_panels`, are matched to the layer
    below by geometry rather than by ID, so a layer with a cavity can bond
    to the matching part of a filled layer.

    ``layers`` may contain folded ``Cadder`` models or ``TwoDDrawer``
    patterns. Use ``layer_counts`` to repeat each entry without expanding it
    by hand; for example, ``layers=[filled, cavity], layer_counts=[4, 6]``.
    For patterns, the pattern at ``reference_layer`` is folded with
    ``solve(model, **solve_options)``, by default
    :func:`origamicad.fold_creases`, or given as ``reference_model``; the
    other patterns, subsets of it, inherit its folded geometry exactly, and
    their holes come along when ``include_hole_punches=True``.

    Every layer must use the same unit and have the same height between its
    bottom and top panels. With ``require_upper_support=True`` (the
    default), every contact panel of an upper layer must have a coincident
    panel on the layer below. The assembly's points and panels are named
    ``layer_<index>::<ID>``, and ``model.layers`` lists each layer's panels.
    """
    source_layers = list(layers)
    if not source_layers:
        raise ValueError("layers must contain at least one model or pattern.")
    if layer_counts is None:
        raw_layers = source_layers
    else:
        counts = [integer("layer_counts value", count, minimum=1) for count in layer_counts]
        if len(counts) != len(source_layers):
            raise ValueError("layer_counts must have one value per layer entry.")
        raw_layers = [
            layer
            for layer, count in zip(source_layers, counts)
            for _ in range(count)
        ]
    if not isinstance(require_upper_support, bool):
        raise ValueError("require_upper_support must be a boolean.")
    if not isinstance(include_hole_punches, bool):
        raise ValueError("include_hole_punches must be a boolean.")
    tolerance = finite("tolerance", tolerance, positive=True)
    models = _prepare_layer_models(
        raw_layers,
        reference_layer=reference_layer,
        reference_model=reference_model,
        solve=solve,
        solve_options=solve_options,
        include_hole_punches=include_hole_punches,
        tolerance=tolerance,
    )

    model_unit = models[0].unit
    if any(model.unit != model_unit for model in models[1:]):
        raise ValueError("All layer models must use the same unit.")

    # Each distinct model is measured once.
    contacts_by_model, levels_by_model = {}, {}
    for model in models:
        if id(model) not in levels_by_model:
            contacts_by_model[id(model)] = contact_panels(model, tolerance)
            levels_by_model[id(model)] = _levels(model, contacts_by_model[id(model)])
    levels = [levels_by_model[id(model)] for model in models]
    bottom_levels = [level["bottom"] for level in levels]
    layer_heights = [level["top"] - level["bottom"] for level in levels]

    layer_height = float(np.mean(layer_heights))
    if max(abs(height - layer_height) for height in layer_heights) > tolerance:
        raise ValueError(
            "All layer models must have the same height between their bottom "
            f"and top panels within tolerance {tolerance}; got {layer_heights}."
        )

    assembly = type(models[0])(unit=model_unit)
    opposite_kind = {"mountain": "valley", "valley": "mountain"}
    base_level = bottom_levels[0]

    for layer_index, model in enumerate(models):
        reverse = layer_index % 2 == 1
        prefix = f"layer_{layer_index}::"
        point_ids = {point_id: f"{prefix}{point_id}" for point_id in model.points}

        for point_id, point in model.points.items():
            relative_z = point.z - bottom_levels[layer_index]
            if reverse:
                z = base_level + (layer_index + 1) * layer_height - relative_z
            else:
                z = base_level + layer_index * layer_height + relative_z
            assembly.add_point(point_ids[point_id], point.x, point.y, z)
        for point_id, flat in model.flat_points.items():
            # Reflecting a layer in height leaves its flat pattern as it is.
            if point_id in point_ids:
                assembly.flat_points[point_ids[point_id]] = flat

        for line_id in model.lines:
            start, end, kind = model._line_info(line_id)
            if reverse:
                kind = opposite_kind.get(kind, kind)
            assembly.lines[f"{prefix}{line_id}"] = {
                "start": point_ids[start],
                "end": point_ids[end],
                "kind": kind,
            }

        for surface_id in model.surfaces:
            stacked_surface_id = f"{prefix}{surface_id}"
            assembly.surfaces[stacked_surface_id] = {
                "vertices": [
                    point_ids[point_id]
                    for point_id in model._surface_vertices(surface_id)
                ],
            }
            # A hole is placed in its panel's own frame, which an odd
            # layer's reflection carries along with the panel.
            holes = model._surface_holes(surface_id)
            if holes:
                assembly.surfaces[stacked_surface_id]["holes"] = holes
        assembly.layers.append([f"{prefix}{surface_id}" for surface_id in model.surfaces])

    layer_contacts = [contacts_by_model[id(model)] for model in models]
    interfaces = [
        _interface_diagnostics(assembly, layer_contacts, lower_index, tolerance)
        for lower_index in range(len(models) - 1)
    ]
    if require_upper_support:
        unsupported = [
            interface for interface in interfaces
            if interface.unmatched_upper_surface_ids
        ]
        if unsupported:
            interface = unsupported[0]
            raise ValueError(
                "Upper layer "
                f"{interface.upper_layer} has contact panels with no "
                f"matching adhesive surface on layer {interface.lower_layer}: "
                f"{interface.unmatched_upper_surface_ids[:5]}"
            )

    return MixedLayerStackResult(
        model=assembly,
        num_layers=len(models),
        layer_height=layer_height,
        layer_heights=layer_heights,
        bottom_levels=bottom_levels,
        interfaces=interfaces,
        max_interface_error=max(
            (interface.max_interface_error for interface in interfaces),
            default=0.0,
        ),
    )


def stack_layers(
    model: Cadder,
    num_layers: int = 4,
    tolerance: float = 1e-6,
) -> LayerStackResult:
    """Build a static assembly by repeating one folded layer."""
    mixed_result = stack_mixed_layers(
        [model] * integer("num_layers", num_layers, minimum=1),
        tolerance=tolerance,
    )
    return LayerStackResult(
        model=mixed_result.model,
        num_layers=mixed_result.num_layers,
        layer_height=mixed_result.layer_height,
        bottom_level=mixed_result.bottom_levels[0],
        max_interface_error=mixed_result.max_interface_error,
    )
