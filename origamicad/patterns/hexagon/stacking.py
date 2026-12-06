"""Layer stacking and aligned-pattern operations for solved hexagon models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from scipy.spatial import cKDTree

from ..._validation import finite, integer
from ...core.panel_holes import cut_point_ids, hole_attachments, place_holes
from .metadata import CreaseKind, _hex_units, checked_hex_plan

if TYPE_CHECKING:
    from ...core.cadder import Cadder
    from ...core.two_d_drawer import TwoDDrawer


@dataclass(frozen=True)
class LayerInterfaceResult:
    """Adhesive-contact diagnostics for two adjacent stacked layers."""

    lower_layer: int
    upper_layer: int
    contact_kind: CreaseKind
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
    valley_levels: list[float]
    interfaces: list[LayerInterfaceResult]
    max_interface_error: float


@dataclass(frozen=True)
class LayerStackResult:
    """Geometry and diagnostics returned by :func:`stack_layers`."""

    model: Cadder
    num_layers: int
    layer_height: float
    valley_level: float
    max_interface_error: float


def _contact_triangles(model: Cadder) -> dict[CreaseKind, set[str]]:
    """Return the valley and the mountain triangles of a hexagon layer.

    The metadata is validated first, so a bad label raises here rather than
    as a height mismatch later.
    """
    if not _hex_units(model):
        raise ValueError(
            "No hex-unit metadata found. Build the model with a hexagon "
            "layout function before stacking it."
        )
    labels = checked_hex_plan(model).triangle_kinds
    triangles = {
        kind: {sid for sid, label in labels.items() if label == kind}
        for kind in ("valley", "mountain")
    }
    for kind, surface_ids in triangles.items():
        if not surface_ids:
            raise ValueError(f"No {kind} triangle surfaces were found.")
    return triangles


def _common_surface_level(
    model: Cadder,
    surface_ids: set[str],
    tolerance: float,
    kind: CreaseKind,
) -> float:
    centroid_heights = []

    for surface_id in surface_ids:
        heights = np.array(
            [
                model.point_array(point_id)[2]
                for point_id in model._surface_vertices(surface_id)
            ],
            dtype=float,
        )
        if float(np.ptp(heights)) > tolerance:
            raise ValueError(
                f"{kind.capitalize()} panel '{surface_id}' is not horizontal "
                f"within tolerance {tolerance}."
            )
        centroid_heights.append(float(np.mean(heights)))

    if max(centroid_heights) - min(centroid_heights) > tolerance:
        raise ValueError(
            f"{kind.capitalize()} panels do not share one common height "
            f"within tolerance {tolerance}."
        )

    return float(np.mean(centroid_heights))


def layer_panel_levels(
    model: Cadder,
    tolerance: float = 1e-6,
) -> dict[CreaseKind, float]:
    """Return the common valley and mountain heights of a solved layer."""
    tolerance = finite("tolerance", tolerance, positive=True)
    return _panel_levels(model, _contact_triangles(model), tolerance)


def _panel_levels(
    model: Cadder,
    triangles: dict[CreaseKind, set[str]],
    tolerance: float,
) -> dict[CreaseKind, float]:
    return {
        kind: _common_surface_level(model, triangles[kind], tolerance, kind)
        for kind in ("valley", "mountain")
    }


def _panel_model_from_pattern(pattern: TwoDDrawer, include_holes: bool) -> Cadder:
    """Return a model of a pattern's panels and, optionally, their hole contours.

    Points and lines that belong to no panel, such as construction geometry
    or hole punches added without a host ``surface_id``, are left out.
    """
    from ...core.cadder import Cadder

    model = Cadder.from_drawer(pattern)
    kept_points = {
        point_id
        for surface_id in model.surfaces
        for point_id in model._surface_vertices(surface_id)
    }
    if include_holes:
        kept_points |= cut_point_ids(model)
    else:
        model.surface_holes = {}

    model._select_points(pid for pid in model.point_ids if pid in kept_points)
    model.lines = {
        line_id: line
        for line_id, line in model.lines.items()
        if line["start"] in kept_points and line["end"] in kept_points
    }
    # Keep the records of the hole punches whose points the model kept.
    model.hole_punches = [
        hole for hole in model.hole_punches
        if all(
            f"{hole['id']}_p{index}" in kept_points
            for index in range(int(hole.get("segments", 0)))
        )
    ]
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
    Hole contours then follow their own panels. This is useful for
    cavity/no-cavity variants generated from one layout.
    """
    if subset_pattern.unit != reference_pattern.unit:
        raise ValueError("The subset and reference patterns must use one unit.")
    if reference_model.unit != reference_pattern.unit:
        raise ValueError("The reference model and pattern must use one unit.")

    subset_model = _panel_model_from_pattern(subset_pattern, include_holes)
    holes = hole_attachments(subset_model)
    hole_point_ids = cut_point_ids(subset_model)
    panel_point_ids = [
        point_id for point_id in subset_model.points
        if point_id not in hole_point_ids
    ]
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
        frozenset(reference_model._surface_vertices(surface_id))
        for surface_id in reference_model.surfaces
    }
    for surface_id in subset_model.surfaces:
        mapped_vertices = frozenset(
            point_mapping[point_id]
            for point_id in subset_model._surface_vertices(surface_id)
        )
        if mapped_vertices not in reference_surface_keys:
            raise ValueError(
                "The subset pattern has no reference-panel match for surface "
                f"{surface_id!r}."
            )

    place_holes(subset_model, holes)
    return subset_model


def _surface_coordinates(model: Cadder, surface_id: str) -> np.ndarray:
    return np.asarray(
        [
            model.point_array(point_id)
            for point_id in model._surface_vertices(surface_id)
        ],
        dtype=float,
    )


def _unordered_vertex_error(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        return float("inf")
    distances = np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2)
    return float(
        max(
            np.max(np.min(distances, axis=0)),
            np.max(np.min(distances, axis=1)),
        )
    )


def _interface_diagnostics(
    assembly: Cadder,
    layer_triangles: list[dict[CreaseKind, set[str]]],
    lower_index: int,
    tolerance: float,
) -> LayerInterfaceResult:
    upper_index = lower_index + 1
    contact_kind: CreaseKind = (
        "mountain" if lower_index % 2 == 0 else "valley"
    )
    lower_surface_ids = layer_triangles[lower_index][contact_kind]
    upper_surface_ids = layer_triangles[upper_index][contact_kind]

    available_lower = set(lower_surface_ids)
    lower_coordinates = {
        surface_id: _surface_coordinates(
            assembly,
            f"layer_{lower_index}::{surface_id}",
        )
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
        stacked_upper_id = f"layer_{upper_index}::{upper_surface_id}"
        upper_coordinates = _surface_coordinates(assembly, stacked_upper_id)
        best_lower_id = None
        best_error = float("inf")
        # A vertex match within tolerance requires both coordinate bounds to
        # agree within tolerance. Keep the original set order for tie breaking.
        upper_bounds = np.array((upper_coordinates.min(axis=0), upper_coordinates.max(axis=0)))
        candidate_ids = {
            lower_ids[index]
            for index in np.flatnonzero(np.all(
                np.abs(lower_bounds - upper_bounds) <= bound_tolerance,
                axis=(1, 2),
            ))
        }

        for lower_surface_id in available_lower:
            if lower_surface_id not in candidate_ids:
                continue
            error = _unordered_vertex_error(
                lower_coordinates[lower_surface_id],
                upper_coordinates,
            )
            if error < best_error:
                best_error = error
                best_lower_id = lower_surface_id

        if best_lower_id is None or best_error > tolerance:
            unmatched_upper.append(upper_surface_id)
            continue

        available_lower.remove(best_lower_id)
        matched_errors.append(best_error)
        adhesive_area += 0.5 * float(
            np.linalg.norm(
                np.cross(
                    upper_coordinates[1] - upper_coordinates[0],
                    upper_coordinates[2] - upper_coordinates[0],
                )
            )
        )

    return LayerInterfaceResult(
        lower_layer=lower_index,
        upper_layer=upper_index,
        contact_kind=contact_kind,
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
    solve_options: Optional[dict[str, Any]],
    include_hole_punches: bool,
    tolerance: float,
) -> list[Cadder]:
    """Turn either solved models or compatible 2D patterns into layer models."""
    from ...core.cadder import Cadder
    from ...core.two_d_drawer import TwoDDrawer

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
        from .kinematics import fold

        result = fold(
            _panel_model_from_pattern(reference_pattern, include_hole_punches),
            **(solve_options or {}),
        )
        if not result.report.success:
            raise RuntimeError(result.report.message)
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
) -> MixedLayerStackResult:
    """Prepare and stack a bottom-to-top sequence of hexagon layers.

    Even layers retain their solved orientation. Odd layers are reflected in
    height and exchange mountain/valley line labels. Adjacent contact
    triangles are matched geometrically rather than by object ID, allowing a
    cavity layer to adhere to the corresponding subset of a filled layer.

    ``layers`` may contain solved ``Cadder`` models or ``TwoDDrawer`` patterns.
    Use ``layer_counts`` to repeat each entry without manually expanding it;
    for example, ``layers=[filled, cavity], layer_counts=[4, 6]``.
    For patterns, the pattern at ``reference_layer`` is solved using
    ``solve_options`` (or an existing ``reference_model``), compatible subset
    patterns inherit its exact folded geometry, and hole punches are restored
    automatically when ``include_hole_punches=True``. Thus a complete mixed
    stack can be created in one call.

    Every prepared model must use the same unit and have the same
    mountain-to-valley height. With ``require_upper_support=True`` (the
    default), every contact triangle on an upper layer must have a coincident
    triangle on the layer below.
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
        solve_options=solve_options,
        include_hole_punches=include_hole_punches,
        tolerance=tolerance,
    )

    model_unit = models[0].unit
    if any(model.unit != model_unit for model in models[1:]):
        raise ValueError("All layer models must use the same unit.")

    # Each distinct model is validated and measured once.
    triangles_by_model, levels_by_model = {}, {}
    for model in models:
        if id(model) not in levels_by_model:
            triangles_by_model[id(model)] = _contact_triangles(model)
            levels_by_model[id(model)] = _panel_levels(
                model, triangles_by_model[id(model)], tolerance,
            )
    panel_levels = [levels_by_model[id(model)] for model in models]
    valley_levels = [levels["valley"] for levels in panel_levels]
    layer_heights = [
        levels["mountain"] - levels["valley"]
        for levels in panel_levels
    ]
    if any(height <= tolerance for height in layer_heights):
        raise ValueError(
            "Mountain panels must lie above valley panels by more than "
            f"the stacking tolerance ({tolerance})."
        )

    layer_height = float(np.mean(layer_heights))
    if max(abs(height - layer_height) for height in layer_heights) > tolerance:
        raise ValueError(
            "All layer models must have the same mountain-to-valley height "
            f"within tolerance {tolerance}; got {layer_heights}."
        )

    assembly = type(models[0])(unit=model_unit)
    opposite_kind = {
        "mountain": "valley",
        "valley": "mountain",
    }
    base_valley_level = valley_levels[0]

    for layer_index, model in enumerate(models):
        reverse = layer_index % 2 == 1
        prefix = f"layer_{layer_index}::"
        point_ids = {
            point_id: f"{prefix}{point_id}"
            for point_id in model.points
        }

        for point_id, point in model.points.items():
            relative_z = point.z - valley_levels[layer_index]
            if reverse:
                z = (
                    base_valley_level
                    + (layer_index + 1) * layer_height
                    - relative_z
                )
            else:
                z = (
                    base_valley_level
                    + layer_index * layer_height
                    + relative_z
                )

            assembly.add_point(
                point_ids[point_id],
                point.x,
                point.y,
                z,
            )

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
            if surface_id in model.surface_holes:
                assembly.surface_holes[stacked_surface_id] = [
                    [point_ids[point_id] for point_id in loop]
                    for loop in model.surface_holes[surface_id]
                ]

    layer_triangles = [triangles_by_model[id(model)] for model in models]
    interfaces = [
        _interface_diagnostics(
            assembly,
            layer_triangles,
            lower_index,
            tolerance,
        )
        for lower_index in range(len(models) - 1)
    ]
    if require_upper_support:
        unsupported = [
            interface
            for interface in interfaces
            if interface.unmatched_upper_surface_ids
        ]
        if unsupported:
            interface = unsupported[0]
            raise ValueError(
                "Upper layer "
                f"{interface.upper_layer} has contact triangles with no "
                f"matching adhesive surface on layer {interface.lower_layer}: "
                f"{interface.unmatched_upper_surface_ids[:5]}"
            )

    return MixedLayerStackResult(
        model=assembly,
        num_layers=len(models),
        layer_height=layer_height,
        layer_heights=layer_heights,
        valley_levels=valley_levels,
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
    """Build a static assembly by repeating one solved hexagon layer."""
    mixed_result = stack_mixed_layers(
        [model] * integer("num_layers", num_layers, minimum=1),
        tolerance=tolerance,
    )
    return LayerStackResult(
        model=mixed_result.model,
        num_layers=mixed_result.num_layers,
        layer_height=mixed_result.layer_height,
        valley_level=mixed_result.valley_levels[0],
        max_interface_error=mixed_result.max_interface_error,
    )

