"""Hexagon layer stacks: the core's stacks, checked and folded the hexagon way.

The core stacks any layers whose lowest and highest panels lie level (see
:mod:`origamicad.core.stacking`). For a hexagon layer those are its valley
and mountain triangles. These functions first check the hexagon structure,
so a line of the wrong kind raises here rather than as a height mismatch
later, and fold 2D patterns with the hexagon :func:`fold`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ..._validation import finite
from ...core.stacking import (
    LayerInterfaceResult,
    LayerStackResult,
    MixedLayerStackResult,
    stack_layers as _stack_layers,
    stack_mixed_layers as _stack_mixed_layers,
)
from .kinematics import fold
from .structure import CreaseKind, hexagon_structure

if TYPE_CHECKING:
    from ...core.cadder import Cadder
    from ...core.two_d_drawer import TwoDDrawer

__all__ = [
    "LayerInterfaceResult",
    "LayerStackResult",
    "MixedLayerStackResult",
    "layer_panel_levels",
    "stack_layers",
    "stack_mixed_layers",
]


def _common_surface_level(model: Cadder, surface_ids, tolerance: float, kind: CreaseKind) -> float:
    centroid_heights = []
    for surface_id in surface_ids:
        heights = np.array(
            [model.point_array(point_id)[2] for point_id in model.surfaces[surface_id]["vertices"]],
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


def layer_panel_levels(model: Cadder, tolerance: float = 1e-6) -> dict[CreaseKind, float]:
    """Return the common heights of a folded layer's valley and mountain triangles."""
    tolerance = finite("tolerance", tolerance, positive=True)
    kinds = hexagon_structure(model).triangle_kinds
    levels = {}
    for kind in ("valley", "mountain"):
        triangles = [sid for sid, label in kinds.items() if label == kind]
        if not triangles:
            raise ValueError(f"No {kind} triangle surfaces were found.")
        levels[kind] = _common_surface_level(model, triangles, tolerance, kind)
    return levels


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

    This is :func:`origamicad.stack_mixed_layers` for hexagon layers: each
    layer's hexagon structure is checked first, and a reference pattern is
    folded with :func:`fold` and ``solve_options``, such as
    ``{"final_dihedral": 135.0}``. Valley triangles are the bottom contact
    panels and mountain triangles the top ones.
    """
    sources = list(layers)
    for layer in {id(layer): layer for layer in sources}.values():
        hexagon_structure(layer)
    return _stack_mixed_layers(
        sources, tolerance, require_upper_support, reference_layer, reference_model,
        solve_options, include_hole_punches, layer_counts, solve=fold,
    )


def stack_layers(
    model: Cadder,
    num_layers: int = 4,
    tolerance: float = 1e-6,
) -> LayerStackResult:
    """Build a static assembly by repeating one folded hexagon layer."""
    hexagon_structure(model)
    return _stack_layers(model, num_layers, tolerance)
