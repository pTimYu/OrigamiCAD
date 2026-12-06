"""Hexagon crease-pattern generation and pattern-specific kinematics."""

from ...core.clearance import PanelClearance, minimum_panel_clearance
from .cargo import CargoSize, calculate_cargo_height, calculate_cargo_size
from .kinematics import ConstraintInfo, FoldResult, HybridInfo, fold
from .layout import add_hex_unit_cell, hex_lattice_point, hex_loops, hex_rectangle
from .stacking import (
    LayerInterfaceResult,
    LayerStackResult,
    MixedLayerStackResult,
    layer_panel_levels,
    stack_layers,
    stack_mixed_layers,
)

__all__ = [
    "CargoSize",
    "ConstraintInfo",
    "FoldResult",
    "HybridInfo",
    "LayerInterfaceResult",
    "LayerStackResult",
    "MixedLayerStackResult",
    "PanelClearance",
    "add_hex_unit_cell",
    "calculate_cargo_height",
    "calculate_cargo_size",
    "fold",
    "hex_lattice_point",
    "hex_loops",
    "hex_rectangle",
    "layer_panel_levels",
    "minimum_panel_clearance",
    "stack_layers",
    "stack_mixed_layers",
]
