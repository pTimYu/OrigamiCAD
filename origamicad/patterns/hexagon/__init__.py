"""Hexagon crease-pattern generation and pattern-specific kinematics."""

from ...core.clearance import PanelClearance, minimum_panel_clearance
from .cargo import CargoSize, calculate_cargo_height, calculate_cargo_size
from .compact_fold import (
    CargoRectangle,
    CompactFold,
    cargo_rectangle,
    clipping_pairs,
    most_compact_fold,
)
from .insertion_simulation import (
    DEFAULT_INNER_DIHEDRAL_DEG,
    DEFAULT_NUM_LOOPS,
    InsertionPanelState,
    InsertionSimulationResult,
    PathPoint,
    SnapEvent,
    cavity_panel_ids,
    draw_insertion_simulation,
    draw_insertion_stack_3d,
    print_insertion_report,
    simulate_insertion,
)
from .kinematics import (
    ConstraintInfo,
    FoldResult,
    HybridInfo,
    KinematicsAnalysis,
    analyze_kinematics,
    fold,
)
from .layout import add_hex_unit_cell, hex_lattice_point, hex_loops, hex_rectangle
from .metadata import HexUnit, iter_local_creases
from .snap_lines import fold_with_snapped_panels, snap_lines
from .stacking import (
    LayerInterfaceResult,
    LayerStackResult,
    MixedLayerStackResult,
    layer_panel_levels,
    stack_layers,
    stack_mixed_layers,
)

__all__ = [
    "CargoRectangle",
    "CargoSize",
    "CompactFold",
    "ConstraintInfo",
    "DEFAULT_INNER_DIHEDRAL_DEG",
    "DEFAULT_NUM_LOOPS",
    "FoldResult",
    "HexUnit",
    "HybridInfo",
    "InsertionPanelState",
    "InsertionSimulationResult",
    "KinematicsAnalysis",
    "LayerInterfaceResult",
    "LayerStackResult",
    "MixedLayerStackResult",
    "PanelClearance",
    "PathPoint",
    "SnapEvent",
    "add_hex_unit_cell",
    "analyze_kinematics",
    "calculate_cargo_height",
    "calculate_cargo_size",
    "cargo_rectangle",
    "cavity_panel_ids",
    "clipping_pairs",
    "draw_insertion_simulation",
    "draw_insertion_stack_3d",
    "fold",
    "fold_with_snapped_panels",
    "hex_lattice_point",
    "hex_loops",
    "hex_rectangle",
    "iter_local_creases",
    "layer_panel_levels",
    "minimum_panel_clearance",
    "most_compact_fold",
    "print_insertion_report",
    "simulate_insertion",
    "snap_lines",
    "stack_layers",
    "stack_mixed_layers",
]
