"""Core geometry, drawing, and kinematic-solver classes."""

from .cadder import Cadder, Constraint, ConstraintKind, Point3D, SolveReport
from .clearance import PanelClearance, minimum_panel_clearance
from .folding import (
    CreaseFoldResult,
    HybridInfo,
    KinematicsAnalysis,
    analyze_kinematics,
    fold_creases,
)
from .holes import Hole, PanelHole
from .stacking import (
    LayerInterfaceResult,
    LayerStackResult,
    MixedLayerStackResult,
    contact_panels,
    panel_levels,
    stack_layers,
    stack_mixed_layers,
)
from .jacobian import JacobianBuilder
from .two_d_drawer import Line2D, Point2D, Surface2D, TwoDDrawer

__all__ = [
    "Cadder",
    "Constraint",
    "ConstraintKind",
    "CreaseFoldResult",
    "Hole",
    "HybridInfo",
    "JacobianBuilder",
    "KinematicsAnalysis",
    "LayerInterfaceResult",
    "LayerStackResult",
    "Line2D",
    "MixedLayerStackResult",
    "PanelClearance",
    "PanelHole",
    "Point2D",
    "Point3D",
    "SolveReport",
    "Surface2D",
    "TwoDDrawer",
    "analyze_kinematics",
    "contact_panels",
    "fold_creases",
    "minimum_panel_clearance",
    "panel_levels",
    "stack_layers",
    "stack_mixed_layers",
]
