"""Core geometry, drawing, and kinematic-solver classes."""

from .cadder import Cadder, Constraint, ConstraintKind, Point3D, SolveReport
from .folding import (
    CreaseFoldResult,
    HybridInfo,
    KinematicsAnalysis,
    analyze_kinematics,
    fold_creases,
)
from .holes import Hole, PanelHole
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
    "Line2D",
    "PanelHole",
    "Point2D",
    "Point3D",
    "SolveReport",
    "Surface2D",
    "TwoDDrawer",
    "analyze_kinematics",
    "fold_creases",
]
