"""OrigamiCAD: small tools for 2D crease patterns and 3D rigid-folding kinematics."""

from .core.cadder import Cadder, Constraint, ConstraintKind, Point3D, SolveReport
from .core.folding import (
    CreaseFoldResult,
    HybridInfo,
    KinematicsAnalysis,
    analyze_kinematics,
    fold_creases,
)
from .core.holes import Hole, PanelHole
from .core.jacobian import JacobianBuilder
from .core.two_d_drawer import Line2D, Point2D, Surface2D, TwoDDrawer

# The only place the version is written; pyproject.toml reads it from here.
__version__ = "0.3.0"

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
