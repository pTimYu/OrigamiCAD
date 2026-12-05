"""Reusable crease-pattern generators and pattern-specific operations."""

from .hexagon import (
    CargoSize,
    analyze_kinematics,
    calculate_cargo_height,
    calculate_cargo_size,
    fold,
    hex_loops,
    hex_rectangle,
    iter_local_creases,
    stack_layers,
    stack_mixed_layers,
)

__all__ = [
    "CargoSize",
    "analyze_kinematics",
    "calculate_cargo_height",
    "calculate_cargo_size",
    "fold",
    "hex_loops",
    "hex_rectangle",
    "iter_local_creases",
    "stack_layers",
    "stack_mixed_layers",
]
