"""Reusable crease-pattern generators and pattern-specific operations."""

from .hexagon import (
    CargoSize,
    calculate_cargo_height,
    calculate_cargo_size,
    fold,
    hex_loops,
    hex_rectangle,
    stack_layers,
    stack_mixed_layers,
)

__all__ = [
    "CargoSize",
    "calculate_cargo_height",
    "calculate_cargo_size",
    "fold",
    "hex_loops",
    "hex_rectangle",
    "stack_layers",
    "stack_mixed_layers",
]
