"""The hexagon structure, read from the geometry of a pattern or model.

A hexagon pattern is made of triangles and parallelograms joined by
creases. Every crease, a valley or mountain line between two panels, has a
triangle on one side and a four-cornered panel on the other, and the creases
of one triangle are all of one kind, which is the triangle's kind: when the
pattern folds, valley triangles stay level at one height and mountain
triangles level above them. The lines and panels say all of this, so no
record of it is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from ...core.topology import hinge_lines

Coordinate: TypeAlias = tuple[float, float]
PointID: TypeAlias = str
SurfaceID: TypeAlias = str
CreaseKind: TypeAlias = Literal["mountain", "valley"]


@dataclass(frozen=True)
class HexagonStructure:
    """The triangles of a hexagon pattern by kind, and its creases."""

    # Triangle ID -> kind, in panel order.
    triangle_kinds: dict[SurfaceID, CreaseKind]
    # Crease line ID -> (its triangle, its four-cornered panel).
    creases: dict[str, tuple[SurfaceID, SurfaceID]]


def _corner_count(surface) -> int:
    return len(surface["vertices"] if isinstance(surface, dict) else surface.vertices)


def hexagon_structure(owner) -> HexagonStructure:
    """Read the hexagon structure of a pattern or model from its geometry.

    Raise ValueError naming the first line or panel that does not fit it:
    a crease that does not join a triangle and a four-cornered panel, a
    triangle with both valley and mountain creases or with no crease at
    all, or a pattern without triangles.
    """
    corners = {sid: _corner_count(surface) for sid, surface in owner.surfaces.items()}
    kinds: dict[SurfaceID, CreaseKind] = {}
    creases = {}
    for line_id, (_, _, kind, panels) in hinge_lines(owner, ("valley", "mountain")).items():
        first, second = panels
        if sorted((corners[first], corners[second])) != [3, 4]:
            raise ValueError(
                f"Crease '{line_id}' joins panels '{first}' and '{second}'; a hexagon "
                "crease joins a triangle and a parallelogram."
            )
        triangle, quad = (first, second) if corners[first] == 3 else (second, first)
        if kinds.setdefault(triangle, kind) != kind:
            raise ValueError(f"Triangle '{triangle}' has both valley and mountain creases.")
        creases[line_id] = triangle, quad
    unlabeled = [sid for sid, count in corners.items() if count == 3 and sid not in kinds]
    if unlabeled:
        raise ValueError(
            f"Triangle '{unlabeled[0]}' has no crease, so it is neither a valley "
            "nor a mountain triangle."
        )
    if not kinds:
        raise ValueError(
            "No hexagon triangles found. Build the pattern with hex_loops(), "
            "hex_rectangle(), or add_hex_unit_cell()."
        )
    triangle_kinds = {sid: kinds[sid] for sid in owner.surfaces if sid in kinds}
    return HexagonStructure(triangle_kinds, creases)
