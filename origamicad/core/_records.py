"""The 2D and 3D JSON formats: their entries, and checks of what is read.

The readers raise ValueError naming the record, so a damaged file fails when
it is loaded rather than later, in a drawing, fold, or export. The savers run
:func:`check_loadable`, so a file that is written can be read back.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from typing import List, Tuple

from .._validation import finite
from .holes import read_holes
from .triangulation import outline_problem

# The "format" entries of the 2D and 3D JSON files' metadata.
PATTERN_FORMAT = "OrigamiCAD 2D"
MODEL_FORMAT = "OrigamiCAD 3D"

# Top-level entries of the 2D and 3D formats; the readers refuse any other.
PATTERN_JSON_KEYS = frozenset({"metadata", "points", "lines", "surfaces", "attrs"})
MODEL_JSON_KEYS = frozenset({
    "metadata", "points", "lines", "surfaces", "flat_points", "layers", "attrs",
})

# The kinds a line may have.
LINE_KINDS = ("valley", "mountain", "side", "rigid", "construction")


def loaded_info(metadata) -> Mapping:
    """The ``metadata`` entry of loaded JSON data."""
    if not isinstance(metadata, Mapping):
        raise ValueError("The data must be a JSON object (a dict).")
    info = metadata.get("metadata", {})
    if not isinstance(info, Mapping):
        raise ValueError("The 'metadata' entry must be a JSON object.")
    return info


def loaded_table(metadata: Mapping, key: str) -> Mapping:
    table = metadata.get(key, {})
    if not isinstance(table, Mapping):
        raise ValueError(f"The '{key}' entry must be a JSON object.")
    return table


def loaded_coordinates(point_id, coords, size: int) -> list[float]:
    """A point's ``size`` finite coordinates."""
    if isinstance(coords, (str, bytes)) or not hasattr(coords, "__len__") or len(coords) != size:
        raise ValueError(f"Point '{point_id}' must be a list of {size} coordinates.")
    return [finite(f"Point '{point_id}' coordinate", value) for value in coords]


def loaded_line(line_id, line, points) -> Tuple[str, str, str]:
    """A loaded line's start, end, and kind; a line without a kind is a side."""
    if not isinstance(line, Mapping) or "start" not in line or "end" not in line:
        raise ValueError(f"Line '{line_id}' needs a start and an end point.")
    start, end, kind = line["start"], line["end"], line.get("kind", "side")
    if not isinstance(kind, str) or kind not in LINE_KINDS:
        raise ValueError(
            f"Line '{line_id}' has the unknown kind {kind!r}. "
            f"Allowed: {', '.join(LINE_KINDS)}."
        )
    for point_id in (start, end):
        if not isinstance(point_id, str) or point_id not in points:
            raise ValueError(f"Line '{line_id}' uses the missing point {point_id!r}.")
    if start == end:
        raise ValueError(f"Line '{line_id}' starts and ends at point '{start}'.")
    return start, end, kind


def loaded_vertices(surface_id, surface, points) -> List[str]:
    """A loaded surface's vertex IDs: at least 3 distinct existing points."""
    vertices = surface.get("vertices") if isinstance(surface, Mapping) else None
    if not isinstance(vertices, list) or not all(isinstance(pid, str) for pid in vertices):
        raise ValueError(f"Surface '{surface_id}' needs a list of vertex point IDs.")
    if len(vertices) < 3 or len(set(vertices)) != len(vertices):
        raise ValueError(f"Surface '{surface_id}' needs at least 3 distinct vertices.")
    for point_id in vertices:
        if point_id not in points:
            raise ValueError(f"Surface '{surface_id}' uses the missing point '{point_id}'.")
    return list(vertices)


def check_outline(surface_id, vertices, corners) -> None:
    """Raise ValueError unless a loaded panel's corners outline a panel.

    ``corners`` are the coordinates of ``vertices``, 2 or 3 per point; see
    :func:`outline_problem` for what a panel needs.
    """
    problem = outline_problem(corners, vertices)
    if problem is not None:
        raise ValueError(f"Panel '{surface_id}' {problem}.")


def check_entries(metadata: Mapping, known_keys) -> None:
    """Raise ValueError for top-level entries that are not ``known_keys``.

    Such entries come from another version of the format, which this one
    does not read; reading on would drop or misread what they hold.
    """
    unknown = sorted(str(key) for key in metadata if key not in known_keys)
    if unknown:
        raise ValueError(
            f"The data has entries this version does not read: {', '.join(unknown)}. "
            "It may come from another version of OrigamiCAD; draw or save it again."
        )


def loaded_attrs(metadata: Mapping) -> dict:
    """The ``attrs`` entry of loaded data, as new data."""
    stored = metadata.get("attrs", {})
    if not isinstance(stored, Mapping):
        raise ValueError("The 'attrs' entry must be a JSON object.")
    return copy.deepcopy(dict(stored))


def loaded_flat_points(metadata: Mapping, points) -> dict:
    """The flat (x, y) coordinates of a 3D file's points, by point ID."""
    flat = {}
    for point_id, coords in loaded_table(metadata, "flat_points").items():
        if point_id not in points:
            raise ValueError(f"Flat coordinates are given for the missing point {point_id!r}.")
        if isinstance(coords, (str, bytes)) or not hasattr(coords, "__len__") or len(coords) != 2:
            raise ValueError(
                f"The flat coordinates of point '{point_id}' must be a list of 2 numbers."
            )
        flat[point_id] = tuple(
            finite(f"Flat coordinate of point '{point_id}'", value) for value in coords
        )
    return flat


def loaded_layers(metadata: Mapping, surfaces) -> list[list[str]]:
    """The layers of a 3D file: lists of the panel IDs of each layer."""
    layers = metadata.get("layers", [])
    if not isinstance(layers, list) or not all(
        isinstance(layer, list) and all(isinstance(sid, str) for sid in layer) for layer in layers
    ):
        raise ValueError("The 'layers' entry must be a list of lists of panel IDs.")
    for index, layer in enumerate(layers):
        missing = [sid for sid in layer if sid not in surfaces]
        if missing:
            raise ValueError(f"Layer {index} lists missing panels: {missing[:5]}.")
    return [list(layer) for layer in layers]


def check_loadable(data: Mapping) -> None:
    """Raise ValueError for data that the readers would refuse.

    The savers run this, so a file that is written can be read back.
    """
    points, surfaces = data["points"], data["surfaces"]
    dimension = data["metadata"]["dimension"]
    for line_id, line in data["lines"].items():
        loaded_line(line_id, line, points)
    for surface_id, surface in surfaces.items():
        vertices = loaded_vertices(surface_id, surface, points)
        corners = [points[pid] for pid in vertices]
        check_outline(surface_id, vertices, corners)
        read_holes(surface_id, surface, corners, dimension)
    loaded_flat_points(data, points)
    loaded_layers(data, surfaces)
