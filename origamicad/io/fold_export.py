"""FOLD export of patterns and models.

FOLD (https://edemaine.github.io/fold/doc/spec.html) is the JSON format that
origami software, such as Origami Simulator, ORIPA, Oriedita, and Rabbit Ear,
reads. A file holds the material: every panel is a face, its corners listed
counterclockwise in the flat pattern, and every panel side an edge, assigned
by the line along it and, in a folded model, given its fold angle. FOLD has
no circles, so hole punches are left out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .._json import json_ready, write_json
from .._units import mm_per_unit
from ..core.cadder import Cadder
from ..core.two_d_drawer import TwoDDrawer, _check_outline
from .cad_export import model_to_dict

__all__ = ["model_to_fold", "pattern_to_fold", "save_fold"]

# The version of the FOLD specification the files follow.
FOLD_SPEC = 1.2
# Length units FOLD names; lengths in any other unit are written in mm.
_FOLD_UNITS = frozenset({"mm", "cm", "m", "in"})
# A crease folded by less than this, in radians, is written flat and keeps
# its label, as fold_creases tolerates when it compares folds with labels.
_FLAT_ANGLE = 1e-6
# When several lines lie along one panel side, the one the drawer keeps when
# lines overlap counts. Construction lines are not material and never count.
_LINE_RANK = {"side": 0, "rigid": 1, "valley": 2, "mountain": 2}
_CREASE_LETTERS = {"valley": "V", "mountain": "M"}


def pattern_to_fold(
    pattern: TwoDDrawer,
    *,
    title: str | None = None,
    author: str | None = None,
    description: str | None = None,
) -> dict:
    """Return a pattern as FOLD data, a new dictionary with one frame.

    The frame is the crease pattern, without fold angles; see
    :func:`model_to_fold` for what it holds and what raises ValueError.
    """
    if not isinstance(pattern, TwoDDrawer):
        raise TypeError(
            f"pattern_to_fold takes a TwoDDrawer pattern; got {type(pattern).__name__}."
        )
    return model_to_fold(
        Cadder.from_drawer(pattern), title=title, author=author, description=description,
    )


def model_to_fold(
    model: Cadder,
    *,
    title: str | None = None,
    author: str | None = None,
    description: str | None = None,
) -> dict:
    """Return a model as FOLD data, a new dictionary.

    A model that lies flat has one frame, its crease pattern, from its x-y
    coordinates. A folded model has two: its crease pattern, from its
    ``flat_points``, with each crease's fold angle in ``edges_foldAngle``,
    and in ``file_frames`` the folded frame, which takes everything else
    from the crease pattern and gives the 3D coordinates.

    Every panel is a face, its corners counterclockwise in the flat pattern,
    and every panel side an edge, oriented so that the first panel along it
    lies on its left. A side of one panel is a boundary edge, "B". A side
    between two panels is "V" or "M" for a valley or mountain line, "F", a
    crease held flat, for a rigid line, "C", a cut, for a side line, and
    "U", a free hinge, without a line. A fold angle is the change from flat
    in degrees, positive for a valley and negative for a mountain; a crease
    folded to the side opposite its label is assigned the side it folded
    to. Construction lines, lines along no panel side, points no panel uses,
    and hole punches are left out. Lengths keep the model's unit when FOLD
    has it and are written in millimetres otherwise. The IDs of the points,
    lines, and panels, a stacked model's layer of each panel, and ``attrs``
    are kept in entries named ``..._origamicad:...``, which other software
    ignores.

    ValueError is raised for a model without panels, a side of three or
    more panels, two panels on one side of their shared side in the flat
    pattern, the T-junctions and doubled hinges that
    :func:`~origamicad.fold_creases` refuses, a folded model without
    ``flat_points``, and anything :meth:`Cadder.save_json` refuses.
    """
    if not isinstance(model, Cadder):
        raise TypeError(f"model_to_fold takes a Cadder model; got {type(model).__name__}.")
    data = _file_entries(title, author, description)
    model_to_dict(model)  # refuses what the JSON writer refuses
    if not model.surfaces:
        raise ValueError("The model has no panels, and a FOLD file holds panels.")
    folded = not model._is_flat()
    layout = _flat_layout(model, folded)
    model._check_joints(model._hinge_lines(("valley", "mountain", "rigid")))

    face_ids = list(model.surfaces)
    faces = [
        _counterclockwise(sid, model._surface_vertices(sid), layout) for sid in face_ids
    ]
    used = {pid for corners in faces for pid in corners}
    vertex_ids = [pid for pid in model.point_ids if pid in used]
    vertex = {pid: index for index, pid in enumerate(vertex_ids)}

    # Edges as (start, end) point IDs, with the first panel along each on
    # its left: the panels run counterclockwise, so a second panel runs the
    # other way along it.
    edges: list[tuple[str, str]] = []
    edges_faces: list[list] = []
    edge_of: dict[frozenset, int] = {}
    faces_edges = []
    for face, corners in enumerate(faces):
        sides = []
        for start, end in zip(corners, corners[1:] + corners[:1]):
            key = frozenset((start, end))
            edge = edge_of.get(key)
            if edge is None:
                edge = edge_of[key] = len(edges)
                edges.append((start, end))
                edges_faces.append([face, None])
            else:
                _check_second_panel(face_ids, edges[edge], edges_faces[edge], face, start)
                edges_faces[edge][1] = face
            sides.append(edge)
        faces_edges.append(sides)

    line_on: dict[frozenset, tuple[str, str]] = {}
    for line_id in model.lines:
        start, end, kind = model._line_info(line_id)
        key = frozenset((start, end))
        if kind not in _LINE_RANK or key not in edge_of:
            continue
        if key not in line_on or _LINE_RANK[kind] > _LINE_RANK[line_on[key][1]]:
            line_on[key] = (line_id, kind)

    line_ids, assignments, angles = [], [], []
    for (start, end), (left, right) in zip(edges, edges_faces):
        line_id, kind = line_on.get(frozenset((start, end)), (None, None))
        angle = 0.0
        if right is None:
            letter = "B"
        elif kind in _CREASE_LETTERS:
            letter = _CREASE_LETTERS[kind]
            if folded:
                first, second = face_ids[left], face_ids[right]
                increment = model._flat_increment(
                    start, end,
                    model._far_vertex(first, start, end),
                    model._far_vertex(second, start, end),
                    flat_now=False,
                )
                if abs(increment) > _FLAT_ANGLE:
                    letter = "V" if increment > 0.0 else "M"
                    angle = float(np.degrees(increment))
        elif kind == "rigid":
            letter = "F"
        elif kind == "side":
            letter = "C"
        else:
            letter = "U"
        line_ids.append(line_id)
        assignments.append(letter)
        angles.append(angle)

    unit, scale = model.unit, 1.0
    if unit not in _FOLD_UNITS:
        unit, scale = "mm", mm_per_unit(unit)

    def coordinates(rows) -> list[list[float]]:
        return [[float(value) * scale for value in row] for row in rows]

    attributes = [
        "manifold",
        "orientable",
        "convexFaces" if all(_is_convex(corners, layout) for corners in faces) else "nonConvexFaces",
        "cuts" if "C" in assignments else "noCuts",
        "noJoins",
    ]
    data.update({
        "frame_classes": ["creasePattern"],
        "frame_attributes": ["2D", *attributes],
        "frame_unit": unit,
        "vertices_coords": coordinates(layout[pid] for pid in vertex_ids),
        "edges_vertices": [[vertex[start], vertex[end]] for start, end in edges],
        "edges_assignment": assignments,
    })
    if folded:
        data["edges_foldAngle"] = angles
    data.update({
        "edges_faces": edges_faces,
        "faces_vertices": [[vertex[pid] for pid in corners] for corners in faces],
        "faces_edges": faces_edges,
        "vertices_origamicad:id": vertex_ids,
        "edges_origamicad:id": line_ids,
        "faces_origamicad:id": face_ids,
    })
    if model.layers:
        layer_of = {sid: index for index, layer in enumerate(model.layers) for sid in layer}
        data["faces_origamicad:layer"] = [layer_of.get(sid) for sid in face_ids]
    if model.attrs:
        data["frame_origamicad:attrs"] = json_ready(model.attrs, "attrs")
    if folded:
        touching = ["selfTouching"] if len(model.layers) > 1 else []
        data["file_frames"] = [{
            "frame_classes": ["foldedForm"],
            "frame_attributes": ["3D", *attributes, *touching],
            "frame_parent": 0,
            "frame_inherit": True,
            "vertices_coords": coordinates(model.point_array(pid) for pid in vertex_ids),
        }]
    return data


def save_fold(
    item: TwoDDrawer | Cadder,
    filename: str | Path,
    *,
    title: str | None = None,
    author: str | None = None,
    description: str | None = None,
) -> Path:
    """Write a pattern or a model as a FOLD file and return its path.

    See :func:`pattern_to_fold` and :func:`model_to_fold`. The whole file is
    made before it is written, so data that raises leaves an existing file
    as it was.
    """
    options = {"title": title, "author": author, "description": description}
    if isinstance(item, TwoDDrawer):
        data = pattern_to_fold(item, **options)
    elif isinstance(item, Cadder):
        data = model_to_fold(item, **options)
    else:
        raise TypeError(
            "save_fold writes a TwoDDrawer pattern or a Cadder model; "
            f"got {type(item).__name__}."
        )
    return write_json(data, filename)


def _file_entries(title, author, description) -> dict:
    """The file metadata: specification, creator, and the texts given."""
    from .. import __version__

    entries = {"file_spec": FOLD_SPEC, "file_creator": f"OrigamiCAD {__version__}"}
    for name, value in (("author", author), ("title", title), ("description", description)):
        if value is None:
            continue
        if not isinstance(value, str):
            raise TypeError(f"{name} must be text; got {type(value).__name__}.")
        entries[f"file_{name}"] = value
    entries["file_classes"] = ["singleModel"]
    return entries


def _flat_layout(model: Cadder, folded: bool) -> dict:
    """Where the panel corners lie in the flat pattern, (x, y) by point ID."""
    corners = dict.fromkeys(
        pid for sid in model.surfaces for pid in model._surface_vertices(sid)
    )
    if not folded:
        return {pid: tuple(float(v) for v in model.point_array(pid)[:2]) for pid in corners}
    missing = [pid for pid in corners if pid not in model.flat_points]
    if missing:
        raise ValueError(
            "A FOLD file of a folded model starts with its flat crease pattern, "
            "which needs the model's flat coordinates (flat_points); a model "
            f"made from a pattern keeps them. Points without them: {missing[:5]}."
        )
    return {pid: tuple(float(v) for v in model.flat_points[pid]) for pid in corners}


def _counterclockwise(surface_id: str, corners: list, layout: dict) -> list:
    """A panel's corners counterclockwise in the flat pattern, first corner first."""
    points = np.array([layout[pid] for pid in corners], dtype=float)
    _check_outline(surface_id, corners, points)
    x, y = points[:, 0], points[:, 1]
    twice_area = float(x @ np.roll(y, -1) - np.roll(x, -1) @ y)
    return list(corners) if twice_area > 0.0 else corners[:1] + corners[:0:-1]


def _check_second_panel(face_ids, edge, faces, face, start) -> None:
    """Raise ValueError unless ``face`` may be the second panel along ``edge``."""
    if faces[1] is not None:
        panels = ", ".join(repr(face_ids[f]) for f in (*faces, face))
        raise ValueError(
            f"The panel side {edge[0]}-{edge[1]} belongs to the panels {panels}; "
            "a FOLD edge joins at most two panels."
        )
    if edge[0] == start:
        raise ValueError(
            f"The panels {face_ids[faces[0]]!r} and {face_ids[face]!r} lie on the "
            f"same side of their shared side {edge[0]}-{edge[1]} in the flat "
            "pattern, so they overlap."
        )


def _is_convex(corners: list, layout: dict) -> bool:
    """Whether a counterclockwise panel turns left, or goes straight, at every corner."""
    points = np.array([layout[pid] for pid in corners], dtype=float)
    sides = np.roll(points, -1, axis=0) - points
    following = np.roll(sides, -1, axis=0)
    turns = sides[:, 0] * following[:, 1] - sides[:, 1] * following[:, 0]
    lengths = np.linalg.norm(sides, axis=1)
    return bool(np.all(turns >= -1e-12 * lengths * np.roll(lengths, -1)))
