"""Wavefront OBJ export of patterns and models.

OBJ is the plain-text mesh format most 3D software reads, such as Blender,
Rhino, and MeshLab, and so does the MERLIN2 origami simulator: its ReadOBJ
builds its nodes and panels from the "v" and "f" lines and skips every other
line. The files are written so that they load there: each vertex is a "v"
line of three numbers, every vertex belongs to a face, faces refer to
vertices by their numbers from 1, and no line starts with a space. Lines
that MERLIN2 skips carry the rest: comments, the object's name, a group per
stacked layer, and texture coordinates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.cadder import Cadder
from ..core.holes import HOLE_SEGMENTS, hole_outline, panel_frame
from ..core.triangulation import panel_triangles
from ..core.two_d_drawer import TwoDDrawer
from ._panel_faces import counterclockwise, flat_layout, panel_corners, used_points
from .cad_export import _number, _safe_name, model_to_dict

__all__ = ["model_to_obj", "pattern_to_obj", "save_obj"]


def pattern_to_obj(
    pattern: TwoDDrawer,
    *,
    triangulate: bool = False,
    uv: bool = False,
    name: str = "OrigamiCAD",
) -> str:
    """Return a pattern as OBJ text: its panels, flat at z = 0.

    See :func:`model_to_obj` for what the text holds and for the options.
    """
    if not isinstance(pattern, TwoDDrawer):
        raise TypeError(
            f"pattern_to_obj takes a TwoDDrawer pattern; got {type(pattern).__name__}."
        )
    return model_to_obj(Cadder.from_drawer(pattern), triangulate=triangulate, uv=uv, name=name)


def model_to_obj(
    model: Cadder,
    *,
    flat: bool = False,
    triangulate: bool = False,
    uv: bool = False,
    name: str = "OrigamiCAD",
) -> str:
    """Return a model as OBJ text.

    The text holds the model where it is now, folded or flat, or with
    ``flat=True`` its flat pattern, at z = 0. Every panel is one face, its
    corners counterclockwise in the flat pattern, so that all faces turn
    the same way; a folded model without ``flat_points`` keeps its panels'
    own corner order. The points the panels use are the vertices, numbered
    from 1 in point order, and the other points are left out. The length
    unit is named in a comment, as OBJ has none.

    ``triangulate=True`` splits each panel into triangles, which leave its
    hole punches open, each hole outlined by 32 corners, whose vertices
    follow the points'. Whole panels, the default, leave hole punches out.
    MERLIN2 makes a fold hinge of every side two faces share and builds its
    own hinges inside each face, so give it whole panels.

    ``uv=True`` adds texture coordinates, the flat pattern scaled into the
    unit square with its proportions kept, so that an image of the crease
    pattern lies on the folded model. ``name`` names the object. A stacked
    model's faces are grouped by layer, as ``layer_<index>``.

    ValueError is raised for a model without panels, for ``flat=True`` or
    ``uv=True`` on a folded model without ``flat_points``, and for anything
    :meth:`Cadder.save_json` refuses.
    """
    from .. import __version__

    if not isinstance(model, Cadder):
        raise TypeError(f"model_to_obj takes a Cadder model; got {type(model).__name__}.")
    for option, value in (("flat", flat), ("triangulate", triangulate), ("uv", uv)):
        if not isinstance(value, bool):
            raise TypeError(f"{option} must be True or False; got {value!r}.")
    model_to_dict(model)  # refuses what the JSON writer refuses
    if not model.surfaces:
        raise ValueError("The model has no panels, and an OBJ file holds panels.")
    layout = flat_layout(model, not model._is_flat())
    if layout is None and (flat or uv):
        missing = [pid for pid in panel_corners(model) if pid not in model.flat_points]
        raise ValueError(
            "The flat pattern (flat=True) and texture coordinates (uv=True) "
            "need the model's flat coordinates (flat_points); a model made "
            f"from a pattern keeps them. Points without them: {missing[:5]}."
        )

    face_ids = list(model.surfaces)
    if layout is None:
        faces = [model._surface_vertices(sid) for sid in face_ids]
    else:
        faces = [
            counterclockwise(sid, model._surface_vertices(sid), layout) for sid in face_ids
        ]

    # Vertices by key: point IDs, and (panel, hole, corner) for hole outlines.
    keys: list = used_points(model, faces)
    if flat:
        places = {pid: np.array([*layout[pid], 0.0]) for pid in keys}
    else:
        places = {pid: model.point_array(pid) for pid in keys}
    flat_places = {pid: layout[pid] for pid in keys} if uv else {}

    polygons = list(zip(face_ids, faces))
    if triangulate:
        polygons = []
        for sid, corners in zip(face_ids, faces):
            flat_rings = _flat_hole_rings(model, sid, layout) if (flat or uv) else []
            rings = flat_rings if flat else model._hole_outlines(sid)
            ring_keys = [
                [(sid, hole, corner) for corner in range(len(ring))]
                for hole, ring in enumerate(rings)
            ]
            for ring_key, ring in zip(ring_keys, rings):
                places.update(zip(ring_key, ring))
                keys.extend(ring_key)
            for ring_key, ring in zip(ring_keys, flat_rings if uv else []):
                flat_places.update((key, tuple(point[:2])) for key, point in zip(ring_key, ring))
            outline = np.array([places[pid] for pid in corners])
            # The triangles reuse the very corners they are given.
            key_of = {
                tuple(point): key
                for point, key in zip(
                    np.vstack([outline, *rings]),
                    [*corners, *(key for ring_key in ring_keys for key in ring_key)],
                )
            }
            polygons.extend(
                (sid, [key_of[tuple(point)] for point in triangle])
                for triangle in panel_triangles(sid, outline, rings)
            )

    number = {key: index for index, key in enumerate(keys, start=1)}
    lines = [
        f"# OrigamiCAD {__version__}",
        f"# Length unit: {model.unit}",
        f"o {_safe_name(name)}",
    ]
    lines.extend(
        f"v {_number(x)} {_number(y)} {_number(z)}" for x, y, z in (places[key] for key in keys)
    )
    if uv:
        xy = np.array([flat_places[key] for key in keys], dtype=float)
        low = xy.min(axis=0)
        size = float(np.max(xy.max(axis=0) - low)) or 1.0
        lines.extend(f"vt {_number(u)} {_number(v)}" for u, v in (xy - low) / size)

    layer_of = {sid: index for index, layer in enumerate(model.layers) for sid in layer}
    group = None
    for sid, corners in polygons:
        if model.layers:
            layer = f"layer_{layer_of[sid]}" if sid in layer_of else "unlayered"
            if layer != group:
                lines.append(f"g {layer}")
                group = layer
        references = (f"{number[key]}/{number[key]}" if uv else str(number[key]) for key in corners)
        lines.append("f " + " ".join(references))
    return "\n".join(lines) + "\n"


def save_obj(item: TwoDDrawer | Cadder, filename: str | Path, **options) -> Path:
    """Write a pattern or a model as an OBJ file and return its path.

    ``options`` are those of :func:`pattern_to_obj` or :func:`model_to_obj`.
    The whole text is made before the file is written, so data that raises
    leaves an existing file as it was.
    """
    if isinstance(item, TwoDDrawer):
        text = pattern_to_obj(item, **options)
    elif isinstance(item, Cadder):
        text = model_to_obj(item, **options)
    else:
        raise TypeError(
            "save_obj writes a TwoDDrawer pattern or a Cadder model; "
            f"got {type(item).__name__}."
        )
    path = Path(filename)
    path.write_text(text, encoding="ascii", newline="\n")
    return path


def _flat_hole_rings(model: Cadder, surface_id: str, layout: dict) -> list[np.ndarray]:
    """Each hole of a panel outlined in the flat pattern, at z = 0.

    The outline's corners match those :meth:`Cadder._hole_outlines` gives
    where the panel is now, one for one, as both follow the panel's frame.
    """
    holes = model._surface_holes(surface_id)
    if not holes:
        return []
    corners = np.array([[*layout[pid], 0.0] for pid in model._surface_vertices(surface_id)])
    frame = panel_frame(surface_id, corners)
    return [hole_outline(frame, hole, HOLE_SEGMENTS) for hole in holes]
