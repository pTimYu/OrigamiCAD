"""Panels as faces that all turn the same way, for the FOLD and OBJ exporters.

A face lists its panel's corners counterclockwise in the flat pattern. Every
face's normal then points up, toward +z of the flat pattern, the side valley
creases fold to, and two faces that share a side run along it in opposite
directions.
"""

from __future__ import annotations

import numpy as np

from ..core.two_d_drawer import _check_outline


def panel_corners(model) -> list[str]:
    """Every panel corner once, in the order the panels use them."""
    return list(dict.fromkeys(
        pid for sid in model.surfaces for pid in model._surface_vertices(sid)
    ))


def flat_layout(model, folded: bool) -> dict | None:
    """Where the panel corners lie in the flat pattern, (x, y) by point ID.

    A model that lies flat is its own flat pattern. A folded model's is its
    ``flat_points``, and None when some panel corner has none.
    """
    corners = panel_corners(model)
    if not folded:
        return {pid: tuple(float(v) for v in model.point_array(pid)[:2]) for pid in corners}
    if any(pid not in model.flat_points for pid in corners):
        return None
    return {pid: tuple(float(v) for v in model.flat_points[pid]) for pid in corners}


def counterclockwise(surface_id: str, corners: list, layout: dict) -> list:
    """A panel's corners counterclockwise in the flat pattern, first corner first."""
    points = np.array([layout[pid] for pid in corners], dtype=float)
    _check_outline(surface_id, corners, points)
    x, y = points[:, 0], points[:, 1]
    twice_area = float(x @ np.roll(y, -1) - np.roll(x, -1) @ y)
    return list(corners) if twice_area > 0.0 else corners[:1] + corners[:0:-1]


def used_points(model, faces) -> list[str]:
    """The points the faces use, in the model's point order."""
    used = {pid for corners in faces for pid in corners}
    return [pid for pid in model.point_ids if pid in used]
