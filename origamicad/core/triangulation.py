"""Triangles that cover a panel and leave its holes open."""

from __future__ import annotations

import numpy as np

from .holes import frame_polygon, panel_frame


def _strictly_convex(polygon: np.ndarray) -> bool:
    """Whether every corner of a polygon turns the same way, none straight."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    scale = float(np.max(np.abs(polygon - polygon[0]))) ** 2
    tolerance = 1e-12 * max(scale, 1e-300)
    return bool(np.all(turns > tolerance) or np.all(turns < -tolerance))


def panel_triangles(surface_id: str, corners, holes=()) -> np.ndarray:
    """Triangles that cover a planar panel, without its holes.

    ``corners`` are the panel's corners in order, as rows of 3 coordinates,
    and ``holes`` rings of corners inside it. Return an array of shape
    (triangles, 3, 3) whose triangles turn the way the panel's corners do
    and use only the given corners. A strictly convex panel without holes
    is fanned from its first corner. Any other panel, concave, with
    straight corners, or punched, gets a constrained Delaunay triangulation
    in its own plane, which follows its outline and the holes' outlines.
    A panel without area raises ValueError.
    """
    corners = np.asarray(corners, dtype=float)
    rings = [np.asarray(ring, dtype=float) for ring in holes]
    frame = panel_frame(surface_id, corners)
    outline = frame_polygon(frame, corners)
    if not rings and _strictly_convex(outline):
        return np.array([
            [corners[0], corners[index], corners[index + 1]]
            for index in range(1, len(corners) - 1)
        ])

    import shapely
    from shapely.geometry import Polygon

    flat_rings = [frame_polygon(frame, ring) for ring in rings]
    points = np.vstack([corners, *rings])
    flat_points = np.vstack([outline, *flat_rings])
    index_of = {tuple(point): index for index, point in enumerate(flat_points)}
    pieces = shapely.constrained_delaunay_triangles(Polygon(outline, flat_rings))
    normal = frame[3]
    triangles = []
    for piece in getattr(pieces, "geoms", ()):
        indices = []
        for point in np.asarray(piece.exterior.coords)[:3]:
            index = index_of.get(tuple(point))
            if index is None:
                index = int(np.argmin(np.linalg.norm(flat_points - point, axis=1)))
            indices.append(index)
        triangle = points[indices]
        area_normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        turn = float(area_normal @ normal)
        if abs(turn) <= 1e-12 * float(np.max(np.abs(flat_points))) ** 2:
            continue  # a sliver along a straight run of corners covers nothing
        triangles.append(triangle if turn > 0.0 else triangle[[0, 2, 1]])
    return np.array(triangles).reshape(-1, 3, 3)
