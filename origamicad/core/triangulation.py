"""Panel outlines: whether corners outline a panel, and triangles that cover it."""

from __future__ import annotations

import math

import numpy as np

from .holes import frame_polygon, panel_frame


def _in_plane(points) -> tuple[list[tuple[float, float]], float] | str:
    """Corners as (x, y) pairs relative to the first, and the panel's size.

    Corners in 3D are placed in the plane of a large triangle of them: the
    first corner, the corner farthest from it, and the corner farthest from
    the line through those two. Return the reason instead when there is no
    plane, because the corners are collinear or all at one place.
    """
    if len(points[0]) == 2:
        x0, y0 = points[0]
        offsets = [(x - x0, y - y0, 0.0) for x, y in points]
    else:
        x0, y0, z0 = points[0]
        offsets = [(x - x0, y - y0, z - z0) for x, y, z in points]
    reach, far = 0.0, offsets[0]
    for offset in offsets:
        x, y, z = offset
        if x * x + y * y + z * z > reach:
            reach, far = x * x + y * y + z * z, offset
    extent = math.sqrt(reach)
    if not extent > 0.0:
        return "has all its corners at one place"
    ux, uy, uz = far[0] / extent, far[1] / extent, far[2] / extent
    span, side = 0.0, None
    for x, y, z in offsets:
        along = x * ux + y * uy + z * uz
        across = (x - along * ux, y - along * uy, z - along * uz)
        distance = across[0] * across[0] + across[1] * across[1] + across[2] * across[2]
        if distance > span:
            span, side = distance, across
    span = math.sqrt(span)
    if not span > 1e-12 * extent:
        return "has no area: its corners are collinear"
    if len(points[0]) == 2:
        return [(x, y) for x, y, _ in offsets], extent
    vx, vy, vz = side[0] / span, side[1] / span, side[2] / span
    return [
        (x * ux + y * uy + z * uz, x * vx + y * vy + z * vz) for x, y, z in offsets
    ], extent


def outline_problem(corners, names=None) -> str | None:
    """What keeps a panel's corners from outlining a panel, or None.

    ``corners`` are the corners in order, as rows of 2 or 3 coordinates, and
    ``names`` their point IDs, which the answer quotes. A panel is a simple
    polygon: it has area, no two corners in a row lie at one place, and its
    outline neither crosses nor touches itself. A straight corner, one on
    the line between its neighbours, is fine. The tests are relative to the
    panel's size, so they do not depend on the unit. The answer completes a
    sentence about the panel, as in "has no area: its corners are collinear".
    """
    points = [tuple(map(float, corner)) for corner in corners]
    count = len(points)
    if count < 3:
        return "has fewer than 3 corners"

    def name(index):
        return repr(names[index]) if names is not None else f"corner {index % count}"

    flat = _in_plane(points)
    if isinstance(flat, str):
        return flat
    outline, extent = flat
    # edges[k] arrives at corner k from the corner before it.
    edges, lengths = [], []
    px, py = outline[-1]
    for x, y in outline:
        edges.append((x - px, y - py))
        lengths.append(math.hypot(x - px, y - py))
        px, py = x, y
    for k, length in enumerate(lengths):
        if length <= 1e-12 * extent:
            return f"has two corners at one place, {name(k - 1)} and {name(k)}"
    turning, left, right = 0.0, False, False
    for k in range(count):
        ax, ay = edges[k]
        bx, by = edges[(k + 1) % count]
        cross, dot = ax * by - ay * bx, ax * bx + ay * by
        if abs(cross) <= 1e-12 * lengths[k] * lengths[(k + 1) % count]:
            if dot < 0.0:
                return f"turns back on itself at {name(k)}"
            continue  # a straight corner
        if cross > 0.0:
            left = True
        else:
            right = True
        turning += math.atan2(cross, dot)
    # Every corner turning one way, once around in all, is a convex panel.
    # A star turns one way at every corner too, but goes around twice.
    if left != right and abs(abs(turning) - 2.0 * math.pi) < 1e-6:
        return None
    from shapely.geometry import Polygon

    if not Polygon(outline).is_valid:
        return "has an outline that crosses or touches itself"
    return None


def _strictly_convex(polygon: np.ndarray) -> bool:
    """Whether every corner of a polygon turns the same way, none straight,
    once around: a star turns the same way at every corner too."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    scale = float(np.max(np.abs(polygon - polygon[0]))) ** 2
    tolerance = 1e-12 * max(scale, 1e-300)
    if not (np.all(turns > tolerance) or np.all(turns < -tolerance)):
        return False
    ahead = np.einsum("ij,ij->i", edges, following)
    return abs(abs(float(np.sum(np.arctan2(turns, ahead)))) - 2.0 * np.pi) < 1e-6


def panel_triangles(surface_id: str, corners, holes=()) -> np.ndarray:
    """Triangles that cover a planar panel, without its holes.

    ``corners`` are the panel's corners in order, as rows of 3 coordinates,
    and ``holes`` rings of corners inside it. Return an array of shape
    (triangles, 3, 3) whose triangles turn the way the panel's corners do
    and use only the given corners. A strictly convex panel without holes
    is fanned from its first corner. Any other panel, concave, with
    straight corners, or punched, gets a constrained Delaunay triangulation
    in its own plane, which follows its outline and the holes' outlines.
    Corners that do not outline a panel (see :func:`outline_problem`), such
    as an outline that crosses itself, raise ValueError.
    """
    corners = np.asarray(corners, dtype=float)
    rings = [np.asarray(ring, dtype=float) for ring in holes]
    try:
        frame = panel_frame(surface_id, corners)
    except ValueError:
        problem = outline_problem(corners)
        if problem is not None:
            raise ValueError(f"Panel '{surface_id}' {problem}.") from None
        raise
    outline = frame_polygon(frame, corners)
    if not rings and _strictly_convex(outline):
        return np.array([
            [corners[0], corners[index], corners[index + 1]]
            for index in range(1, len(corners) - 1)
        ])
    problem = outline_problem(outline)
    if problem is not None:
        raise ValueError(f"Panel '{surface_id}' {problem}.")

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
