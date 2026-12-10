"""Connectivity of panels and lines in 2D and 3D.

The functions take a pattern or a model: their panels and lines may be
records (2D) or dictionaries (3D). Panels are joined only at the corners
they share, so connectivity follows from point IDs alone; only
:func:`t_junctions`, which finds the places where that disagrees with the
geometry, reads coordinates.
"""

from itertools import combinations

import numpy as np


def _corners(surface) -> list:
    return list(surface["vertices"] if isinstance(surface, dict) else surface.vertices)


def _line(line) -> tuple:
    if isinstance(line, dict):
        return line["start"], line["end"], line["kind"]
    return line.start, line.end, line.kind


def surface_topology(owner):
    """Snapshot public connectivity, including order and in-place edits."""
    return tuple(
        (sid, tuple(_corners(surface)))
        for sid, surface in owner.surfaces.items()
    )


def canonical_panel_cycle(vertices) -> tuple[str, ...]:
    """A panel's distinct corner IDs in a common starting position and winding."""
    corners = tuple(vertices)
    if not corners:
        return ()
    start = corners.index(min(corners))
    forward = corners[start:] + corners[:start]
    return min(forward, forward[:1] + forward[:0:-1])


def panels_by_edge(owner) -> dict:
    """The panels along each panel edge: {frozenset of its two corners: [panel IDs]}."""
    panels_of_edge: dict[frozenset, list] = {}
    for sid, surface in owner.surfaces.items():
        corners = _corners(surface)
        for index, pid in enumerate(corners):
            edge = frozenset((pid, corners[(index + 1) % len(corners)]))
            panels_of_edge.setdefault(edge, []).append(sid)
    return panels_of_edge


def hinge_lines(owner, kinds) -> dict:
    """Lines of ``kinds`` shared by exactly two panels.

    Return {line ID: (start, end, kind, [its two panels])}, in line order.
    """
    panels_of_edge = panels_by_edge(owner)
    hinges = {}
    for lid, line in owner.lines.items():
        start, end, kind = _line(line)
        panels = panels_of_edge.get(frozenset((start, end)), [])
        if kind in kinds and len(panels) == 2:
            hinges[lid] = start, end, kind, panels
    return hinges


def t_junctions(owner, layout) -> list[tuple[str, str, tuple[str, str]]]:
    """Corners of panels that lie inside an edge of another panel.

    ``layout`` maps each panel corner to its place, as 2 or 3 coordinates.
    Panels are joined only at the corners they share, so a corner inside the
    edge of a panel that does not have it as a corner, a T-junction, leaves
    the two apart there. Return (corner, panel, (edge start, edge end)) for
    each, in panel order. A corner is inside an edge when it lies within
    1e-9 of the edge's length of it and that far from its ends, so the test
    does not depend on the unit.
    """
    from scipy.spatial import cKDTree

    corners_of = {sid: _corners(surface) for sid, surface in owner.surfaces.items()}
    corner_ids = list(dict.fromkeys(pid for corners in corners_of.values() for pid in corners))
    if not corner_ids:
        return []
    position = {pid: index for index, pid in enumerate(corner_ids)}
    places = np.array([layout[pid] for pid in corner_ids], dtype=float)
    edges = [
        (sid, corners[index], corners[(index + 1) % len(corners)])
        for sid, corners in corners_of.items()
        for index in range(len(corners))
    ]
    starts = places[[position[start] for _, start, _ in edges]]
    directions = places[[position[end] for _, _, end in edges]] - starts
    lengths = np.linalg.norm(directions, axis=1)
    nearby = cKDTree(places).query_ball_point(
        starts + 0.5 * directions, 0.5 * lengths * (1.0 + 1e-9),
    )
    found = []
    for index, near in enumerate(nearby):
        if len(near) <= 2 or not lengths[index] > 0.0:
            continue  # only the edge's own ends are near it
        sid, start, end = edges[index]
        length, direction = float(lengths[index]), directions[index]
        for other in near:
            pid = corner_ids[other]
            if pid in corners_of[sid]:
                continue
            offset = places[other] - starts[index]
            along = float(offset @ direction) / (length * length)
            if not 1e-9 < along < 1.0 - 1e-9:
                continue
            if float(np.linalg.norm(offset - along * direction)) <= 1e-9 * length:
                found.append((pid, sid, (start, end)))
    return found


def connected_panels(owner) -> list[list]:
    """The panels in pieces that share no point with each other.

    Each piece lists its panels in panel order, and the pieces come in the
    order of their first panels.
    """
    parent = {sid: sid for sid in owner.surfaces}

    def root(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    panel_of_point = {}
    for sid, surface in owner.surfaces.items():
        for pid in _corners(surface):
            other = panel_of_point.setdefault(pid, sid)
            parent[root(sid)] = root(other)
    pieces: dict = {}
    for sid in owner.surfaces:
        pieces.setdefault(root(sid), []).append(sid)
    return list(pieces.values())


def panel_rigidity_plan(owner):
    """Return unique (first constraint ID, p1, p2) records in insertion order.

    Generate combinations within each panel only. Canonical endpoint pairs
    merge bars shared by different panels. Names and endpoint order retain
    the former first occurrence, preserving constraint/residual ordering.
    Coordinates and lengths are excluded so the plan survives folding;
    lengths are evaluated when the numerical constraints are instantiated.
    """
    topology = surface_topology(owner)
    cached = getattr(owner, "_panel_rigidity_cache", None)
    if cached is not None and cached[0] == topology:
        return cached[1]
    pairs = {}
    for sid, vertices in topology:
        for p1, p2 in combinations(vertices, 2):
            key = tuple(sorted((p1, p2)))
            pairs.setdefault(key, (f"panel_{sid}_{p1}_{p2}", p1, p2))
    plan = tuple(pairs.values())
    owner._panel_rigidity_cache = topology, plan
    return plan
