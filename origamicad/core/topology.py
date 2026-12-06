"""Coordinate-independent connectivity of panels and lines in 2D and 3D.

The functions take a pattern or a model: their panels and lines may be
records (2D) or dictionaries (3D).
"""

from itertools import combinations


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


def hinge_lines(owner, kinds) -> dict:
    """Lines of ``kinds`` shared by exactly two panels.

    Return {line ID: (start, end, kind, [its two panels])}, in line order.
    """
    panels_of_edge: dict[frozenset, list] = {}
    for sid, surface in owner.surfaces.items():
        corners = _corners(surface)
        for index, pid in enumerate(corners):
            edge = frozenset((pid, corners[(index + 1) % len(corners)]))
            panels_of_edge.setdefault(edge, []).append(sid)
    hinges = {}
    for lid, line in owner.lines.items():
        start, end, kind = _line(line)
        panels = panels_of_edge.get(frozenset((start, end)), [])
        if kind in kinds and len(panels) == 2:
            hinges[lid] = start, end, kind, panels
    return hinges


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
