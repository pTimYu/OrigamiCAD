"""Circular holes punched through panels.

A hole belongs to its panel. It is stored in the panel's own frame, so it
moves with the panel through any translation, rotation, fold, or mirror
image, and it adds no points, lines, or folding degrees of freedom. Files,
exporters, and :meth:`holes` see it where it is now: a center and a diameter.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

# The previews and the STEP and SAT exporters, which need a polygon, place
# this many corners on the circle. DXF files get the circle itself.
HOLE_SEGMENTS = 32


@dataclass(frozen=True)
class PanelHole:
    """A circular hole through a panel, placed in the panel's own frame.

    ``position`` is the center in that frame: the origin is the panel's
    first corner, the first axis runs along its first edge, and the second
    axis lies in the panel at a right angle to the first, pointing into the
    panel. ``diameter`` uses the length unit of the pattern or model.
    """

    position: tuple[float, float]
    diameter: float


class Hole(NamedTuple):
    """A hole where it is now: its panel, its center, and its diameter."""

    surface: str
    center: tuple[float, ...]
    diameter: float


# --------------------------------------------------------------- frames

def _lifted(points) -> np.ndarray:
    """Rows of 2 or 3 coordinates as rows of 3."""
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim == 1:
        xyz = xyz[None, :]
    if xyz.shape[1] == 2:
        xyz = np.column_stack((xyz, np.zeros(len(xyz))))
    return xyz


def panel_frame(surface_id: str, corners) -> tuple[np.ndarray, ...]:
    """Origin, first axis, second axis, and normal of a panel's frame.

    ``corners`` are the panel's corners in order, as rows of 2 or 3
    coordinates. The normal is the Newell normal of all corners, so the
    frame does not depend on any one corner being a true corner. In a flat
    pattern the frame is the same in 2D and 3D. A panel without area, or
    with a first edge of zero length, raises ValueError.
    """
    xyz = _lifted(corners)
    origin = xyz[0]
    offsets = xyz - origin
    extent = float(np.max(np.linalg.norm(offsets, axis=1)))
    normal = np.cross(offsets, np.roll(offsets, -1, axis=0)).sum(axis=0)
    twice_area = float(np.linalg.norm(normal))
    if not (extent > 0.0 and twice_area > 1e-12 * extent * extent):
        raise ValueError(f"Panel '{surface_id}' has no area, so it cannot carry a hole.")
    normal = normal / twice_area
    edge = offsets[1] - (offsets[1] @ normal) * normal
    length = float(np.linalg.norm(edge))
    if not length > 1e-12 * extent:
        raise ValueError(f"Panel '{surface_id}' has a first edge of zero length.")
    first = edge / length
    return origin, first, np.cross(normal, first), normal


def position_in_frame(frame, center) -> tuple[float, float]:
    """The panel-frame position of a center given as 2 or 3 coordinates."""
    origin, first, second, _ = frame
    offset = _lifted(center)[0] - origin
    return float(offset @ first), float(offset @ second)


def center_from_frame(frame, position) -> np.ndarray:
    """The center, as 3 coordinates, of a panel-frame position."""
    origin, first, second, _ = frame
    return origin + position[0] * first + position[1] * second


def hole_outline(frame, hole: PanelHole, segments: int = HOLE_SEGMENTS) -> np.ndarray:
    """``segments`` corners on the hole's circle, as rows of 3 coordinates.

    They turn counterclockwise about the panel's normal, as its corners do.
    """
    _, first, second, _ = frame
    angles = 2.0 * np.pi * np.arange(segments) / segments
    radius = 0.5 * hole.diameter
    return center_from_frame(frame, hole.position) + radius * (
        np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second
    )


# --------------------------------------------------------- fitting holes

def _closest_on_segment(point, start, end):
    direction = end - start
    length2 = float(direction @ direction)
    t = 0.0 if length2 == 0.0 else min(1.0, max(0.0, float((point - start) @ direction) / length2))
    closest = start + t * direction
    return closest, float(np.linalg.norm(point - closest))


def inside_polygon(point, polygon) -> bool:
    """Whether a point lies inside a polygon (even-odd rule)."""
    x, y = point
    inside = False
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def hole_misfit(corners, circles) -> str | None:
    """Why the last of ``circles`` does not fit in a polygon, or None.

    ``corners`` is the polygon as rows of 2 coordinates and ``circles`` are
    (center, radius) pairs in the same plane; the earlier circles are the
    holes the polygon has already. A hole fits when it lies inside the
    polygon and apart from the other holes. It may touch the edge or another
    hole at a point, but not so that the panel falls apart: a hole touching
    the edge twice, or a chain of touching holes from the edge back to it,
    would cut the panel in two.
    """
    corners = np.asarray(corners, dtype=float)
    scale = max(1.0, float(np.max(np.abs(corners - corners[0]))))
    tolerance = 1e-9 * scale
    edges = list(zip(corners, np.roll(corners, -1, axis=0)))
    # A forest of contacts; node 0 is the panel's edge. A contact that joins
    # two nodes already joined closes a ring of material around a piece.
    parent = list(range(len(circles) + 1))

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def touch(first, second) -> bool:
        a, b = root(first), root(second)
        parent[a] = b
        return a != b

    # The earlier holes fit already; they only add their contacts.
    last = len(circles)
    for index, (center, radius) in enumerate(circles, start=1):
        center = np.asarray(center, dtype=float)
        mine = index == last
        if mine and not inside_polygon(center, corners):
            return "it lies outside the panel"
        contacts = []
        for start, end in edges:
            closest, distance = _closest_on_segment(center, start, end)
            if mine and distance < radius - tolerance:
                return "it crosses the panel's edge"
            if abs(distance - radius) <= tolerance and not any(
                np.linalg.norm(closest - other) <= 1e-7 * scale for other in contacts
            ):
                contacts.append(closest)
        for _ in contacts:
            if not touch(0, index) and mine:
                return "it touches the panel's edge so that a piece would fall out"
        for other_index, (other, other_radius) in enumerate(circles[: index - 1], start=1):
            distance = float(np.linalg.norm(center - np.asarray(other, dtype=float)))
            if mine and distance < radius + other_radius - tolerance:
                return "it overlaps another hole of the panel"
            if abs(distance - radius - other_radius) <= tolerance:
                if not touch(other_index, index) and mine:
                    return "it touches other holes so that a piece would fall out"
    return None


def frame_polygon(frame, corners) -> np.ndarray:
    """A panel's corners in its own frame, as rows of 2 coordinates."""
    origin, first, second, _ = frame
    offsets = _lifted(corners) - origin
    return np.column_stack((offsets @ first, offsets @ second))


def check_holes_fit(surface_id: str, frame, corners, holes) -> None:
    """Raise ValueError unless every hole fits in its panel, one after another."""
    polygon = frame_polygon(frame, corners)
    circles = []
    for index, hole in enumerate(holes):
        circles.append((hole.position, 0.5 * hole.diameter))
        reason = hole_misfit(polygon, circles)
        if reason is not None:
            raise ValueError(f"Hole {index} does not fit in panel '{surface_id}': {reason}.")


# ------------------------------------------------------------- reading

def read_holes(surface_id: str, record, corners, dimension: int) -> list[PanelHole]:
    """The holes of a panel's file record, placed in the panel's frame.

    ``record`` is the panel's entry of a 2D or 3D file: a hole has a
    ``center`` of ``dimension`` finite numbers, where it is now, and a
    positive finite ``diameter``. In 3D the center must lie in the panel's
    plane. Raise ValueError naming the panel otherwise, and when the holes
    do not fit in it.
    """
    entries = record.get("holes", []) if isinstance(record, Mapping) else []
    if not isinstance(entries, list):
        raise ValueError(f"The holes of panel '{surface_id}' must be a list.")
    if not entries:
        return []
    frame = panel_frame(surface_id, corners)
    holes = []
    for index, entry in enumerate(entries):
        center = entry.get("center") if isinstance(entry, Mapping) else None
        diameter = entry.get("diameter") if isinstance(entry, Mapping) else None
        if not (
            isinstance(center, (list, tuple)) and len(center) == dimension
            and all(_finite_number(value) for value in center)
            and _finite_number(diameter) and diameter > 0.0
        ):
            raise ValueError(
                f"Hole {index} of panel '{surface_id}' needs a center of {dimension} "
                "finite numbers and a positive diameter."
            )
        holes.append(_placed(surface_id, frame, corners, center, float(diameter)))
    check_holes_fit(surface_id, frame, corners, holes)
    return holes


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _placed(surface_id, frame, corners, center, diameter) -> PanelHole:
    """A hole at ``center`` in the panel's frame; 3D centers must lie in its plane."""
    origin, _, _, normal = frame
    lifted = _lifted(center)[0]
    extent = float(np.max(np.linalg.norm(_lifted(corners) - origin, axis=1)))
    if abs(float((lifted - origin) @ normal)) > 1e-6 * max(1.0, extent):
        raise ValueError(f"A hole of panel '{surface_id}' does not lie in the panel's plane.")
    return PanelHole(position_in_frame(frame, lifted), diameter)


def loaded_holes(metadata: Mapping, points: Mapping, lines: Mapping, surfaces: Mapping, dimension: int):
    """The holes of loaded data by panel, and what the reader leaves out.

    ``points`` maps point IDs to coordinates, ``lines`` line IDs to their
    (start, end) points, and ``surfaces`` panel IDs to corner lists, all
    already read. Each panel's ``holes`` entry is read with
    :func:`read_holes`; holes of older files are read with
    :func:`legacy_holes`. Return ``{panel ID: [PanelHole, ...]}`` and the
    point and line IDs of the older files' hole outlines.
    """
    table = metadata.get("surfaces", {})
    holes = {}
    for surface_id, corner_ids in surfaces.items():
        corners = [points[pid] for pid in corner_ids]
        found = read_holes(surface_id, table.get(surface_id), corners, dimension)
        if found:
            holes[surface_id] = found
    legacy, ring_points, ring_lines = legacy_holes(metadata, points, lines, surfaces)
    for surface_id, rings in legacy.items():
        corners = [points[pid] for pid in surfaces[surface_id]]
        frame = panel_frame(surface_id, corners)
        panel = holes.setdefault(surface_id, [])
        panel.extend(PanelHole(position_in_frame(frame, center), diameter) for center, diameter in rings)
        check_holes_fit(surface_id, frame, corners, panel)
    return holes, ring_points, ring_lines


def legacy_holes(metadata: Mapping, points: Mapping, lines: Mapping, surfaces: Mapping):
    """Read the holes of files written before holes belonged to panels.

    Those files keep each hole punch as a record in ``hole_punches`` and as
    a ring of points ``<id>_p0``, ``<id>_p1``, ... joined by side lines,
    listed per panel in ``surface_holes``. The arguments are as for
    :func:`loaded_holes`. Return ``{panel ID: [(center, diameter), ...]}``
    for the listed rings, with centers where the rings are now, and the IDs
    of the ring points and lines, which the readers leave out. A hole punch
    not listed for a panel stays as it is drawn: points joined by side
    lines. A ring that is not a hole punch raises ValueError, since holes
    are circles.
    """
    from .two_d_drawer import _loaded_hole_records, _loaded_surface_holes

    records = {record["id"]: record for record in _loaded_hole_records(metadata.get("hole_punches", []))}
    rings = _loaded_surface_holes(metadata.get("surface_holes", {}), surfaces, points)
    holes, ring_points, ring_lines = {}, set(), set()
    for surface_id, loops in rings.items():
        for loop in loops:
            hole_id = loop[0].rsplit("_p", 1)[0]
            record = records.get(hole_id)
            size = record.get("segments", len(loop)) if record is not None else 0
            if record is None or loop != [f"{hole_id}_p{k}" for k in range(size)]:
                raise ValueError(
                    f"Panel '{surface_id}' has a hole outline that is not a hole punch. "
                    "Holes are circles kept with their panel; draw other cuts with side lines."
                )
            ring = np.array([points[pid] for pid in loop], dtype=float)
            holes.setdefault(surface_id, []).append((ring.mean(axis=0), float(record["diameter"])))
            ring_points.update(loop)
    for line_id, (start, end) in lines.items():
        if start in ring_points and end in ring_points:
            ring_lines.add(line_id)
    return holes, ring_points, ring_lines
