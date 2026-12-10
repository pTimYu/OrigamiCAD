from __future__ import annotations

import copy
from collections.abc import Mapping
from contextlib import contextmanager
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from .._json import read_json
from .._units import length_unit
from .._validation import finite, integer
from ._direct import checked_x_scale, solve_direct, solve_holding_rigid
from ._evaluation import AXIS_INDEX, RIGID_WEIGHT, CompiledConstraints, reference_length
from .holes import (
    HOLE_SEGMENTS,
    Hole,
    PanelHole,
    center_from_frame,
    hole_outline,
    loaded_holes,
    panel_frame,
    polygon_normal,
    position_in_frame,
)
from .jacobian import JacobianBuilder
from .topology import hinge_lines, panel_rigidity_plan, panels_by_edge, t_junctions
from .two_d_drawer import (
    PATTERN_FORMAT,
    Line2D,
    Point2D,
    Surface2D,
    TwoDDrawer,
    _check_entries,
    _check_outline,
    _loaded_attrs,
    _loaded_coordinates,
    _loaded_flat_points,
    _loaded_layers,
    _loaded_info,
    _loaded_line,
    _loaded_table,
    _loaded_vertices,
)
from .visualization import CadVisualizationMixin

ConstraintKind = Literal[
    "bar_length",
    "fixed_coordinate",
    "horizontal_surface",
    "surface_z_value",
    "dihedral_signed_increment",
]

class Point3D:
    """One point of a :class:`Cadder` model.

    A point is a view of its row in the model's coordinate array: reading or
    assigning ``x``, ``y``, or ``z`` reads or writes that array. Add points
    with :meth:`Cadder.add_point` and read them through ``model.points``.
    """

    __slots__ = ("_model", "id")

    def __init__(self, model: Cadder, point_id: str):
        self._model = model
        self.id = point_id

    def _offset(self) -> int:
        try:
            return 3 * self._model._point_index[self.id]
        except KeyError:
            raise KeyError(f"Point '{self.id}' is no longer in the model.") from None

    def _set(self, axis: int, value) -> None:
        """Write one coordinate; it must be a finite number."""
        number = finite(f"Point '{self.id}' {'xyz'[axis]}", value)
        self._model._buffer[self._offset() + axis] = number

    @property
    def x(self) -> float:
        return float(self._model._buffer[self._offset()])

    @x.setter
    def x(self, value: float) -> None:
        self._set(0, value)

    @property
    def y(self) -> float:
        return float(self._model._buffer[self._offset() + 1])

    @y.setter
    def y(self, value: float) -> None:
        self._set(1, value)

    @property
    def z(self) -> float:
        return float(self._model._buffer[self._offset() + 2])

    @z.setter
    def z(self, value: float) -> None:
        self._set(2, value)

    def __repr__(self) -> str:
        return f"Point3D(id={self.id!r}, x={self.x!r}, y={self.y!r}, z={self.z!r})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Point3D):
            return NotImplemented
        return (self.id, self.x, self.y, self.z) == (other.id, other.x, other.y, other.z)

    __hash__ = None


class _PointMapping(Mapping):
    """Read-only view of a model's points by ID; add points with ``add_point``."""

    __slots__ = ("_model",)

    def __init__(self, model: Cadder):
        self._model = model

    def __getitem__(self, point_id: str) -> Point3D:
        if point_id not in self._model._point_index:
            raise KeyError(point_id)
        return Point3D(self._model, point_id)

    def __iter__(self):
        return iter(self._model._point_ids)

    def __len__(self) -> int:
        return len(self._model._point_ids)

    def __contains__(self, point_id) -> bool:
        return point_id in self._model._point_index

    def __repr__(self) -> str:
        return f"<points of a model: {len(self)}>"


@dataclass
class Constraint:
    id: str
    kind: ConstraintKind
    data: dict

@dataclass
class SolveReport:
    """Solver outcome; rank and mobility are -1 when not computed.

    ``success`` says that the optimizer stopped normally, ``feasible`` that
    every constraint holds: the largest dimensionless residual is within the
    solve's ``feasibility_tol``. Panels stay rigid in any case. Targets that
    cannot all hold with rigid panels, such as crease angles of no rigid
    fold, end in a least-squares compromise of the other constraints that
    succeeds but is not feasible.
    """

    success: bool
    message: str
    nfev: int
    cost: float
    residual_norm: float
    max_abs_residual: float
    rank: int
    mobility: int
    x: np.ndarray
    feasible: bool = False

# Top-level entries of the 3D JSON format; the reader refuses any other.
MODEL_JSON_KEYS = frozenset({
    "metadata", "points", "lines", "surfaces", "flat_points", "layers", "attrs",
})


class Cadder(CadVisualizationMixin):
    """
    Constraint-based kinematic model for origami/cellular structures.

    This class is responsible for:
        1. storing 3D point coordinates
        2. storing constraints
        3. evaluating constraint residuals
        4. estimating local mobility by Jacobian rank
    """

    def __init__(self, unit: str = "mm"):
        self.unit = unit
        # Coordinates of all points in one array [x0, y0, z0, x1, ...]. The
        # array may be longer than needed so that add_point() grows it rarely.
        self._point_ids: list[str] = []
        self._point_index: dict[str, int] = {}
        self._buffer = np.zeros(0)
        self.lines: dict = {}
        # Panels by ID: {"vertices": [...]} and, for a punched panel,
        # "holes": [PanelHole, ...] in the panel's own frame.
        self.surfaces: dict = {}
        # Where the points lie in the flat pattern, (x, y) by point ID: the
        # state crease angles are measured from. Folding never changes them.
        self.flat_points: dict[str, tuple[float, float]] = {}
        # The panel IDs of each layer of a stacked model, bottom to top.
        self.layers: list[list[str]] = []
        self.constraints: Dict[str, Constraint] = {}
        # Data of the pattern family that made this model, such as the
        # parameters it was drawn with. It travels with the model through
        # conversions, copies, and JSON files; the core does not interpret it.
        self.attrs: dict = {}

        self._constraint_count = 0
        self._bar_constraint_index = None

    @property
    def unit(self) -> str:
        """The length unit, as its abbreviation ("mm", "in", ...)."""
        return self._unit

    @unit.setter
    def unit(self, value) -> None:
        self._unit = length_unit(value)

    # ------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------

    @classmethod
    def from_drawer(cls, drawer) -> "Cadder":
        """
        Build a Cadder model from a TwoDDrawer object.

        2D points are lifted into 3D by setting z = 0, and their 2D
        coordinates are kept as :attr:`flat_points`. The model owns copies of
        the pattern's lines, surfaces, and ``attrs``; holes stay with their
        panels.
        """
        model = cls(unit=getattr(drawer, "unit", "mm"))
        model._set_points(
            drawer.points,
            [(point.x, point.y, 0.0) for point in drawer.points.values()],
        )
        model.lines = {
            lid: {"start": line.start, "end": line.end, "kind": line.kind}
            for lid, line in drawer.lines.items()
        }
        model.surfaces = {}
        for sid, surface in drawer.surfaces.items():
            model.surfaces[sid] = {"vertices": list(surface.vertices)}
            if getattr(surface, "holes", None):
                model.surfaces[sid]["holes"] = list(surface.holes)
        model.flat_points = {
            pid: (float(point.x), float(point.y)) for pid, point in drawer.points.items()
        }
        model.attrs = copy.deepcopy(getattr(drawer, "attrs", {}))

        return model

    @classmethod
    def from_3d_metadata(cls, metadata: dict) -> "Cadder":
        """
        Build a Cadder model from direct 3D metadata.

        The data is checked as it is read: a 2D pattern, entries the format
        does not have, coordinates that are not three finite numbers,
        unknown line kinds (a line without a kind is a side line, as in 2D),
        references to missing points or surfaces, panels that are not simple
        polygons in their planes (see :meth:`TwoDDrawer.add_surface`), and
        holes that do not fit in their panels raise ValueError. The model
        owns copies of everything it reads.
        """
        info = _loaded_info(metadata)
        if info.get("dimension") == 2 or info.get("format") == PATTERN_FORMAT:
            raise ValueError(
                "This is a 2D pattern, not a 3D model. Load it with "
                "TwoDDrawer.from_json() and convert it with Cadder.from_drawer()."
            )
        _check_entries(metadata, MODEL_JSON_KEYS)
        model = cls(unit=info.get("unit", "mm"))

        points = _loaded_table(metadata, "points")
        model._set_points(
            points,
            [_loaded_coordinates(pid, coords, 3) for pid, coords in points.items()],
        )
        model.flat_points = _loaded_flat_points(metadata, model._point_index)
        model.lines = {}
        for line_id, line in _loaded_table(metadata, "lines").items():
            start, end, kind = _loaded_line(line_id, line, model._point_index)
            model.lines[line_id] = {"start": start, "end": end, "kind": kind}
        model.surfaces = {}
        for surface_id, surface in _loaded_table(metadata, "surfaces").items():
            vertices = _loaded_vertices(surface_id, surface, model._point_index)
            _check_outline(surface_id, vertices, [model.point_array(pid) for pid in vertices])
            model.surfaces[surface_id] = {"vertices": vertices}
        holes = loaded_holes(
            metadata,
            {pid: model.point_array(pid) for pid in model.point_ids},
            {sid: surface["vertices"] for sid, surface in model.surfaces.items()},
            3,
        )
        for surface_id, panel_holes in holes.items():
            model.surfaces[surface_id]["holes"] = panel_holes
        model.layers = _loaded_layers(metadata, model.surfaces)
        model.attrs = _loaded_attrs(metadata)

        return model

    @classmethod
    def from_json(cls, filename) -> "Cadder":
        """Load a model saved with :meth:`save_json`.

        The file has no constraints; :func:`fold_creases`, or the fold of a
        pattern family built on it, adds the ones it needs. A 2D pattern
        file raises ValueError; load it with ``TwoDDrawer.from_json`` and
        convert it with :meth:`from_drawer`.
        """
        return cls.from_3d_metadata(read_json(filename))

    def to_2d_drawer(self, point_tol: float = 1e-9):
        """
        Project the current 3D structure to the x-y plane as a TwoDDrawer.

        The projection keeps the same point, line, and surface IDs. Points are
        copied directly instead of merged, so overlapping projected points from
        different heights remain distinct. A hole of a level panel stays a
        hole of the projected panel. A hole of a tilted panel projects to an
        ellipse, which the pattern draws with side lines through
        ``<panel ID>_hole<k>_p<i>`` points instead.
        """
        drawer = TwoDDrawer(unit=self.unit, point_tol=point_tol)

        for point_id, point in self.points.items():
            drawer.points[point_id] = Point2D(
                id=point_id,
                x=float(point.x),
                y=float(point.y),
            )

        for line_id in self.lines:
            start, end, kind = self._line_info(line_id)
            drawer._check_line_kind(kind)
            drawer.lines[line_id] = Line2D(
                id=line_id,
                start=start,
                end=end,
                kind=kind,
            )

        for surface_id in self.surfaces:
            drawer.surfaces[surface_id] = Surface2D(
                id=surface_id,
                vertices=self._surface_vertices(surface_id),
            )

        drawer.attrs = copy.deepcopy(self.attrs)
        drawer._sync_id_counters()
        for surface_id in self.surfaces:
            self._project_holes(drawer, surface_id)

        return drawer

    def _project_holes(self, drawer, surface_id: str) -> None:
        """Give the projection of a panel the projection of its holes."""
        holes = self._surface_holes(surface_id)
        if not holes:
            return
        frame = panel_frame(surface_id, self._corners(surface_id))
        if abs(frame[3][2]) >= 1.0 - 1e-9:
            # A level panel projects without distortion; only its frame
            # may turn over, which the projected frame follows.
            projected = panel_frame(surface_id, drawer._corners(surface_id))
            drawer.surfaces[surface_id].holes = [
                PanelHole(
                    position_in_frame(projected, center_from_frame(frame, hole.position)[:2]),
                    hole.diameter,
                )
                for hole in holes
            ]
            return
        for index, hole in enumerate(holes):
            point_ids = []
            for corner, (x, y, _) in enumerate(hole_outline(frame, hole)):
                point_id = f"{surface_id}_hole{index}_p{corner}"
                while point_id in drawer.points:
                    point_id += "_"
                drawer.points[point_id] = Point2D(point_id, float(x), float(y))
                point_ids.append(point_id)
            for start, end in zip(point_ids, point_ids[1:] + point_ids[:1]):
                line_id = drawer._new_line_id()
                drawer.lines[line_id] = Line2D(line_id, start, end, "side")

    # ------------------------------------------------------------
    # Basic data handling
    # ------------------------------------------------------------

    @property
    def points(self) -> Mapping[str, Point3D]:
        """Points by ID; each point reads and writes the coordinate array.

        The mapping itself is read-only: add points with :meth:`add_point`.
        """
        return _PointMapping(self)

    def add_point(self, point_id: str, x: float, y: float, z: float) -> None:
        if point_id in self._point_index:
            raise ValueError(f"Point '{point_id}' already exists.")
        x, y, z = (
            finite(f"Point '{point_id}' {axis}", value) for axis, value in zip("xyz", (x, y, z))
        )

        count = len(self._point_ids)
        if 3 * (count + 1) > self._buffer.size:
            # Grow geometrically so that adding points one by one stays linear.
            grown = np.zeros(max(3 * (count + 1), 2 * self._buffer.size, 24))
            grown[: 3 * count] = self._buffer[: 3 * count]
            self._buffer = grown
        self._buffer[3 * count: 3 * count + 3] = (x, y, z)
        self._point_index[point_id] = count
        self._point_ids.append(point_id)

    @property
    def point_ids(self) -> tuple[str, ...]:
        """Point IDs in coordinate order."""
        return tuple(self._point_ids)

    @property
    def num_points(self) -> int:
        return len(self._point_ids)

    @property
    def num_variables(self) -> int:
        """Length of the coordinate vector: three per point."""
        return 3 * self.num_points

    @property
    def coordinate_vector(self) -> np.ndarray:
        """All coordinates as one vector ``[x0, y0, z0, x1, y1, z1, ...]``.

        This is the model's storage, not a copy: writing into it moves the
        points, and :attr:`coordinates` shows the same memory as an (N, 3)
        array. It is the vector the solvers, ``residual_vector(X)``, and the
        Jacobian columns use. Assigning a vector or an (N, 3) array with the
        same number of values replaces every coordinate. Adding a point
        reallocates the storage, so arrays taken earlier no longer follow the
        model, as with ``np.append``. Use ``.copy()`` to keep a snapshot.
        """
        return self._buffer[: 3 * len(self._point_ids)]

    @coordinate_vector.setter
    def coordinate_vector(self, values) -> None:
        self._assign_coordinates(values)

    @property
    def coordinates(self) -> np.ndarray:
        """All coordinates as an (N, 3) array; row ``i`` is ``point_ids[i]``.

        A view of the same storage as :attr:`coordinate_vector`, so
        ``model.coordinates[:, 2] += 1.0`` raises the whole model.
        """
        return self.coordinate_vector.reshape(-1, 3)

    @coordinates.setter
    def coordinates(self, values) -> None:
        self._assign_coordinates(values)

    def _assign_coordinates(self, values) -> None:
        values = np.asarray(values, dtype=float)
        expected = 3 * len(self._point_ids)
        if values.size != expected:
            raise ValueError(
                f"Expected {expected} coordinate values, but got {values.size}."
            )
        values = values.reshape(-1)
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise ValueError(
                f"Coordinates must be finite numbers; point "
                f"'{self._point_ids[int(bad[0]) // 3]}' has {values[bad[0]]}."
            )
        self._buffer[:expected] = values

    def _set_points(self, point_ids, coordinates) -> None:
        """Replace all points with ``point_ids`` at ``coordinates``, (N, 3)."""
        point_ids = list(point_ids)
        index = {pid: i for i, pid in enumerate(point_ids)}
        if len(index) != len(point_ids):
            raise ValueError("Point IDs must be unique.")
        xyz = np.array(coordinates, dtype=float).reshape(len(point_ids), 3)
        finite_rows = np.isfinite(xyz).all(axis=1)
        if not finite_rows.all():
            bad = point_ids[int(np.argmin(finite_rows))]
            raise ValueError(f"Point '{bad}' must have finite coordinates.")
        self._point_ids, self._point_index, self._buffer = point_ids, index, xyz.ravel()

    def _select_points(self, point_ids) -> None:
        """Keep only ``point_ids``, in that order, with their coordinates."""
        point_ids = list(point_ids)
        rows = [self._point_index[pid] for pid in point_ids]
        self._set_points(point_ids, self.coordinates[rows])
        self.flat_points = {
            pid: self.flat_points[pid] for pid in point_ids if pid in self.flat_points
        }

    def copy(self) -> "Cadder":
        """Return an independent copy, like ``ndarray.copy()``."""
        return copy.deepcopy(self)

    def _copy_with_own_points(self) -> "Cadder":
        """A shallow copy that shares topology but owns its point storage."""
        work = copy.copy(self)
        work._point_ids = list(self._point_ids)
        work._point_index = dict(self._point_index)
        work._buffer = self._buffer.copy()
        # Entries may be rebound on the copy (for example when metadata is
        # normalized); the caller's dictionary must not see that.
        work.attrs = dict(self.attrs)
        return work

    def holes(self) -> List[Hole]:
        """Every hole punch where it is now: its panel, center, and diameter."""
        return [
            Hole(surface_id, tuple(record["center"]), record["diameter"])
            for surface_id in self.surfaces
            for record in self._hole_records(surface_id)
        ]

    def _surface_holes(self, surface_id: str) -> List[PanelHole]:
        """A panel's holes, in the panel's own frame."""
        surface = self.surfaces[surface_id]
        holes = surface.get("holes") if isinstance(surface, dict) else getattr(surface, "holes", None)
        return list(holes or [])

    def _corners(self, surface_id: str) -> np.ndarray:
        """A panel's corner coordinates in order, as an (N, 3) array."""
        corners = []
        for point_id in self._surface_vertices(surface_id):
            index = self._point_index.get(point_id)
            if index is None:
                raise ValueError(f"Surface '{surface_id}' uses the missing point '{point_id}'.")
            corners.append(self._buffer[3 * index: 3 * index + 3])
        return np.array(corners)

    def _hole_records(self, surface_id: str) -> List[dict]:
        """A panel's holes as file data: center where it is now, and diameter."""
        holes = self._surface_holes(surface_id)
        if not holes:
            return []
        frame = panel_frame(surface_id, self._corners(surface_id))
        return [
            {
                "center": [float(value) for value in center_from_frame(frame, hole.position)],
                "diameter": float(hole.diameter),
            }
            for hole in holes
        ]

    def _hole_outlines(self, surface_id: str, segments: int = HOLE_SEGMENTS) -> List[np.ndarray]:
        """Each hole of a panel as ``segments`` corners on its circle, (segments, 3)."""
        holes = self._surface_holes(surface_id)
        if not holes:
            return []
        frame = panel_frame(surface_id, self._corners(surface_id))
        return [hole_outline(frame, hole, segments) for hole in holes]

    def point_array(self, point_id: str) -> np.ndarray:
        """
        Return one point coordinate as numpy array [x, y, z].
        """
        index = self._point_index.get(point_id)
        if index is None:
            raise ValueError(f"Point '{point_id}' does not exist.")
        return self._buffer[3 * index: 3 * index + 3].copy()

    # ------------------------------------------------------------
    # Dihedral Angle Calculation
    # ------------------------------------------------------------

    def signed_dihedral_angle(
        self,
        edge_start: str,
        edge_end: str,
        point_left: str,
        point_right: str,
        unit: Literal["rad", "deg"] = "rad",
    ) -> float:
        """
        Compute signed angle between two panel-side vectors around a crease axis.

        The crease axis is:
            edge_start -> edge_end

        point_left:
            A point on the first panel, not on the crease.

        point_right:
            A point on the second panel, not on the crease.

        Convention:
            The returned angle is the signed rotation from the projected
            left-panel vector to the projected right-panel vector around
            the crease axis.

        Important:
            For a flat 2D crease pattern, this value may be close to +180 deg
            or -180 deg depending on vertex ordering and which side the two
            panels lie on.
        """
        a = self.point_array(edge_start)
        b = self.point_array(edge_end)
        c = self.point_array(point_left)
        d = self.point_array(point_right)

        edge = b - a
        u = c - a
        v = d - a
        # Squared lengths the tests below compare with, so they do not
        # depend on the unit.
        u2, v2 = float(u @ u), float(v @ v)
        axis = self._unit_vector(edge, "dihedral axis", max(float(edge @ edge), u2, v2))

        # Project both vectors onto the plane perpendicular to the crease axis.
        u_perp = u - np.dot(u, axis) * axis
        v_perp = v - np.dot(v, axis) * axis

        u_hat = self._unit_vector(u_perp, "projected left vector", u2)
        v_hat = self._unit_vector(v_perp, "projected right vector", v2)

        sin_angle = np.dot(axis, np.cross(u_hat, v_hat))
        cos_angle = np.dot(u_hat, v_hat)

        angle_rad = float(np.arctan2(sin_angle, cos_angle))
        if unit == "deg":
            return float(np.rad2deg(angle_rad))
        if unit == "rad":
            return angle_rad
        raise ValueError("unit must be 'rad' or 'deg'.")

    # ------------------------------------------------------------
    # Constraint creation
    # ------------------------------------------------------------

    def _add_constraint(
        self,
        kind: ConstraintKind,
        data: dict,
        constraint_id: Optional[str],
        points: Iterable[str] = (),
    ) -> str:
        """Check the points and the ID, then store one constraint."""
        for pid in points:
            if pid not in self.points:
                raise ValueError(f"Point '{pid}' does not exist.")
        while constraint_id is None:
            # Automatic IDs skip IDs that are already taken, such as custom ones.
            constraint_id = f"c{self._constraint_count}"
            self._constraint_count += 1
            if constraint_id in self.constraints:
                constraint_id = None
        if constraint_id in self.constraints:
            raise ValueError(f"Constraint '{constraint_id}' already exists.")
        self.constraints[constraint_id] = Constraint(constraint_id, kind, data)
        return constraint_id

    @staticmethod
    def _canonical_point_pair(p1: str, p2: str) -> Tuple[str, str]:
        """Direction-independent key for a point pair."""
        return tuple(sorted((p1, p2)))

    def find_bar_length_constraint(self, p1: str, p2: str) -> Optional[str]:
        """Find an existing bar-length constraint between two points, in either direction."""
        target_pair = self._canonical_point_pair(p1, p2)
        if self._bar_constraint_index is not None:
            return self._bar_constraint_index.get(target_pair)
        for cid, constraint in self.constraints.items():
            if constraint.kind == "bar_length":
                data = constraint.data
                if self._canonical_point_pair(data["p1"], data["p2"]) == target_pair:
                    return cid
        return None

    @contextmanager
    def _index_bar_constraints(self):
        """Index one append-only batch; later public edits cannot stale it."""
        if self._bar_constraint_index is not None:
            yield
            return
        index = {}
        for cid, constraint in self.constraints.items():
            if constraint.kind == "bar_length":
                data = constraint.data
                index.setdefault(self._canonical_point_pair(data["p1"], data["p2"]), cid)
        self._bar_constraint_index = index
        try:
            yield
        finally:
            self._bar_constraint_index = None

    def add_bar_length_constraint(
        self,
        p1: str,
        p2: str,
        length: Optional[float] = None,
        constraint_id: Optional[str] = None,
        merge_if_duplicate: bool = True,
        length_tol: float = 1e-9,
    ) -> str:
        """Keep the distance between two points: ``||x2 - x1|| - L = 0``.

        ``length`` defaults to the current distance; a given one must be a
        finite positive number. A bar that already links the same two points
        is reused when ``merge_if_duplicate`` is true; a different length for
        that pair is an error either way.
        """
        if p1 == p2:
            raise ValueError("A bar-length constraint cannot use the same point twice.")
        length_tol = finite("length_tol", length_tol, nonnegative=True)
        if length is None:
            length = float(np.linalg.norm(self.point_array(p2) - self.point_array(p1)))
            if length <= 0:
                raise ValueError(f"Bar length between '{p1}' and '{p2}' must be positive.")
        else:
            length = finite(
                f"The length of the bar between '{p1}' and '{p2}'", length, positive=True,
            )

        existing_cid = self.find_bar_length_constraint(p1, p2)
        if existing_cid is not None:
            existing_length = self.constraints[existing_cid].data["length"]
            if abs(existing_length - length) > length_tol:
                raise ValueError(
                    f"Conflicting bar length for points '{p1}' and '{p2}'. "
                    f"Existing length = {existing_length}, new length = {length}."
                )
            if merge_if_duplicate:
                return existing_cid

        constraint_id = self._add_constraint(
            "bar_length", {"p1": p1, "p2": p2, "length": float(length)},
            constraint_id, (p1, p2),
        )
        if self._bar_constraint_index is not None:
            self._bar_constraint_index.setdefault(
                self._canonical_point_pair(p1, p2), constraint_id
            )
        return constraint_id

    def add_fixed_coordinate_constraint(
        self,
        point_id: str,
        axis: Literal["x", "y", "z"],
        value: Optional[float] = None,
        constraint_id: Optional[str] = None,
    ) -> str:
        """Fix one coordinate of one point, at its current value by default.

        A given ``value`` must be a finite number.
        """
        if axis not in AXIS_INDEX:
            raise ValueError("axis must be 'x', 'y', or 'z'.")
        if value is None:
            value = self.point_array(point_id)[AXIS_INDEX[axis]]
        value = finite(f"The fixed {axis} of point '{point_id}'", value)
        return self._add_constraint(
            "fixed_coordinate",
            {"point": point_id, "axis": axis, "value": value},
            constraint_id, (point_id,),
        )

    def add_fixed_point_constraint(
        self,
        point_id: str,
        value: Optional[Tuple[float, float, float]] = None,
    ) -> List[str]:
        """Fix x, y, and z of one point; this creates three scalar constraints.

        A given ``value`` must be three finite numbers; otherwise ValueError
        is raised and no constraint is added.
        """
        if value is None:
            value = self.point_array(point_id)
        try:
            x, y, z = value
        except (TypeError, ValueError):
            raise ValueError(f"value must be three coordinates (x, y, z); got {value!r}.") from None
        coordinates = [
            finite(f"The fixed {axis} of point '{point_id}'", number)
            for axis, number in zip("xyz", (x, y, z))
        ]
        return [
            self.add_fixed_coordinate_constraint(point_id, axis, number)
            for axis, number in zip("xyz", coordinates)
        ]

    def add_horizontal_surface_constraint(
        self,
        surface_id: str,
        constraint_id: Optional[str] = None,
    ) -> str:
        """Keep a surface parallel to the xy-plane without fixing its height.

        For vertices v0, v1, v2, ... the residuals are ``z1 - z0``, ``z2 - z0``, ...
        """
        if len(self._surface_vertices(surface_id)) < 3:
            raise ValueError(f"Surface '{surface_id}' has fewer than 3 vertices.")
        return self._add_constraint(
            "horizontal_surface", {"surface": surface_id},
            constraint_id or f"horizontal_{surface_id}",
        )

    def add_surface_z_value_constraint(
        self,
        surface_id: str,
        z_value: float = 0.0,
        constraint_id: Optional[str] = None,
    ) -> str:
        """Fix every vertex of a surface at one z value, a finite number."""
        if len(self._surface_vertices(surface_id)) < 3:
            raise ValueError(f"Surface '{surface_id}' has fewer than 3 vertices.")
        z_value = finite("z_value", z_value)
        return self._add_constraint(
            "surface_z_value", {"surface": surface_id, "z_value": z_value},
            constraint_id or f"z_value_{surface_id}",
        )

    def add_dihedral_signed_increment_constraint(
        self,
        edge_start: str,
        edge_end: str,
        point_left: str,
        point_right: str,
        target_increment: float,
        unit: Literal["rad", "deg"] = "rad",
        constraint_id: Optional[str] = None,
        sign: int = +1,
        crease_kind: Optional[str] = None,
        initial_angle: Optional[float] = None,
    ) -> str:
        """Drive a crease by a signed change of its dihedral angle.

        The residual is
        ``wrap_to_pi((current_angle - initial_angle) - target_increment)``.
        ``initial_angle`` is the signed angle the change is measured from,
        in ``unit``; by default it is the angle the crease has now. On a model
        that is already folded, pass the flat angle, pi, to measure from the
        flat state. Unlike a cosine target, this distinguishes mountain from
        valley folds. The angles must be finite numbers, and ``sign``, the
        side a valley (+1) or mountain (-1) crease folds to, +1 or -1.
        """
        points = (edge_start, edge_end, point_left, point_right)
        for pid in points:
            if pid not in self.points:
                raise ValueError(f"Point '{pid}' does not exist.")
        if edge_start == edge_end:
            raise ValueError("Dihedral edge cannot have zero length.")
        target_increment = self._angle_to_rad(finite("target_increment", target_increment), unit=unit)
        if initial_angle is not None:
            initial_angle = self._angle_to_rad(finite("initial_angle", initial_angle), unit=unit)
        if isinstance(sign, bool) or sign not in (1, -1):
            raise ValueError(f"sign must be +1 or -1; got {sign!r}.")
        current_angle = self.signed_dihedral_angle(*points)  # checks the geometry
        if initial_angle is None:
            initial_angle = current_angle
        return self._add_constraint(
            "dihedral_signed_increment",
            {
                "edge_start": edge_start,
                "edge_end": edge_end,
                "point_left": point_left,
                "point_right": point_right,
                "initial_angle": initial_angle,
                "target_increment": target_increment,
                "sign": int(sign),
                "crease_kind": crease_kind,
            },
            constraint_id,
        )

    # ------------------------------------------------------------
    # Automatic constraints from geometry
    # ------------------------------------------------------------

    def add_panel_rigidity_constraints_from_surfaces(self) -> None:
        """
        Add bar-length constraints inside each surface to make every panel rigid.

        For a triangle:
            all 3 pairwise distances are fixed.

        For a quadrilateral:
            all 6 pairwise distances are fixed.

        This is simple and robust for the first version.
        A reusable topology plan contains each endpoint pair once. An index
        of existing constraints preserves duplicate/length validation without
        scanning all previous bars for every new pair.
        """
        with self._index_bar_constraints():
            for constraint_id, p1, p2 in panel_rigidity_plan(self):
                existing = self.constraints.get(constraint_id)
                if (
                    existing is not None
                    and existing.kind == "bar_length"
                    and {existing.data["p1"], existing.data["p2"]} == {p1, p2}
                ):
                    # Repeated setup: this panel bar already holds its
                    # reference length. Re-measuring it from coordinates that
                    # an earlier solve moved would report solver error as a
                    # length conflict.
                    continue
                self.add_bar_length_constraint(
                    p1, p2, constraint_id=constraint_id, merge_if_duplicate=True
                )

    def add_crease_constraints(
        self,
        line_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, str]:
        """Add one dihedral constraint per crease; return {line ID: constraint ID}.

        A crease is a valley or mountain line shared by exactly two panels. Its
        constraint, ``crease_<line ID>``, holds the angle between those two
        panels, measured from the flat state: the target increment is
        ``sign * (pi - dihedral)``, with ``sign`` +1 for a valley and -1 for a
        mountain line. A new constraint holds the angle the crease has now,
        0 (flat) in a flat model. The fold direction is read from the flat
        x-y layout: the model's own when it lies flat, otherwise its
        :attr:`flat_points`, which a model made from a pattern keeps. A
        folded model without them raises ValueError. Existing constraints
        keep their target dihedral; changing a valley line to a mountain
        (or vice versa) reverses its target increment. ``line_ids`` limits the
        creases; naming a line that is not such a crease raises ValueError,
        which says why: it is a side or rigid line, or an edge of one panel,
        of none, or of three or more.

        Panels are joined only at the corners they share. Before it adds a
        constraint, a corner of one panel that lies inside an edge of
        another that does not have it as a corner (a T-junction), and two
        lines along one edge between two panels, raise ValueError: either
        would leave panels apart that look joined, or a hinge with two
        kinds. T-junctions are looked for in the flat layout, so a folded
        model without :attr:`flat_points` is not checked for them.
        """
        hinges = self._hinge_lines(("valley", "mountain", "rigid"))
        creases = {lid: hinge for lid, hinge in hinges.items() if hinge[2] != "rigid"}
        selected = list(creases) if line_ids is None else list(dict.fromkeys(line_ids))
        unknown = [lid for lid in selected if lid not in creases]
        missing = [
            lid for lid in selected
            if lid in creases and f"crease_{lid}" not in self.constraints
        ]
        if unknown or missing:
            # New constraints read the creases from the panels, so check first
            # that the panels are joined where they look joined.
            self._check_joints(hinges)
        if unknown:
            raise ValueError(self._not_hinges(unknown, ("valley", "mountain"), "creases"))
        flat_now = not missing or self._is_flat()
        if not flat_now:
            unplaced = [
                pid for lid in missing for pid in creases[lid][:2] + tuple(
                    pid for sid in creases[lid][3] for pid in self._surface_vertices(sid)
                )
                if pid not in self.flat_points
            ]
            if unplaced:
                raise ValueError(
                    "Crease angles are measured from the flat state, so new crease "
                    "constraints on a folded model need its flat coordinates "
                    "(flat_points), which a model made from a pattern keeps. Fold "
                    f"the flat model instead. Points without them: {unplaced[:5]}."
                )
        result = {}
        for lid in selected:
            cid = f"crease_{lid}"
            start, end, kind, (first, second) = creases[lid]
            if cid not in self.constraints:
                left = self._far_vertex(first, start, end)
                right = self._far_vertex(second, start, end)
                start, end = self._orient_flat_crease(start, end, left, flat_now)
                self.add_dihedral_signed_increment_constraint(
                    start, end, left, right, target_increment=0.0, unit="rad",
                    constraint_id=cid, sign=+1 if kind == "valley" else -1,
                    crease_kind=kind, initial_angle=np.pi,
                )
                if not flat_now:
                    self.constraints[cid].data["target_increment"] = self._wrap_to_pi(
                        self.signed_dihedral_angle(start, end, left, right) - np.pi
                    )
            else:
                data = self.constraints[cid].data
                old_kind = data.get("crease_kind")
                if old_kind in ("valley", "mountain") and old_kind != kind:
                    data["crease_kind"] = kind
                    data["sign"] = 1 if kind == "valley" else -1
                    data["target_increment"] = -data["target_increment"]
            result[lid] = cid
        return result

    def add_rigid_line_constraints(
        self,
        line_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, str]:
        """Keep each rigid line between two panels from folding.

        Return {line ID: constraint ID}. A rigid line shared by exactly two
        panels gets the constraint ``rigid_<line ID>``, which holds the angle
        between those panels at the angle they have now: flat, 180 degrees,
        in a flat pattern. Unlike crease constraints, these may be added to
        a folded model. Existing constraints under these IDs are kept as
        they are. ``line_ids`` limits the lines; naming a line that is not a
        rigid line between two panels raises ValueError, which says why, as
        :meth:`add_crease_constraints` does.
        """
        rigid = self._hinge_lines(("rigid",))
        selected = list(rigid) if line_ids is None else list(dict.fromkeys(line_ids))
        unknown = [lid for lid in selected if lid not in rigid]
        if unknown:
            raise ValueError(self._not_hinges(unknown, ("rigid",), "rigid lines"))
        result = {}
        for lid in selected:
            cid = f"rigid_{lid}"
            if cid not in self.constraints:
                start, end, _, (first, second) = rigid[lid]
                self.add_dihedral_signed_increment_constraint(
                    start, end,
                    self._far_vertex(first, start, end), self._far_vertex(second, start, end),
                    target_increment=0.0, unit="rad", constraint_id=cid, crease_kind="rigid",
                )
            result[lid] = cid
        return result

    def add_panel_flatness_constraints(self) -> Dict[str, List[str]]:
        """Keep every panel with four or more corners flat.

        Return {panel ID: [constraint IDs]}. The bar lengths of
        :meth:`add_panel_rigidity_constraints_from_surfaces` hold such a
        panel only to second order out of its plane: a corner beyond the
        first three can leave the plane by about the square root of the
        residual (micrometres on millimetre panels) while every bar keeps
        its length. Each such corner gets the constraint
        ``flat_<panel ID>_<point ID>``. It holds the corner at the angle it
        has now about an edge of a large triangle of the panel's corners, so
        a flat panel stays flat to first order. A panel that has these
        constraints already keeps them and gets no others, so folding again
        does not add a second set.
        """
        result = {}
        for cid, constraint in self.constraints.items():
            if constraint.kind == "dihedral_signed_increment" and "flat_panel" in constraint.data:
                result.setdefault(constraint.data["flat_panel"], []).append(cid)
        for sid in self.surfaces:
            vertices = self._surface_vertices(sid)
            if len(vertices) < 4 or sid in result:
                continue
            xyz = np.array([self.point_array(pid) for pid in vertices])
            # A large triangle: the first corner, the corner farthest from
            # it, and the corner farthest from the line through those two.
            offsets = xyz - xyz[0]
            first = int(np.argmax(np.einsum("ij,ij->i", offsets, offsets)))
            length2 = float(offsets[first] @ offsets[first])
            axis = offsets[first] / np.sqrt(length2) if length2 > 0.0 else offsets[first]
            across = offsets - np.outer(offsets @ axis, axis)
            span2 = np.einsum("ij,ij->i", across, across)
            second = int(np.argmax(span2))
            if not span2[second] > 1e-24 * length2:
                raise ValueError(f"Panel '{sid}' is degenerate: its corners are collinear.")
            # Each edge of the triangle: its ends, the corner opposite to it,
            # and its unit direction.
            edges = []
            for i, j, k in ((0, first, second), (first, second, 0), (second, 0, first)):
                direction = xyz[j] - xyz[i]
                edges.append((i, j, k, direction / np.linalg.norm(direction)))

            def lever2(edge, corner):
                """The squared distance of ``corner`` from the line of ``edge``."""
                offset = xyz[corner] - xyz[edge[0]]
                return float(offset @ offset - (offset @ edge[3]) ** 2)

            ids = []
            for index, pid in enumerate(vertices):
                if index in (0, first, second):
                    continue
                # The edge the corner is farthest from is the best hinge.
                i, j, k, _ = max(edges, key=lambda edge: lever2(edge, index))
                cid = self.add_dihedral_signed_increment_constraint(
                    vertices[i], vertices[j], vertices[k], pid,
                    target_increment=0.0, unit="rad", constraint_id=f"flat_{sid}_{pid}",
                )
                self.constraints[cid].data["flat_panel"] = sid
                ids.append(cid)
            result[sid] = ids
        return {sid: result[sid] for sid in self.surfaces if sid in result}

    def _hinge_lines(self, kinds) -> Dict[str, tuple]:
        """Lines of ``kinds`` shared by exactly two panels.

        Return {line ID: (start, end, kind, [its two panels])}.
        """
        return hinge_lines(self, kinds)

    def _not_hinges(self, line_ids, kinds, what: str) -> str:
        """Say why lines are not ``what``: lines of ``kinds`` between two panels."""
        panels_of_edge = panels_by_edge(self)
        reasons = []
        for lid in line_ids[:5]:
            if lid not in self.lines:
                reasons.append(f"there is no line {lid!r}")
                continue
            start, end, kind = self._line_info(lid)
            panels = panels_of_edge.get(frozenset((start, end)), [])
            if kind not in kinds:
                reasons.append(f"{lid!r} is a {kind} line")
            elif not panels:
                reasons.append(f"{lid!r} is an edge of no panel")
            elif len(panels) == 1:
                reasons.append(f"{lid!r} is an edge of panel {panels[0]!r} only")
            else:
                reasons.append(
                    f"{lid!r} is an edge of {len(panels)} panels, {', '.join(map(repr, panels))}"
                )
        if len(line_ids) > 5:
            reasons.append(f"and {len(line_ids) - 5} more")
        return (
            f"These lines are not {what} between two panels: {'; '.join(reasons)}. "
            "A hinge is a line along an edge of exactly the two panels it joins."
        )

    def _check_joints(self, hinges) -> None:
        """Raise ValueError where panels look joined but are not.

        ``hinges`` are the valley, mountain, and rigid lines between two
        panels (see :meth:`_hinge_lines`). Two of them along one edge give
        that hinge two kinds. A corner of one panel inside an edge of another
        that does not have it as a corner, a T-junction, leaves the two apart
        there, as panels are joined only at the corners they share.
        T-junctions are looked for in the flat layout: the model's own when
        it lies flat, otherwise its flat_points, without which they are not
        looked for.
        """
        along_edge: Dict[frozenset, List[str]] = {}
        for lid, (start, end, _, _) in hinges.items():
            along_edge.setdefault(frozenset((start, end)), []).append(lid)
        for lids in along_edge.values():
            if len(lids) > 1:
                start, end, _ = self._line_info(lids[0])
                kinds = ", ".join(f"{lid!r} ({self._line_info(lid)[2]})" for lid in lids)
                raise ValueError(
                    f"The lines {kinds} lie along one edge, {start}-{end}: a hinge "
                    "between two panels takes one line. Keep one of them."
                )
        if self._is_flat():
            layout = dict(zip(self._point_ids, self.coordinates[:, :2].tolist()))
        elif all(
            pid in self.flat_points for sid in self.surfaces for pid in self._surface_vertices(sid)
        ):
            layout = self.flat_points
        else:
            return
        junctions = t_junctions(self, layout)
        if not junctions:
            return
        corner, panel, (start, end) = junctions[0]
        owners = [sid for sid in self.surfaces if corner in self._surface_vertices(sid)]
        them = "them" if len(owners) > 1 else "it"
        more = f" There are {len(junctions) - 1} more like it." if len(junctions) > 1 else ""
        raise ValueError(
            f"Panels are joined only at the corners they share, but corner '{corner}' "
            f"of {'panels' if len(owners) > 1 else 'panel'} {', '.join(map(repr, owners))} "
            f"lies inside the edge {start}-{end} of panel '{panel}', which does not "
            f"have it as a corner, so '{panel}' is not joined to {them} there. Give "
            f"'{panel}' the corner '{corner}' between '{start}' and '{end}'; a straight "
            f"corner is fine.{more}"
        )

    def _far_vertex(self, surface_id: str, start: str, end: str) -> str:
        """The farthest corner on the material side of a panel edge.

        A concave panel can wrap around the line of an edge. Its winding
        gives the inward direction there, even on a folded model. The first
        corner in panel order breaks ties, as for a parallelogram.
        """
        vertices = self._surface_vertices(surface_id)
        if len(vertices) == 3:
            return next(pid for pid in vertices if pid not in (start, end))
        xyz = self._corners(surface_id)
        i, j = vertices.index(start), vertices.index(end)
        if (i + 1) % len(vertices) != j:
            i, j = j, i
        normal = polygon_normal(xyz, f"Panel '{surface_id}'")
        inward = np.cross(normal, xyz[j] - xyz[i])
        distances = (xyz - xyz[i]) @ inward
        farthest = np.max(distances)
        return vertices[np.flatnonzero(distances >= farthest * (1.0 - 1e-9))[0]]

    def _is_flat(self, tol: float = 1e-9) -> bool:
        """Whether every point has the same height, as in a flat pattern.

        The heights may differ by ``tol`` times the pattern's width, so the
        test does not depend on the unit.
        """
        if not self._point_ids:
            return True
        xyz = self.coordinates
        extent = float(np.ptp(xyz[:, :2], axis=0).max())
        return float(np.ptp(xyz[:, 2])) <= tol * extent

    # ------------------------------------------------------------
    # Residual evaluation
    # ------------------------------------------------------------

    @property
    def reference_length(self) -> float:
        """The length coordinate residuals are measured in.

        The mean reference length of the bar constraints, else the model's
        largest extent, else 1.
        """
        return reference_length(self)

    def residual_vector(self, X: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Evaluate all scalar constraint residuals.

        Residuals are dimensionless, so that one tolerance suits every
        pattern, in any unit: a bar's is the relative change of its length,
        a fixed coordinate's, horizontal surface's, or surface height's is
        an offset divided by :attr:`reference_length`, and a dihedral's is
        in radians.

        If X is provided, residuals are evaluated directly from its coordinates
        without modifying the model. During solve(), indexed constraint batches
        and geometry are shared with the analytic Jacobian.
        """
        plan = getattr(self, "_compiled_constraints", None) or CompiledConstraints(self)
        return plan.residual(X)

    # ------------------------------------------------------------
    # Jacobian and mobility
    # ------------------------------------------------------------

    def jacobian(
        self, X: Optional[np.ndarray] = None, *, sparse: bool = True
    ) -> csr_matrix | np.ndarray:
        """Build the analytic residual Jacobian; see :class:`JacobianBuilder`.

        Rows match residual_vector(), columns match coordinate_vector.
        Supplied coordinates are evaluated without modifying this model.
        """
        return JacobianBuilder(self).build(X, sparse=sparse)

    def constraint_jacobian(
        self,
        constraint: str | Constraint,
        X: Optional[np.ndarray] = None,
        *,
        sparse: bool = True,
    ) -> csr_matrix | np.ndarray:
        """Build one constraint's analytic Jacobian with all 3N model columns."""
        return JacobianBuilder(self).for_constraint(constraint, X, sparse=sparse)

    def constraint_rank(
        self,
        tol: float = 1e-8,
    ) -> int:
        """
        Return numerical rank of the constraint Jacobian.

        ``tol``, a finite non-negative number, is the singular-value cutoff.
        """
        tol = finite("tol", tol, nonnegative=True)
        J = self.jacobian(sparse=False)
        return int(np.linalg.matrix_rank(J, tol=tol))

    def mobility(
        self,
        tol: float = 1e-8,
    ) -> int:
        """
        Estimate local mobility:

            mobility = number of variables - rank(J)
        """
        rank = self.constraint_rank(tol=tol)
        return self.num_variables - rank

    # ------------------------------------------------------------
    # Solver
    # ------------------------------------------------------------

    def solve(
        self,
        X0: Optional[np.ndarray] = None,
        update_model: bool = True,
        tol: float = 1e-10,
        rank_tol: float = 1e-8,
        max_nfev: Optional[int] = 2000,
        verbose: int = 0,
        compute_rank: bool = False,
        x_scale: float | np.ndarray | Literal["jac"] = "jac",
        linear_solver: Literal["direct", "lsmr"] = "direct",
        feasibility_tol: float = 1e-6,
    ) -> SolveReport:
        """
        Solve the nonlinear constraint system ``residual_vector(X) = 0``.

        Panel rigidity is a hard constraint: bar lengths, the flatness of
        panels, and rigid lines between panels hold whether or not the
        other constraints can. All constraints are first solved alike, by
        least squares. If that bends panels, the constraints cannot all
        hold with rigid panels, and the compromise is sought again among
        rigid configurations: rigidity rows weigh 100 times more than the
        others, and a few rounds add their multipliers (the method of
        multipliers), which ends at the least-squares compromise of the
        other constraints where rigidity is well conditioned. Gauss-Newton
        steps on the rigidity rows alone then remove what panel strain is
        left, down to about ``tol``. Near a configuration with self-stress,
        where rigidity is ill conditioned, those steps can leave the
        compromise a little short of the best one.

        Args:
            X0:
                Initial guess. If None, use current model coordinates.
            update_model:
                If True, write the solved coordinates into the model.
            tol:
                Stopping tolerance, applied as SciPy's ``ftol`` and
                ``xtol``, and as its ``gtol`` over :attr:`reference_length`:
                the gradient has the unit of one over a length, so the
                test does not depend on the unit. A compromise also drives
                the residuals of panel rigidity down to about this value.
            rank_tol:
                Tolerance for Jacobian rank estimation.
            max_nfev:
                Maximum number of residual evaluations.
            verbose:
                SciPy least_squares verbosity (0 silent, 1 final report,
                2 iteration report). Used by the ``"lsmr"`` solver.
            compute_rank:
                If True, also compute the dense Jacobian rank and the
                mobility. Otherwise both report fields are -1. This is slow
                for large models; :func:`analyze_kinematics` offers the
                same diagnostic separately.
            x_scale:
                Variable scales. The default "jac" adapts scales to inverse
                Jacobian column norms. Use 1.0 for unscaled variables, or
                supply positive scales in coordinate-vector order. This does
                not weight residual rows.
            linear_solver:
                "direct" (default) factorizes the sparse normal equations in
                every trust-region step, which is several times faster than
                an iterative inner solve. If a factorization fails, the solve
                restarts with "lsmr". "lsmr" uses SciPy's trust-region solver
                with LSMR settings atol=btol=1e-10 and maxiter=5000.
            feasibility_tol:
                The largest dimensionless residual, see :meth:`residual_vector`,
                for which ``report.feasible`` is true.

        Tolerances must be finite, ``tol`` positive, and ``max_nfev`` None
        or a positive integer; invalid arguments raise ValueError.

        Returns:
            SolveReport
        """
        if len(self.constraints) == 0:
            raise ValueError("No constraints have been added.")
        if linear_solver not in ("direct", "lsmr"):
            raise ValueError("linear_solver must be 'direct' or 'lsmr'.")
        tol = finite("tol", tol, positive=True)
        rank_tol = finite("rank_tol", rank_tol, nonnegative=True)
        feasibility_tol = finite("feasibility_tol", feasibility_tol, nonnegative=True)
        if max_nfev is not None:
            max_nfev = integer("max_nfev", max_nfev, minimum=1)
        x_scale = checked_x_scale(x_scale, self.num_variables)
        gtol = tol / self.reference_length

        if X0 is None:
            X0 = self.coordinate_vector.copy()
        X0 = np.asarray(X0, dtype=float)
        if X0.size != self.num_variables:
            raise ValueError(
                f"Expected X0 size {self.num_variables}, but got {X0.size}."
            )

        builder = JacobianBuilder(self)

        def residual(X):
            # Looked up on every call so an instrumented residual_vector is used.
            return self.residual_vector(X)

        def minimize(fun, jac, start, budget):
            result = None
            if linear_solver == "direct":
                result = solve_direct(
                    fun, jac, start, tol=tol, max_nfev=budget, x_scale=x_scale, gtol=gtol,
                )
            if result is None:
                result = least_squares(
                    fun, start, jac=jac,
                    xtol=tol, ftol=tol, gtol=gtol, max_nfev=budget,
                    verbose=verbose, x_scale=x_scale,
                    tr_options={"atol": 1e-10, "btol": 1e-10, "maxiter": 5000},
                )
            return result

        with builder.compiled():
            rigid = builder._compiled.rigid
            x, nfev, result = solve_holding_rigid(
                minimize, residual, builder.build, X0, rigid,
                weight=RIGID_WEIGHT, tol=tol, max_nfev=max_nfev, x_scale=x_scale,
            )
            residuals = self.residual_vector(x)
            rank = mobility = -1
            if compute_rank:
                rank = int(np.linalg.matrix_rank(builder.build(x).toarray(), tol=rank_tol))
                mobility = self.num_variables - rank

        if update_model:
            self.coordinate_vector = x

        message = str(result.message)
        rigidity = float(np.max(np.abs(residuals[rigid]), initial=0.0))
        if result.success and rigidity > feasibility_tol:
            message += (
                " Panels are not rigid: their bar lengths, flatness, and rigid "
                f"lines miss by up to {rigidity:.3g}."
            )
        max_abs_residual = float(np.max(np.abs(residuals))) if residuals.size else 0.0
        return SolveReport(
            success=bool(result.success),
            message=message,
            nfev=nfev,
            cost=0.5 * float(residuals @ residuals),
            residual_norm=float(np.linalg.norm(residuals)),
            max_abs_residual=max_abs_residual,
            rank=rank,
            mobility=mobility,
            x=x.copy(),
            feasible=max_abs_residual <= feasibility_tol,
        )

    def print_solve_report(self, report: SolveReport) -> None:
        """
        Print a readable solver report.
        """
        print("Solve report")
        print("------------")
        print(f"Success:            {report.success}")
        print(f"Message:            {report.message}")
        print(f"Function evals:     {report.nfev}")
        print(f"Cost:               {report.cost}")
        print(f"Residual norm:      {report.residual_norm}")
        print(f"Max abs residual:   {report.max_abs_residual}")
        print(f"Feasible:           {report.feasible}")
        if report.rank == -1 and report.mobility == -1:
            print("Jacobian rank:      not computed")
            print("Mobility:           not computed")
            return
        print(f"Jacobian rank:      {report.rank}")
        print(f"Mobility:           {report.mobility}")

        if report.mobility == 0:
            print("Status:             locally unique")
        elif report.mobility > 0:
            print("Status:             underconstrained / mechanism remains")
        else:
            print("Status:             overconstrained or inconsistent")

    # ------------------------------------------------------------
    # File export
    # ------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return the current 3D geometry as JSON-friendly metadata."""
        from ..io.cad_export import model_to_dict

        return model_to_dict(self)

    def save_json(self, filename: str) -> None:
        """Save points, lines, surfaces, and units as 3D JSON metadata."""
        from ..io.cad_export import save_json

        save_json(self, filename)

    def to_fold(
        self,
        *,
        title: Optional[str] = None,
        author: Optional[str] = None,
        description: Optional[str] = None,
    ) -> dict:
        """Return the model as FOLD data, a new dictionary.

        See :func:`origamicad.io.model_to_fold`.
        """
        from ..io.fold_export import model_to_fold

        return model_to_fold(self, title=title, author=author, description=description)

    def save_fold(
        self,
        filename: str,
        *,
        title: Optional[str] = None,
        author: Optional[str] = None,
        description: Optional[str] = None,
    ):
        """Save the model as a FOLD file, the format origami software shares.

        A model that lies flat is written as its crease pattern. A folded
        model is written as its crease pattern, from :attr:`flat_points`,
        with each crease's fold angle, followed by a folded frame with the
        3D coordinates. Hole punches are left out. See
        :func:`origamicad.io.model_to_fold` for the details.
        """
        from ..io.fold_export import save_fold

        return save_fold(self, filename, title=title, author=author, description=description)

    def to_obj(
        self,
        *,
        flat: bool = False,
        triangulate: bool = False,
        uv: bool = False,
        name: str = "OrigamiCAD",
    ) -> str:
        """Return the model as Wavefront OBJ text.

        See :func:`origamicad.io.model_to_obj`.
        """
        from ..io.obj_export import model_to_obj

        return model_to_obj(self, flat=flat, triangulate=triangulate, uv=uv, name=name)

    def save_obj(
        self,
        filename: str,
        *,
        flat: bool = False,
        triangulate: bool = False,
        uv: bool = False,
        name: str = "OrigamiCAD",
    ):
        """Save the model as a Wavefront OBJ mesh, as it is now.

        Every panel is one face, unless ``triangulate=True`` splits the
        panels into triangles that leave their hole punches open.
        ``flat=True`` writes the flat pattern instead, and ``uv=True`` adds
        texture coordinates from it. The file loads in MERLIN2's ReadOBJ.
        See :func:`origamicad.io.model_to_obj`.
        """
        from ..io.obj_export import save_obj

        return save_obj(
            self, filename, flat=flat, triangulate=triangulate, uv=uv, name=name,
        )

    def save_stl(self, filename: str, thickness: float = 0.0) -> None:
        """Save panel geometry as an ASCII STL mesh."""
        from ..io.cad_export import save_stl

        save_stl(self, filename, thickness=thickness)

    def save_step(
        self,
        filename: str,
        thickness: float = 0.0,
        *,
        separate_layer_parts: bool = False,
    ) -> None:
        """Save panel geometry as a STEP surface or solid model.

        Zero-thickness panels share edges in connected shells, with adjacent
        coplanar panels merged into one face.
        Use ``separate_layer_parts=True`` on a stacked model, one with
        :attr:`layers`, to create one importable STEP part per layer and
        retain the individual panel faces.
        """
        from ..io.cad_export import save_step

        save_step(
            self,
            filename,
            thickness=thickness,
            separate_layer_parts=separate_layer_parts,
        )

    def save_sat(self, filename: str) -> None:
        """Save the panels as one zero-thickness ACIS SAT sheet.

        The panels must form one connected open sheet. Adjacent coplanar
        panels merge into one face, and hole punches become inner loops.
        """
        from ..io.cad_export import save_sat

        save_sat(self, filename)

    def save_cad(
        self,
        filename: str,
        thickness: float = 0.0,
        *,
        separate_layer_parts: bool = False,
    ) -> None:
        """Export JSON, FOLD, OBJ, STL, STEP, or ACIS SAT based on the filename extension."""
        from ..io.cad_export import save_cad

        save_cad(
            self,
            filename,
            thickness=thickness,
            separate_layer_parts=separate_layer_parts,
        )

    def save_xy_dxf(self, filename: str, point_tol: float = 1e-9, **dxf_options):
        """Project the current 3D structure to x-y and save it as DXF.

        ``dxf_options`` are the keyword options of :meth:`TwoDDrawer.save_dxf`.
        """
        return self.to_2d_drawer(point_tol=point_tol).save_dxf(filename, **dxf_options)

    # ------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------

    @staticmethod
    def _angle_to_rad(angle: float, unit: Literal["rad", "deg"] = "rad") -> float:
        if unit == "rad":
            return float(angle)

        if unit == "deg":
            return float(np.deg2rad(angle))

        raise ValueError("unit must be 'rad' or 'deg'.")

    @staticmethod
    def _wrap_to_pi(angle: float) -> float:
        """
        Wrap angle to (-pi, pi].
        """
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    @staticmethod
    def _unit_vector(
        v: np.ndarray,
        name: str,
        reference2: float,
        eps: float = 1e-12,
    ) -> np.ndarray:
        """``v`` as a unit vector; ValueError if it is no longer than ``eps``
        times the length whose square is ``reference2``, so the test does not
        depend on the unit."""
        length2 = float(v @ v)

        if not length2 > eps * eps * reference2:
            raise ValueError(f"{name} has near-zero length.")

        return v / math.sqrt(length2)

    def _orient_flat_crease(
        self,
        edge_start: str,
        edge_end: str,
        left_point: str,
        flat_now: bool,
        eps: float = 1e-12,
    ) -> Tuple[str, str]:
        """Orient a crease so that ``left_point`` lies to its right when flat.

        The flat layout is the model's own x-y coordinates when ``flat_now``,
        otherwise its :attr:`flat_points`.
        """
        if flat_now:
            a, b, c = (self.point_array(pid)[:2] for pid in (edge_start, edge_end, left_point))
        else:
            a, b, c = (np.asarray(self.flat_points[pid]) for pid in (edge_start, edge_end, left_point))
        edge = b - a
        toward_point = c - a
        signed_area = float(edge[0] * toward_point[1] - edge[1] * toward_point[0])

        # Relative to the two lengths, so the test does not depend on the unit.
        if not abs(signed_area) > eps * float(np.linalg.norm(edge) * np.linalg.norm(toward_point)):
            raise ValueError(
                f"Cannot orient crease {edge_start}-{edge_end}: its panel's "
                "point is collinear with it in the flat XY pattern."
            )

        if signed_area > 0.0:
            return edge_end, edge_start

        return edge_start, edge_end

    def _flat_increment(
        self,
        edge_start: str,
        edge_end: str,
        left_point: str,
        right_point: str,
        flat_now: bool,
    ) -> float:
        """How far a hinge is folded from flat, signed, in radians.

        ``left_point`` and ``right_point`` lie on the two panels the hinge
        joins, off the hinge. The hinge is oriented by the flat layout (see
        :meth:`_orient_flat_crease`), so the angle is positive when the
        panels fold up, toward +z of the flat pattern, as a valley crease
        does, and negative for a mountain crease, whatever the panels'
        winding. It is the change ``sign * (pi - dihedral)`` that a crease
        constraint drives.
        """
        start, end = self._orient_flat_crease(edge_start, edge_end, left_point, flat_now)
        return self._wrap_to_pi(self.signed_dihedral_angle(start, end, left_point, right_point) - np.pi)

    def _surface_vertices(self, surface_id: str) -> List[str]:
        """
        Return vertex IDs of a surface.

        This supports both dictionary-style surfaces and dataclass-style surfaces.
        """
        if surface_id not in self.surfaces:
            raise ValueError(f"Surface '{surface_id}' does not exist.")

        surface = self.surfaces[surface_id]

        if isinstance(surface, dict):
            return list(surface["vertices"])

        return list(surface.vertices)

    def _line_info(self, line_id: str) -> Tuple[str, str, str]:
        """
        Return start, end, kind of a line.
        """
        if line_id not in self.lines:
            raise ValueError(f"Line '{line_id}' does not exist.")

        line = self.lines[line_id]

        if isinstance(line, dict):
            return line["start"], line["end"], line["kind"]

        return line.start, line.end, line.kind

    def _non_collinear_triplet_from_surface(
        self,
        surface_id: str,
        eps: float = 1e-9,
    ) -> Tuple[str, str, str]:
        """
        Pick three non-collinear points from a surface.

        The first three corners, in order, whose angle at the first of them
        has a sine above ``eps``: a test relative to the sides, so the choice
        does not depend on the unit.
        """
        vertices = self._surface_vertices(surface_id)

        if len(vertices) < 3:
            raise ValueError(f"Surface '{surface_id}' has fewer than 3 vertices.")

        for p1, p2, p3 in combinations(vertices, 3):
            x1 = self.point_array(p1)
            first, second = self.point_array(p2) - x1, self.point_array(p3) - x1
            area = float(np.linalg.norm(np.cross(first, second)))
            if area > eps * float(np.linalg.norm(first) * np.linalg.norm(second)):
                return p1, p2, p3

        raise ValueError(f"Surface '{surface_id}' is degenerate or collinear.")
