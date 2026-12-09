"""Fold any crease pattern by the dihedral angles of its creases.

Every panel is rigid, and every crease holds the angle between the two panels
it joins. Panel heights are not prescribed: they follow from the crease
angles. One panel stays in place.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np

from .._validation import finite, integer
from ._direct import checked_x_scale
from ._evaluation import CompiledConstraints, holds_panels_rigid
from ._tangent import predict_dihedral_tangent
from .cadder import Constraint
from .topology import connected_panels

if TYPE_CHECKING:
    from .cadder import Cadder, SolveReport


@dataclass(frozen=True)
class HybridInfo:
    """How the tangent prediction and the final refinement went."""

    requested_steps: int
    completed_steps: int
    refinement_nfev: int
    linear_iterations: int
    fallback_reason: Optional[str]


@dataclass(frozen=True)
class KinematicsAnalysis:
    """Jacobian rank and local mobility at one configuration."""

    rank: int
    mobility: int
    num_variables: int
    num_residuals: int


@dataclass(frozen=True)
class CreaseFoldResult:
    """Folded model and solver diagnostics from :func:`fold_creases`.

    ``against_labels`` lists the creases, driven or not, that ended up folded
    to the other side than their mountain/valley labels say.
    """

    model: Cadder
    report: SolveReport
    creases: dict[str, str]
    hybrid: HybridInfo
    against_labels: tuple[str, ...] = ()


# Folding changes the data of these constraints in place (new targets and
# heights), so a working copy gets its own copies of them.
_RETARGETED = ("dihedral_signed_increment", "surface_z_value")


def _working_copy(model: Cadder) -> Cadder:
    """A copy that a fold may change. Unchanged topology stays shared.

    The copy owns its coordinates and its constraint dictionary; only the
    constraints a fold retargets are copied. Copying the whole model with
    ``copy.deepcopy`` would take longer than the fold itself.
    """
    work = model._copy_with_own_points()
    work.constraints = {
        cid: Constraint(c.id, c.kind, dict(c.data)) if c.kind in _RETARGETED else c
        for cid, c in model.constraints.items()
    }
    return work


def _coordinates(values, name: str, size: int) -> np.ndarray:
    """``values`` as a new vector of ``size`` finite coordinates, or ValueError."""
    try:
        vector = np.array(values, dtype=float)
    except (TypeError, ValueError):
        vector = np.empty(0)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a vector of {size} finite coordinates.")
    return vector


def _dihedral_rad(value, unit: str, name: str) -> float:
    angle = finite(name, value)  # refuses booleans and text, as well as NaN
    theta = float(np.deg2rad(angle)) if unit == "deg" else angle
    if not 0.0 < theta < np.pi:
        raise ValueError(f"{name} must be between 0 and 180 degrees.")
    return theta


def _current_dihedrals(model: Cadder, constraint_ids, coordinates) -> np.ndarray:
    """Unsigned dihedral angle of each crease at ``coordinates``; pi when flat.

    Angles above pi mean a crease is folded against its mountain/valley label.
    """
    constraints = [model.constraints[cid] for cid in constraint_ids]
    residual = CompiledConstraints(model, constraints).residual(coordinates)
    targets = np.array([c.data["target_increment"] for c in constraints])
    signs = np.array([c.data["sign"] for c in constraints], dtype=float)
    increments = (residual + targets + np.pi) % (2.0 * np.pi) - np.pi
    return np.pi - signs * increments


def _keep_flat_points(model: Cadder) -> None:
    """Record where the points of a model that lies flat lie in the pattern.

    Only points without flat coordinates get them, so that a model folded
    from flat can later be measured from the flat state.
    """
    if model._is_flat():
        missing = {
            pid: (float(x), float(y))
            for pid, (x, y, _) in zip(model.point_ids, model.coordinates)
            if pid not in model.flat_points
        }
        if missing:
            model.flat_points = {**model.flat_points, **missing}


def _creases_against_labels(model: Cadder) -> tuple[str, ...]:
    """The creases folded to the other side than their labels say.

    A crease with its constraint, ``crease_<line ID>``, is measured by it,
    all at once; any other is measured from its flat layout, and left out
    when that is unknown.
    """
    flat_now = model._is_flat()
    hinges = model._hinge_lines(("valley", "mountain"))
    measured = [
        lid for lid in hinges
        if (constraint := model.constraints.get(f"crease_{lid}")) is not None
        and constraint.kind == "dihedral_signed_increment"
        and constraint.data.get("crease_kind") in ("valley", "mountain")
    ]
    against = set()
    if measured:
        angles = _current_dihedrals(
            model, [f"crease_{lid}" for lid in measured], model.coordinate_vector,
        )
        against.update(lid for lid, angle in zip(measured, angles) if angle > np.pi + 1e-6)
    unmeasured = set(hinges) - set(measured)
    for line_id, (start, end, kind, (first, second)) in hinges.items():
        if line_id not in unmeasured:
            continue
        left = model._far_vertex(first, start, end)
        right = model._far_vertex(second, start, end)
        if not flat_now and not all(pid in model.flat_points for pid in (start, end, left)):
            continue
        start, end = model._orient_flat_crease(start, end, left, flat_now)
        increment = model._wrap_to_pi(model.signed_dihedral_angle(start, end, left, right) - np.pi)
        if (1.0 if kind == "valley" else -1.0) * increment < -1e-6:
            against.add(line_id)
    return tuple(lid for lid in hinges if lid in against)


def _rigidity_error(model: Cadder, coordinates: np.ndarray) -> float:
    """How far ``coordinates`` are from keeping the panels rigid.

    The largest residual of the bar lengths, panel flatness, and rigid lines
    (see :meth:`Cadder.solve`), 0 for a model without them.
    """
    rigid = [c for c in model.constraints.values() if holds_panels_rigid(c)]
    if not rigid:
        return 0.0
    return float(np.max(np.abs(CompiledConstraints(model, rigid).residual(coordinates))))


def _tangent_path(model, schedule, start, driven, nudged, **options):
    """Tangent prediction along ``schedule``, one row of angles per step.

    ``nudged`` lists creases that are not driven and lie flat. Their first
    step also folds each of them toward its label, as far as the driven
    creases go on average, so that the fold leaves the flat state on the
    branch the labels choose; then they turn freely again. Return the last
    coordinates, the completed steps, the LSMR iterations, and the failure
    reason or None.
    """
    x, completed, iterations = start, 0, 0
    step = float(np.mean(schedule[0] - schedule[1])) if len(schedule) > 1 else 0.0
    if nudged and step > 0.0:
        existing = set(model.constraints)
        nudge_ids = [
            cid for cid in model.add_crease_constraints(nudged).values() if cid not in existing
        ]
        try:
            angles = np.column_stack((
                schedule[:2], np.tile([[np.pi], [np.pi - step]], (1, len(nudge_ids))),
            ))
            prediction = predict_dihedral_tangent(
                model, angles, X0=x, constraint_ids=[*driven, *nudge_ids], **options,
            )
        finally:
            for cid in nudge_ids:
                del model.constraints[cid]
        iterations += prediction.linear_iterations
        if not prediction.success:
            return prediction.x, 0, iterations, prediction.failure_reason
        x, completed, schedule = prediction.x, 1, schedule[1:]
    if len(schedule) > 1:
        prediction = predict_dihedral_tangent(
            model, schedule, X0=x, constraint_ids=driven, **options,
        )
        x = prediction.x
        completed += prediction.completed_steps
        iterations += prediction.linear_iterations
        return x, completed, iterations, prediction.failure_reason
    return x, completed, iterations, None


def _set_frame(model: Cadder, panel: str) -> None:
    """Hold one panel of every connected piece in place.

    ``panel`` holds its own piece; every other piece, a set of panels that
    shares no point with the rest, holds its first panel. A different choice
    replaces an earlier frame. The frame's constraints name their panel in
    their data, so that no constraint of the caller's is taken for one of
    them. Coordinates that the model's own constraints already fix, such as
    the heights of a panel held at a height, are left to those constraints,
    so that the frame cannot disagree with them.
    """
    chosen = [panel if panel in piece else piece[0] for piece in connected_panels(model)]
    previous = [
        cid for cid, constraint in model.constraints.items()
        if constraint.kind == "fixed_coordinate" and "frame" in constraint.data
    ]
    if {model.constraints[cid].data["frame"] for cid in previous} == set(chosen):
        return
    for cid in previous:
        del model.constraints[cid]
    held = set()
    for constraint in model.constraints.values():
        if constraint.kind == "fixed_coordinate":
            held.add((constraint.data["point"], constraint.data["axis"]))
        elif constraint.kind == "surface_z_value":
            held.update((pid, "z") for pid in model._surface_vertices(constraint.data["surface"]))
    for frame_panel in chosen:
        for pid, axis in _frame_coordinates(model, frame_panel):
            if (pid, axis) in held:
                continue
            cid = model.add_fixed_coordinate_constraint(
                pid, axis, constraint_id=f"frame_{frame_panel}_{pid}_{axis}",
            )
            model.constraints[cid].data["frame"] = frame_panel


def _frame_coordinates(model: Cadder, panel: str) -> list[tuple[str, str]]:
    """Six coordinates of three corners that hold a panel, however it lies.

    The first corner keeps x, y, and z. The second keeps the two coordinates
    across the edge to it, so the panel cannot turn about the first corner,
    and the third keeps the coordinate it would move along if the panel
    turned about that edge. A level panel keeps (p0 x, y, z), (p1 across
    the edge, z), and (p2 z).
    """
    p0, p1, p2 = model._non_collinear_triplet_from_surface(panel)
    a, b, c = (model.point_array(pid) for pid in (p0, p1, p2))
    edge = b - a
    along = int(np.argmax(np.abs(edge)))
    turn = int(np.argmax(np.abs(np.cross(edge, c - a))))
    return [
        (p0, "x"), (p0, "y"), (p0, "z"),
        *((p1, axis) for index, axis in enumerate("xyz") if index != along),
        (p2, "xyz"[turn]),
    ]


def fold_creases(
    model: Cadder,
    dihedral: Mapping[str, float],
    *,
    unit: Literal["deg", "rad"] = "deg",
    fixed_panel: Optional[str] = None,
    add_constraints: Optional[Callable[[Cadder], object]] = None,
    steps: int = 3,
    X0: Optional[np.ndarray] = None,
    guess: Optional[np.ndarray | Callable[[Cadder], np.ndarray]] = None,
    tol: float = 1e-10,
    max_nfev: Optional[int] = 5000,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    linear_solver: Literal["direct", "lsmr"] = "direct",
    verbose: bool = False,
) -> CreaseFoldResult:
    """Fold any crease pattern to the given crease dihedral angles.

    A crease is a valley or mountain line shared by two panels, and its
    dihedral angle is the angle between those panels: 180 degrees when flat.
    ``dihedral`` maps the line IDs of the creases to drive to their angles,
    each its own: the angles of a rigid fold seldom agree. Creases left out
    turn freely, and their mountain/valley labels are then not enforced. A
    pattern whose creases all fold to one angle, like the hexagon patterns,
    says so in its own fold. The label of a driven
    crease sets the side it folds to. A rigid line between two panels does
    not fold: it keeps the angle it has, flat in a flat pattern (see
    :meth:`Cadder.add_rigid_line_constraints`). Panels are rigid and flat
    (see :meth:`Cadder.add_panel_flatness_constraints`), and
    ``fixed_panel`` (by default the first panel) stays in place, as does the
    first panel of every other piece that shares no point with it; nothing
    else is prescribed, so panel heights follow from the angles. The
    model's other constraints are kept and enforced as well. Panels are
    joined only at the corners they share: a corner of one panel inside an
    edge of another (a T-junction), two lines along one edge, and a driven
    line that is not a crease between two panels raise ValueError saying
    why (see :meth:`Cadder.add_crease_constraints`).

    ``add_constraints`` lets a pattern add conditions of its own, such as
    the heights its panels keep: it is called with the model being folded
    after the panel and crease constraints are added and before the frame
    is set, and the constraints it adds are kept and enforced like any
    other. The frame leaves alone the coordinates they fix. It may raise
    ValueError to refuse a model it cannot fold.

    ``model`` is not changed. ``result.model`` is a new, folded model that
    shares unchanged topology with ``model``; ``result.creases`` maps each
    driven line to its constraint ID. A folded model folds on from its
    current angles: one that ``fold_creases`` or ``fold`` returned keeps its
    crease constraints, and any other measures its creases from its
    :attr:`Cadder.flat_points`, which models made from a pattern and the
    3D JSON files they are saved to keep. A folded model without them
    raises ValueError, because its angles cannot be measured from the flat
    state.

    With ``steps`` > 0, each driven crease's angle moves linearly from its
    current value to its target in that many first-order steps, starting
    from ``X0`` (by default the current coordinates), and a nonlinear solve
    then refines the result. The steps need a sound start: when the starting
    coordinates miss panel rigidity by more than 1e-6, or some driven
    creases start folded against their labels, they are skipped, and
    ``result.hybrid.fallback_reason`` says why, as it does when a step
    fails. Without steps, the solve starts from ``guess``: coordinates, or
    a function of the model being folded that returns them, called only
    then; by default ``X0``. ``steps=0`` therefore solves directly; from a
    flat model, give a folded ``guess`` or ``X0``.

    The targets must suit each other, as the angles of one rigid fold do;
    otherwise the solve ends in a least-squares compromise of the crease
    angles and the model's other constraints, which
    ``result.report.feasible`` and ``max_abs_residual`` show. Panels stay
    rigid and flat in a compromise too (see :meth:`Cadder.solve`).

    Starting exactly flat is a branch point: driving some creases can fold
    the others against their labels, as when a straight crease line folds
    alone. ``result.against_labels`` lists such creases. When a fold from
    flat that drives some creases ends with any, it is done again with the
    creases left out nudged toward their labels in the first step, and the
    result with fewer creases against their labels is kept. Driving every
    crease leaves the choice to the labels from the start.

    A model that lies flat gets :attr:`Cadder.flat_points` for the points
    without them, so the folded model can be measured from the flat state.
    Holes move with their panels. ``tol``, ``max_nfev``, ``x_scale``,
    and ``linear_solver`` are passed to :meth:`Cadder.solve`, and checked
    as it checks them before any work is done; angles must be numbers, not
    booleans or text.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer.")
    if unit not in ("deg", "rad"):
        raise ValueError("unit must be 'deg' or 'rad'.")
    if fixed_panel is not None and fixed_panel not in model.surfaces:
        raise ValueError(f"Panel '{fixed_panel}' does not exist.")
    if not isinstance(dihedral, Mapping):
        raise ValueError(
            "dihedral must map the line IDs of the creases to drive to their "
            "angles, such as {'l3': 120.0}."
        )
    targets_by_line = {
        lid: _dihedral_rad(value, unit, f"dihedral[{lid!r}]")
        for lid, value in dihedral.items()
    }
    if not targets_by_line:
        raise ValueError("dihedral must name at least one crease.")
    if not model.surfaces:
        raise ValueError("The model has no panels.")
    # The solver options are checked before any work, as Cadder.solve would.
    if linear_solver not in ("direct", "lsmr"):
        raise ValueError("linear_solver must be 'direct' or 'lsmr'.")
    tol = finite("tol", tol, positive=True)
    if max_nfev is not None:
        max_nfev = integer("max_nfev", max_nfev, minimum=1)
    x_scale = checked_x_scale(x_scale, model.num_variables)
    if X0 is not None:
        X0 = _coordinates(X0, "X0", model.num_variables)
    if guess is not None and not callable(guess):
        guess = _coordinates(guess, "guess", model.num_variables)
    if add_constraints is not None and not callable(add_constraints):
        raise ValueError("add_constraints must be a function of the model being folded.")

    model = _working_copy(model)
    flat_start = model._is_flat()
    _keep_flat_points(model)
    model.add_panel_rigidity_constraints_from_surfaces()
    model.add_panel_flatness_constraints()
    creases = model.add_crease_constraints(targets_by_line)
    if not creases:
        raise ValueError("The model has no creases between two panels.")
    held = model.add_rigid_line_constraints()
    driven = list(creases.values())
    kept = set(driven) | set(held.values())
    for lid in model.lines:
        # A constraint made earlier for a crease not driven now, or for a
        # line that is no longer a rigid line between two panels: the
        # line turns freely. Other constraints are the caller's and stay.
        for cid in (f"crease_{lid}", f"rigid_{lid}"):
            constraint = model.constraints.get(cid)
            if (cid not in kept and constraint is not None
                    and constraint.kind == "dihedral_signed_increment"):
                del model.constraints[cid]
    if add_constraints is not None:
        add_constraints(model)
    _set_frame(model, fixed_panel or next(iter(model.surfaces)))

    signs = np.array([model.constraints[cid].data["sign"] for cid in driven], dtype=float)
    final = np.array([targets_by_line[lid] for lid in creases])
    final_targets = signs * (np.pi - final)
    start = X0.copy() if X0 is not None else model.coordinate_vector.copy()

    def direct_start():
        """Where the solve starts without tangent steps: ``guess``, else the start."""
        if guess is None:
            return start
        if callable(guess):
            return _coordinates(guess(model), "The guess", model.num_variables)
        return guess.copy()

    def attempt(nudged):
        """Predict, refine, and return the report and the hybrid record."""
        hybrid = {
            "requested_steps": int(steps), "completed_steps": 0,
            "refinement_nfev": 0, "linear_iterations": 0, "fallback_reason": None,
        }
        predicted = None
        rigidity = _rigidity_error(model, start) if steps else 0.0
        if rigidity > 1e-6:
            hybrid["fallback_reason"] = (
                "The starting coordinates do not keep the panels rigid (they miss "
                f"by up to {rigidity:.3g}), so tangent prediction was skipped."
            )
        elif steps:
            start_dihedrals = _current_dihedrals(model, driven, start)
            if np.any(start_dihedrals > np.pi + 1e-9):
                hybrid["fallback_reason"] = (
                    "Some creases start folded against their mountain/valley "
                    "labels, so tangent prediction was skipped."
                )
            else:
                start_dihedrals = np.minimum(start_dihedrals, np.pi)
                try:
                    for cid, target in zip(driven, signs * (np.pi - start_dihedrals)):
                        model.constraints[cid].data["target_increment"] = float(target)
                    x, completed, iterations, failure = _tangent_path(
                        model, np.linspace(start_dihedrals, final, int(steps) + 1),
                        start, driven, nudged, linear_tol=1e-10, maxiter=5000,
                        x_scale=x_scale, linear_solver=linear_solver,
                    )
                    hybrid["completed_steps"] = completed
                    hybrid["linear_iterations"] = iterations
                    if failure is None:
                        predicted = x
                    else:
                        hybrid["fallback_reason"] = failure
                finally:
                    for cid, target in zip(driven, final_targets):
                        model.constraints[cid].data["target_increment"] = float(target)
        for cid, target in zip(driven, final_targets):
            model.constraints[cid].data["target_increment"] = float(target)

        report = model.solve(
            X0=direct_start() if predicted is None else predicted,
            update_model=True, max_nfev=max_nfev, tol=tol, compute_rank=False,
            x_scale=x_scale, linear_solver=linear_solver,
        )
        hybrid["refinement_nfev"] = report.nfev
        return report, hybrid

    report, hybrid = attempt(())
    against = _creases_against_labels(model)
    free = [lid for lid in model._hinge_lines(("valley", "mountain")) if lid not in creases]
    if against and steps and flat_start and X0 is None and free:
        # The fold left the flat state on a branch the labels do not choose:
        # fold again with the free creases nudged toward their labels.
        first = model.coordinate_vector.copy(), report, hybrid, against
        model.coordinate_vector = start
        report, hybrid = attempt(free)
        against = _creases_against_labels(model)
        if len(against) >= len(first[3]):
            model.coordinate_vector = first[0]
            _, report, hybrid, against = first
    if verbose:
        print(
            f"[fold_creases] {len(driven)} creases, "
            f"max_residual={report.max_abs_residual:.3e}, success={report.success}, "
            f"feasible={report.feasible}"
        )

    return CreaseFoldResult(
        model=model, report=report, creases=creases, hybrid=HybridInfo(**hybrid),
        against_labels=against,
    )


def analyze_kinematics(model: Cadder, tol: float = 1e-8) -> KinematicsAnalysis:
    """Calculate rank and local mobility at the model's current configuration.

    Pass a folded model, such as ``fold_creases(...).model``, so that the
    constraints exist. This explicit diagnostic builds the analytical
    Jacobian and computes its dense numerical rank, which can require
    substantial time and memory for large models. ``tol`` is the absolute
    singular-value cutoff for rank.

    Return ``rank``, ``mobility``, ``num_variables``, and ``num_residuals``.
    Mobility is the number of variables minus rank; unconstrained points
    count toward it, holes add nothing. The model and any previous
    SolveReport are left unchanged; no optimization is run.
    """
    tol = finite("tol", tol, nonnegative=True)
    jacobian = model.jacobian()
    num_residuals, num_variables = jacobian.shape
    rank = (
        int(np.linalg.matrix_rank(jacobian.toarray(), tol=tol))
        if num_residuals and num_variables else 0
    )
    return KinematicsAnalysis(
        rank=rank,
        mobility=num_variables - rank,
        num_variables=num_variables,
        num_residuals=num_residuals,
    )
