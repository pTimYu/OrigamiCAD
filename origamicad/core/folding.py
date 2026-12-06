"""Fold any crease pattern by the dihedral angles of its creases.

Every panel is rigid, and every crease holds the angle between the two panels
it joins. Panel heights are not prescribed: they follow from the crease
angles. One panel stays in place.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np

from ._evaluation import CompiledConstraints
from ._tangent import predict_dihedral_tangent
from .cadder import Constraint
from .panel_holes import panel_only_geometry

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
class CreaseFoldResult:
    """Folded model and solver diagnostics from :func:`fold_creases`."""

    model: Cadder
    report: SolveReport
    creases: dict[str, str]
    hybrid: HybridInfo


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


def _panel_vector(name, value, coordinate_indices, full_size, panel_size):
    """Reduce a full-model vector to panel points; accept one already reduced."""
    value = np.asarray(value, dtype=float)
    if value.size == full_size:
        return value.ravel()[coordinate_indices]
    if value.size != panel_size:
        raise ValueError(
            f"Expected {name} size {full_size} (with holes) or "
            f"{panel_size} (panel points), but got {value.size}."
        )
    return value


def _dihedral_rad(value, unit: str, name: str) -> float:
    try:
        angle = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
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


def _set_frame(model: Cadder, panel: str) -> None:
    """Hold one panel in place; a different panel replaces an earlier frame.

    The frame's constraints name their panel in their data, so that no
    constraint of the caller's is taken for one of them.
    """
    previous = [
        cid for cid, constraint in model.constraints.items()
        if constraint.kind == "fixed_coordinate" and "frame" in constraint.data
    ]
    if any(model.constraints[cid].data["frame"] == panel for cid in previous):
        return
    for cid in previous:
        del model.constraints[cid]
    p0, p1, p2 = model._non_collinear_triplet_from_surface(panel)
    dx, dy = np.abs(model.point_array(p1)[:2] - model.point_array(p0)[:2])
    # Fixing p1's coordinate across the edge p0-p1 removes the spin about z.
    across = "y" if dx >= dy else "x"
    for pid, axis in ((p0, "x"), (p0, "y"), (p0, "z"), (p1, across), (p1, "z"), (p2, "z")):
        cid = model.add_fixed_coordinate_constraint(
            pid, axis, constraint_id=f"frame_{panel}_{pid}_{axis}",
        )
        model.constraints[cid].data["frame"] = panel


def fold_creases(
    model: Cadder,
    dihedral: float | Mapping[str, float],
    *,
    unit: Literal["deg", "rad"] = "deg",
    fixed_panel: Optional[str] = None,
    steps: int = 3,
    X0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_nfev: Optional[int] = 5000,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    linear_solver: Literal["direct", "lsmr"] = "direct",
    verbose: bool = False,
) -> CreaseFoldResult:
    """Fold any crease pattern to the given crease dihedral angles.

    A crease is a valley or mountain line shared by two panels, and its
    dihedral angle is the angle between those panels: 180 degrees when flat.
    ``dihedral`` is one angle for every crease, or a mapping from line IDs to
    angles; creases left out of the mapping turn freely, and their
    mountain/valley labels are then not enforced. The label of a driven
    crease sets the side it folds to. A rigid line between two panels does
    not fold: it keeps the angle it has, flat in a flat pattern (see
    :meth:`Cadder.add_rigid_line_constraints`). Panels are rigid and flat
    (see :meth:`Cadder.add_panel_flatness_constraints`), and
    ``fixed_panel`` (by default the first panel) stays in place; nothing
    else is prescribed, so panel heights follow from the angles. The
    model's other constraints are kept and enforced as well.

    ``model`` is not changed. ``result.model`` is a new, folded model that
    shares unchanged topology with ``model``; ``result.creases`` maps each
    driven line to its constraint ID. Start from the flat model. A model that
    ``fold_creases`` returned can be folded again: it keeps its crease
    constraints, and the fold continues from its current angles. Other folded
    models raise ValueError, because their angles cannot be measured from
    the flat state.

    With ``steps`` > 0, each driven crease's angle moves linearly from its
    current value to its target in that many first-order steps, and a
    nonlinear solve then refines the result. ``steps=0`` solves directly from
    ``X0`` (by default the current coordinates); from a flat model, give a
    folded ``X0``. The targets must suit each other, as the angles of one
    rigid fold do; otherwise the solve ends in a least-squares compromise,
    which ``result.report.max_abs_residual`` shows. Starting exactly flat
    is a branch point: drive every crease, so the labels choose the branch.
    Hole contours move with their panels. ``tol``, ``max_nfev``, ``x_scale``,
    and ``linear_solver`` are passed to :meth:`Cadder.solve`.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer.")
    if unit not in ("deg", "rad"):
        raise ValueError("unit must be 'deg' or 'rad'.")
    if fixed_panel is not None and fixed_panel not in model.surfaces:
        raise ValueError(f"Panel '{fixed_panel}' does not exist.")
    if isinstance(dihedral, Mapping):
        targets_by_line = {
            lid: _dihedral_rad(value, unit, f"dihedral[{lid!r}]")
            for lid, value in dihedral.items()
        }
        if not targets_by_line:
            raise ValueError("dihedral must name at least one crease.")
        line_ids = list(targets_by_line)
    else:
        common = _dihedral_rad(dihedral, unit, "dihedral")
        line_ids = None
    if not model.surfaces:
        raise ValueError("The model has no panels.")

    model = _working_copy(model)
    full_size = model.num_variables
    with panel_only_geometry(model) as coordinate_indices:
        if coordinate_indices is not None:
            sizes = (coordinate_indices, full_size, model.num_variables)
            if X0 is not None:
                X0 = _panel_vector("X0", X0, *sizes)
            if np.ndim(x_scale) > 0:
                x_scale = _panel_vector("x_scale", x_scale, *sizes)

        model.add_panel_rigidity_constraints_from_surfaces()
        model.add_panel_flatness_constraints()
        creases = model.add_crease_constraints(line_ids)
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
        _set_frame(model, fixed_panel or next(iter(model.surfaces)))

        signs = np.array([model.constraints[cid].data["sign"] for cid in driven], dtype=float)
        final = (
            np.full(len(driven), common) if line_ids is None
            else np.array([targets_by_line[lid] for lid in creases])
        )
        final_targets = signs * (np.pi - final)
        start = (
            np.asarray(X0, dtype=float).copy() if X0 is not None
            else model.coordinate_vector.copy()
        )
        hybrid = {
            "requested_steps": int(steps), "completed_steps": 0,
            "refinement_nfev": 0, "linear_iterations": 0, "fallback_reason": None,
        }
        guess = None
        if steps:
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
                    prediction = predict_dihedral_tangent(
                        model, np.linspace(start_dihedrals, final, int(steps) + 1),
                        X0=start, constraint_ids=driven, linear_tol=1e-10, maxiter=5000,
                        x_scale=x_scale, linear_solver=linear_solver,
                    )
                    hybrid["completed_steps"] = prediction.completed_steps
                    hybrid["linear_iterations"] = prediction.linear_iterations
                    if prediction.success:
                        guess = prediction.x
                    else:
                        hybrid["fallback_reason"] = prediction.failure_reason
                finally:
                    for cid, target in zip(driven, final_targets):
                        model.constraints[cid].data["target_increment"] = float(target)
        for cid, target in zip(driven, final_targets):
            model.constraints[cid].data["target_increment"] = float(target)

        report = model.solve(
            X0=start if guess is None else guess,
            update_model=True, max_nfev=max_nfev, tol=tol, compute_rank=False,
            x_scale=x_scale, linear_solver=linear_solver,
        )
        hybrid["refinement_nfev"] = report.nfev
        if verbose:
            print(
                f"[fold_creases] {len(driven)} creases, "
                f"max_residual={report.max_abs_residual:.3e}, success={report.success}"
            )

    if coordinate_indices is not None:
        report.x = model.coordinate_vector.copy()
    return CreaseFoldResult(
        model=model, report=report, creases=creases, hybrid=HybridInfo(**hybrid),
    )
