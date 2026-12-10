"""Sparse first-order dihedral prediction for hybrid kinematics solves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Literal

import numpy as np
from scipy.sparse.linalg import lsmr

from ._direct import solve_normal_equations
from .jacobian import JacobianBuilder

if TYPE_CHECKING:
    from .cadder import Cadder


@dataclass
class TangentPrediction:
    """Last completed Euler state and diagnostics for attempted linear solves.

    Success means that all linear solves terminated normally. Finite tangent
    steps still accumulate constraint drift, which the nonlinear solver must
    correct. ``linear_iterations`` counts LSMR iterations, including those of
    an attempted step that failed; direct solves do not iterate and add none.
    """

    x: np.ndarray
    completed_steps: int
    linear_iterations: int
    failure_reason: str | None

    @property
    def success(self) -> bool:
        return self.failure_reason is None


def predict_dihedral_tangent(
    model: Cadder,
    angles_rad: Iterable[Iterable[float]],
    *,
    X0: np.ndarray | None = None,
    constraint_ids: Iterable[str] | None = None,
    linear_tol: float = 1e-10,
    maxiter: int = 5000,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    linear_solver: Literal["direct", "lsmr"] = "direct",
) -> TangentPrediction:
    """Predict coordinates along absolute unsigned dihedral angles in radians.

    ``angles_rad`` has one row per step and one column per driven crease, in
    the order of ``constraint_ids``, so each crease follows its own angles.
    ``constraint_ids`` selects the driven signed-increment constraints; when
    omitted all of them are driven, in model order. Other constraint
    targets remain fixed. The first row describes ``X0`` (or the model
    coordinates when omitted) and the configured targets: each driven
    constraint must use ``sign * (pi - theta)`` as its target. A first
    angle may equal pi for an exactly flat crease; all later angles must
    remain strictly below pi. The caller, :func:`fold_creases`, checks the
    options and the angles, supplies a feasible starting state, and performs
    the final nonlinear refinement; a table of angles of the wrong shape
    raises ValueError here.

    Each forward Euler step solves ``J dx = b`` using the compiled analytic
    sparse Jacobian. Driven rows have ``b = -sign * dtheta``; all other rows
    are zero. There is no residual correction. Column scaling accepts positive
    scalar or per-coordinate scales. ``"jac"`` uses inverse column norms,
    retaining their running maxima as in SciPy's least-squares solver.

    ``linear_solver="direct"`` (the default) solves each step's least-squares
    problem by factorizing the sparse normal equations. ``"lsmr"`` uses the
    iterative LSMR solver with ``atol = btol = linear_tol`` and at most
    ``maxiter`` iterations per step; those two options apply only to it. A
    direct step whose factorization fails is retried with LSMR.

    Model coordinates are never changed. Signed targets in the model and the
    temporary compiled plan advance through completed steps. If a derivative
    or linear solve fails, the returned coordinates and targets correspond to
    the last completed step. A final nonlinear solve is still needed to
    assess endpoint geometric feasibility.
    """
    angles = np.asarray(list(angles_rad), dtype=float)
    x = np.array(model.coordinate_vector if X0 is None else X0, dtype=float)
    fixed_scale = None
    if not isinstance(x_scale, str):
        fixed_scale = np.broadcast_to(np.asarray(x_scale, dtype=float), x.shape)
    signed_ids = [
        key for key, constraint in model.constraints.items()
        if constraint.kind == "dihedral_signed_increment"
    ]
    driven_ids = signed_ids if constraint_ids is None else list(constraint_ids)
    if angles.ndim != 2 or angles.shape[1] != len(driven_ids):
        raise ValueError(
            f"angles_rad must have one row per step and one column per driven "
            f"crease, {len(driven_ids)}; got the shape {angles.shape}."
        )
    position = {key: index for index, key in enumerate(signed_ids)}
    driven_positions = np.array([position[key] for key in driven_ids], dtype=int)
    driven = [model.constraints[key] for key in driven_ids]
    signs = np.array([constraint.data["sign"] for constraint in driven], dtype=float)

    completed_steps = linear_iterations = 0
    failure_reason = None
    running_column_norms = None
    builder = JacobianBuilder(model)
    step = 0
    try:
        with builder.compiled(), np.errstate(over="raise", invalid="raise", divide="raise"):
            plan = builder._compiled
            group = plan.groups["dihedral_signed_increment"]
            rhs = np.zeros(plan.n_rows, dtype=float)
            for step, (theta, next_theta) in enumerate(zip(angles[:-1], angles[1:]), start=1):
                jacobian = builder.build(x, sparse=True)
                if not np.all(np.isfinite(jacobian.data)):
                    failure_reason = f"Step {step}: the Jacobian contains nonfinite values."
                    break
                if fixed_scale is None:
                    norms = np.sqrt(np.asarray(jacobian.power(2).sum(axis=0)).ravel())
                    if running_column_norms is None:
                        norms[norms == 0] = 1.0
                        running_column_norms = norms
                    else:
                        running_column_norms = np.maximum(running_column_norms, norms)
                    scale = 1.0 / running_column_norms
                else:
                    scale = fixed_scale
                scaled_jacobian = jacobian.multiply(scale).tocsr()
                rhs[group["rows"][driven_positions]] = -signs * (next_theta - theta)
                scaled_dx = None
                if linear_solver == "direct":
                    scaled_dx = solve_normal_equations(
                        scaled_jacobian, scaled_jacobian.T @ rhs,
                    )
                if scaled_dx is None:
                    scaled_dx, status, iterations, *_ = lsmr(
                        scaled_jacobian, rhs, atol=linear_tol, btol=linear_tol,
                        maxiter=maxiter,
                    )
                    linear_iterations += int(iterations)
                    if not np.all(np.isfinite(scaled_dx)):
                        failure_reason = f"Step {step}: LSMR returned a nonfinite displacement."
                        break
                    if status not in {0, 1, 2, 4, 5}:
                        description = {
                            3: "condition-number limit", 6: "machine-precision condition limit",
                            7: "iteration budget exhausted",
                        }.get(int(status), "unrecognized termination")
                        failure_reason = f"Step {step}: LSMR status {status} ({description})."
                        break
                dx = scale * scaled_dx
                next_x = x + dx
                if not np.all(np.isfinite(next_x)):
                    failure_reason = f"Step {step}: the coordinate update is nonfinite."
                    break
                next_targets = signs * (np.pi - next_theta)
                group["target"][driven_positions] = next_targets
                for constraint, target in zip(driven, next_targets):
                    constraint.data["target_increment"] = float(target)
                x = next_x
                completed_steps += 1
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        context = f"Step {step}" if step else "Predictor setup"
        failure_reason = f"{context}: {type(error).__name__}: {error}"

    return TangentPrediction(x, completed_steps, linear_iterations, failure_reason)
