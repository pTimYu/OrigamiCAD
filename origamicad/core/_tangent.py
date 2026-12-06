"""Sparse first-order dihedral prediction for hybrid kinematics solves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Literal

import numpy as np
from scipy.sparse.linalg import lsmr

from .._validation import finite, integer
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
    angles_rad: Iterable[float],
    *,
    X0: np.ndarray | None = None,
    constraint_ids: Iterable[str] | None = None,
    linear_tol: float = 1e-10,
    maxiter: int = 5000,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    linear_solver: Literal["direct", "lsmr"] = "direct",
) -> TangentPrediction:
    """Predict coordinates along absolute unsigned dihedral angles in radians.

    ``angles_rad`` is either one sequence of angles that every driven crease
    follows, or a two-dimensional array with one row per step and one column
    per driven crease, in the order of ``constraint_ids`` (in model order
    when that is omitted). The first row describes ``X0`` (or the model
    coordinates when omitted) and configured targets. Each driven constraint
    must use ``sign * (pi - theta)`` as its signed-increment target.
    ``constraint_ids`` selects the driven signed constraints; when omitted
    all signed-increment constraints are driven. Other constraint targets
    remain fixed. The caller supplies a feasible starting state and performs
    final nonlinear refinement. A first angle may equal pi for an exactly
    flat crease; all later angles must remain strictly below pi.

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
    the last completed step. Invalid arguments raise ValueError. A final
    nonlinear solve is still needed to assess endpoint geometric feasibility.
    """
    try:
        angles = np.asarray(list(angles_rad), dtype=float)
        x = np.array(model.coordinate_vector if X0 is None else X0, dtype=float)
        fixed_scale = None
        if not isinstance(x_scale, str):
            fixed_scale = np.broadcast_to(np.asarray(x_scale, dtype=float), x.shape)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "angles_rad and X0 must be numeric vectors, and x_scale a scalar "
            "or one scale per coordinate."
        ) from error
    if (angles.ndim not in (1, 2) or angles.size == 0 or not np.all(np.isfinite(angles))
            or not np.all((0 < angles[0]) & (angles[0] <= np.pi))
            or np.any((angles[1:] <= 0) | (angles[1:] >= np.pi))):
        raise ValueError(
            "angles_rad must hold finite positive angles, starting with the "
            "current ones; only those first angles may equal pi."
        )
    if linear_solver not in ("direct", "lsmr"):
        raise ValueError("linear_solver must be 'direct' or 'lsmr'.")
    tolerance = finite("linear_tol", linear_tol, positive=True)
    maxiter = integer("maxiter", maxiter, minimum=1)
    if x.ndim != 1 or x.size == 0 or x.size != model.num_variables:
        raise ValueError(f"X0 must be a one-dimensional vector of size {model.num_variables}.")
    if X0 is not None and not np.all(np.isfinite(x)):
        raise ValueError("X0 must contain only finite values.")
    if fixed_scale is None and x_scale != "jac":
        raise ValueError("x_scale must be 'jac' or finite positive coordinate scales.")
    if fixed_scale is not None and not (
        np.all(np.isfinite(fixed_scale)) and np.all(fixed_scale > 0)
    ):
        raise ValueError("x_scale must contain finite positive values.")

    signed_ids = [
        key for key, constraint in model.constraints.items()
        if constraint.kind == "dihedral_signed_increment"
    ]
    if constraint_ids is None:
        selected_ids = set(signed_ids)
    else:
        requested_ids = [constraint_ids] if isinstance(constraint_ids, (str, bytes)) else list(constraint_ids)
        selected_ids = set(requested_ids)
        if (isinstance(constraint_ids, (str, bytes))
                or len(selected_ids) != len(requested_ids)
                or not selected_ids <= set(signed_ids)):
            raise ValueError(
                "constraint_ids must be distinct IDs of existing signed-increment "
                "dihedral constraints."
            )
    driven_positions = np.asarray([
        index for index, key in enumerate(signed_ids) if key in selected_ids
    ], dtype=int)
    driven = [model.constraints[key] for key in signed_ids if key in selected_ids]
    if not driven:
        raise ValueError("The model must contain signed-increment dihedral constraints.")
    if angles.ndim == 1:
        angles = np.repeat(angles[:, None], len(driven), axis=1)
    elif angles.shape[1] != len(driven):
        raise ValueError(
            f"angles_rad has {angles.shape[1]} columns, but {len(driven)} creases are driven."
        )
    elif constraint_ids is not None:
        # Columns follow constraint_ids; the driven list follows the model.
        column = {key: index for index, key in enumerate(requested_ids)}
        angles = angles[:, [column[key] for key in signed_ids if key in selected_ids]]
    signs = np.asarray([constraint.data["sign"] for constraint in driven], dtype=float)
    if not np.all(np.isin(signs, [-1.0, 1.0])):
        raise ValueError("Each driven dihedral sign must be -1 or +1.")
    targets = np.asarray([constraint.data["target_increment"] for constraint in driven], dtype=float)
    if not np.allclose(targets, signs * (np.pi - angles[0]), rtol=0, atol=1e-10):
        raise ValueError("Model dihedral targets must be configured at angles_rad[0].")
    if not np.all(np.isfinite(x)):
        return TangentPrediction(x, 0, 0, "The starting coordinates contain nonfinite values.")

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
                        scaled_jacobian, rhs, atol=tolerance, btol=tolerance,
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
