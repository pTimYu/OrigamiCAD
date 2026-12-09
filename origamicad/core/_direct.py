"""Dogleg Gauss-Newton least squares using sparse direct linear solves,
and the solve that holds panel rigidity when constraints conflict."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import lsmr, splu

_MESSAGES = {
    0: "The maximum number of function evaluations is exceeded.",
    1: "`gtol` termination condition is satisfied.",
    2: "`ftol` termination condition is satisfied.",
    3: "`xtol` termination condition is satisfied.",
}
# Keeps the scaled normal matrix factorizable when the Jacobian has
# dependent or empty columns (unconstrained points, flat creases).
_REGULARIZATION = 1e-12


def solve_normal_equations(J_scaled, gradient: np.ndarray) -> np.ndarray | None:
    """Solve ``(J^T J + eps I) y = gradient`` with one sparse factorization.

    ``J_scaled`` should have columns of at most unit norm, so that the small
    regularization only decides directions the Jacobian leaves undetermined;
    there it selects the minimum-norm solution, as LSMR does. Return None if
    the factorization fails or the solution is not finite.
    """
    normal = (J_scaled.T @ J_scaled).tocsc()
    try:
        solution = splu(
            normal + _REGULARIZATION * identity(normal.shape[0], format="csc")
        ).solve(gradient)
    except (RuntimeError, ValueError):
        return None
    return solution if np.all(np.isfinite(solution)) else None


@dataclass
class DirectResult:
    """The fields of SciPy's ``OptimizeResult`` that :meth:`Cadder.solve` reads."""

    x: np.ndarray
    cost: float
    fun: np.ndarray
    jac: csr_matrix
    nfev: int
    status: int

    @property
    def success(self) -> bool:
        return self.status > 0

    @property
    def message(self) -> str:
        return _MESSAGES[self.status]


def solve_direct(
    residual: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], csr_matrix],
    x0: np.ndarray,
    *,
    tol: float,
    max_nfev: int | None,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    gtol: float | None = None,
) -> DirectResult | None:
    """Minimize ``0.5 * ||residual(x)||^2`` from ``x0``.

    Each iteration factorizes the scaled normal matrix once and takes a
    Powell dogleg step inside a trust region, so a good starting point
    converges at the Gauss-Newton rate without an inner iterative solve.
    ``tol`` is used for the same ``ftol`` and ``xtol`` tests as SciPy's
    trust-region solver, and for its ``gtol`` test unless ``gtol`` is
    given; ``x_scale`` has the same meaning.

    Return None when a factorization or step is not finite; the caller then
    falls back to the iterative solver from the same starting point.
    """
    x = np.array(x0, dtype=float)
    if max_nfev is None:
        max_nfev = 100 * x.size
    gtol = tol if gtol is None else gtol
    jac_scaling = isinstance(x_scale, str)
    if jac_scaling:
        if x_scale != "jac":
            raise ValueError("`x_scale` must be 'jac' or array_like with positive numbers.")
    else:
        scale = np.broadcast_to(np.asarray(x_scale, dtype=float), x.shape)
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("`x_scale` must be 'jac' or array_like with positive numbers.")

    f = residual(x)
    nfev = 1
    cost = 0.5 * float(f @ f)
    J = jacobian(x)
    column_norms = None
    radius = None
    status = 0

    while True:
        gradient = J.T @ f
        if float(np.max(np.abs(gradient), initial=0.0)) < gtol:
            status = 1
            break
        if nfev >= max_nfev:
            break

        if jac_scaling:
            norms = np.sqrt(np.asarray(J.multiply(J).sum(axis=0)).ravel())
            norms[norms == 0] = 1.0
            column_norms = norms if column_norms is None else np.maximum(column_norms, norms)
            scale = 1.0 / column_norms
        if radius is None:
            radius = float(np.linalg.norm(x / scale)) or 1.0

        # Work in scaled variables x = scale * y, where the trust region is round.
        J_scaled = J.multiply(scale).tocsc()
        g_scaled = scale * gradient
        newton = solve_normal_equations(J_scaled, -g_scaled)
        if newton is None:
            return None
        newton_norm = float(np.linalg.norm(newton))
        curvature = float(np.sum((J_scaled @ g_scaled) ** 2))
        cauchy = -(float(g_scaled @ g_scaled) / curvature) * g_scaled if curvature > 0 else 0.0 * g_scaled
        cauchy_norm = float(np.linalg.norm(cauchy))

        accepted = False
        while nfev < max_nfev:
            if newton_norm <= radius:
                step = newton
            elif cauchy_norm >= radius:
                step = (radius / cauchy_norm) * cauchy
            else:
                # Along the dogleg from the Cauchy point toward the Newton
                # point, stop where the path leaves the trust region.
                leg = newton - cauchy
                a, b = float(leg @ leg), float(cauchy @ leg)
                c = cauchy_norm**2 - radius**2
                step = cauchy + ((-b + np.sqrt(b * b - a * c)) / a) * leg
            step_norm = float(np.linalg.norm(step))
            x_new = x + scale * step
            try:
                f_new = residual(x_new)
                cost_new = 0.5 * float(f_new @ f_new)
            except ValueError:
                # Degenerate trial geometry: treat it as a failed step.
                f_new, cost_new = None, np.inf
            nfev += 1

            model_step = J_scaled @ step
            predicted = -(float(g_scaled @ step) + 0.5 * float(model_step @ model_step))
            actual = cost - cost_new
            ratio = actual / predicted if predicted > 0 else 0.0
            if ratio < 0.25:
                radius = 0.25 * step_norm
            elif ratio > 0.75 and step_norm >= 0.95 * radius:
                radius *= 2.0

            if actual < tol * cost and ratio > 0.25:
                status = 2
            elif step_norm < tol * (tol + float(np.linalg.norm(x / scale))):
                status = 3
            if actual > 0:
                x, f, cost, accepted = x_new, f_new, cost_new, True
            if accepted or status:
                break

        if status or not accepted:
            break
        J = jacobian(x)

    return DirectResult(x=x, cost=cost, fun=f, jac=J, nfev=nfev, status=status)


def checked_x_scale(x_scale, size: int):
    """Return ``x_scale`` after checking it as the solvers take it.

    That is "jac", or finite positive scales: one for every coordinate, or
    one per coordinate of a vector of ``size``. Anything else raises
    ValueError.
    """
    if isinstance(x_scale, str):
        if x_scale != "jac":
            raise ValueError(f"x_scale must be 'jac' or finite positive scales; got {x_scale!r}.")
        return x_scale
    try:
        scale = np.asarray(x_scale, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"x_scale must be 'jac' or finite positive scales; got {x_scale!r}.") from None
    if scale.ndim > 1 or (scale.ndim == 1 and scale.size != size):
        raise ValueError(
            f"x_scale must be one scale, or {size} scales, one per coordinate; "
            f"got {scale.size}."
        )
    if not (np.all(np.isfinite(scale)) and np.all(scale > 0.0)):
        raise ValueError("x_scale must contain finite positive values.")
    return x_scale


def weigh_rows(matrix: csr_matrix, weights: np.ndarray) -> csr_matrix:
    """Multiply each row of a CSR matrix by its weight, in place."""
    matrix.data *= np.repeat(weights, np.diff(matrix.indptr))
    return matrix


def solve_holding_rigid(
    minimize: Callable,
    residual: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], csr_matrix],
    x0: np.ndarray,
    rigid: np.ndarray,
    *,
    weight: float,
    tol: float,
    max_nfev: int | None,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    rounds: int = 5,
):
    """Least squares of all rows, holding the rows marked ``rigid`` if need be.

    ``minimize(fun, jac, x, max_nfev)`` is a least-squares solver that
    returns ``x``, ``fun``, ``nfev``, and ``success`` (SciPy's
    ``least_squares`` or :func:`solve_direct`). It first minimizes all rows
    alike. When that ends normally but leaves a rigid row off by more than
    ``tol``, the rows cannot all hold, and the compromise is sought again
    among the configurations where the rigid rows vanish. Each round then
    minimizes ``|f_other|^2 + |weight * f_rigid + shift|^2``: the rigid rows
    weigh more, and ``shift`` holds their multipliers over ``weight``.
    After a round that leaves them off by ``f_rigid``, the shift grows by
    ``weight * f_rigid`` (the method of multipliers). Rounds go on while the
    largest rigid residual is above ``tol`` and keeps falling tenfold; where
    the rigid rows are well conditioned they end at the compromise itself.
    :func:`hold_rigid` then removes what is left. Residual evaluations stay
    within ``max_nfev``.

    Return the coordinates, the residual evaluations, and the result of the
    last solve, whose ``success`` and ``message`` describe the solve.
    """
    result = minimize(residual, jacobian, x0, max_nfev)
    x, nfev = result.x, int(result.nfev)
    if (not result.success or not rigid.any()
            or float(np.max(np.abs(result.fun[rigid]))) <= tol):
        return x, nfev, result

    weights = np.where(rigid, weight, 1.0)
    shift = np.zeros(rigid.size)

    def weighted(X):
        return weights * residual(X) + shift

    def weighted_jacobian(X):
        return weigh_rows(jacobian(X), weights)

    f_rigid = result.fun[rigid]
    worst = np.inf
    for _ in range(rounds):
        budget = None if max_nfev is None else max_nfev - nfev
        if budget is not None and budget < 1:
            break
        result = minimize(weighted, weighted_jacobian, x, budget)
        x, nfev = result.x, nfev + int(result.nfev)
        f_rigid = (result.fun[rigid] - shift[rigid]) / weight
        largest = float(np.max(np.abs(f_rigid)))
        if largest <= tol or not largest < 0.1 * worst:
            break
        worst = largest
        shift[rigid] += weight * f_rigid
    x, projections = hold_rigid(
        residual, jacobian, x, rigid, target=tol, x_scale=x_scale, f_rigid=f_rigid,
        max_steps=20 if max_nfev is None else min(20, max_nfev - nfev),
    )
    return x, nfev + projections, result


def hold_rigid(
    residual: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], csr_matrix],
    x: np.ndarray,
    rigid: np.ndarray,
    *,
    target: float,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    f_rigid: np.ndarray | None = None,
    max_steps: int = 20,
) -> tuple[np.ndarray, int]:
    """Move ``x`` onto the configurations where the rows marked ``rigid`` vanish.

    Each Gauss-Newton step on the rigid rows alone is the smallest change,
    in scaled coordinates, that zeroes them to first order; the other rows
    play no part. ``f_rigid``, if given, is the rigid rows of
    ``residual(x)``. Steps go on while the largest rigid residual is above
    ``target``, up to ``max_steps``, and the best coordinates are kept.
    Return them and the number of residual evaluations.
    """
    nfev = 0
    if f_rigid is None:
        f_rigid, nfev = residual(x)[rigid], 1
    worst = float(np.max(np.abs(f_rigid)))
    best_x, best = x, worst
    setbacks = 0
    for _ in range(max(0, max_steps)):
        if best <= target or setbacks >= 2:
            break
        J = jacobian(x)[rigid]
        if isinstance(x_scale, str):
            norms = np.sqrt(np.asarray(J.multiply(J).sum(axis=0)).ravel())
            norms[norms == 0] = 1.0
            scale = 1.0 / norms
        else:
            scale = np.broadcast_to(np.asarray(x_scale, dtype=float), x.shape)
        J_scaled = J.multiply(scale).tocsc()
        step = solve_normal_equations(J_scaled, -(J_scaled.T @ f_rigid))
        if step is None:
            step = lsmr(J_scaled, -f_rigid, atol=1e-12, btol=1e-12, maxiter=5000)[0]
        x = x + scale * step
        try:
            f_rigid = residual(x)[rigid]
        except ValueError:
            break
        nfev += 1
        worst = float(np.max(np.abs(f_rigid)))
        if worst < best:
            best_x, best, setbacks = x, worst, 0
        else:
            setbacks += 1
    return best_x, nfev
