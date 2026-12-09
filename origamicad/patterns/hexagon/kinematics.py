"""Hexagon folds: the core's crease constraints with the hexagon's conditions.

Every crease of a hexagon pattern folds to one dihedral angle. The valley
triangles stay level at one height and the mountain triangles level above
them. :func:`fold` adds these conditions to the constraints that
:func:`origamicad.fold_creases` uses: rigid panels, one dihedral constraint
per crease, and a frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np

from ...core._evaluation import CompiledConstraints
from ...core._tangent import predict_dihedral_tangent
from ...core.folding import (
    HybridInfo,
    _current_dihedrals,
    _dihedral_rad,
    _set_frame,
    _working_copy,
)
from .structure import HexagonStructure, hexagon_structure

if TYPE_CHECKING:
    from ...core.cadder import Cadder, SolveReport


@dataclass(frozen=True)
class ConstraintInfo:
    """The hexagon constraints set up for a fold."""

    fixed_triangle: str
    num_dihedral_constraints: int
    dihedral_constraint_ids: tuple[str, ...]


@dataclass(frozen=True)
class FoldResult:
    """Folded model and solver diagnostics."""

    model: Cadder
    report: SolveReport
    constraint_info: ConstraintInfo
    hybrid: HybridInfo


def _add_hexagon_constraints(
    model: Cadder,
    structure: HexagonStructure,
    fold_amount: float,
    fixed_triangle: Optional[str],
    valley_z: float,
) -> ConstraintInfo:
    """Add, or retarget on a folded model, the constraints of a hexagon fold.

    Panels are rigid, every crease folds by ``fold_amount`` from flat, the
    fixed triangle holds the frame, valley triangles sit at ``valley_z``,
    and mountain triangles stay level. A height constraint the caller added
    under a ``valley_z_<triangle>`` ID keeps its own value.
    """
    triangle_kinds = structure.triangle_kinds
    valley = [sid for sid, kind in triangle_kinds.items() if kind == "valley"]
    fixed = fixed_triangle or (valley[0] if valley else next(iter(triangle_kinds)))
    if fixed not in triangle_kinds:
        raise ValueError(f"Fixed surface '{fixed}' is not a triangle.")
    if valley and triangle_kinds[fixed] != "valley":
        raise ValueError(
            f"Fixed surface '{fixed}' is {triangle_kinds[fixed]}, but valley panels "
            "are pinned to valley_z. Choose a valley triangle such as "
            f"'{valley[0]}'."
        )

    model.add_panel_rigidity_constraints_from_surfaces()
    model.add_panel_flatness_constraints()
    existing = set(model.constraints)
    creases = model.add_crease_constraints()
    created = [cid for cid in creases.values() if cid not in existing]
    if created and not model._is_flat():
        angles = _current_dihedrals(model, created, model.coordinate_vector)
        reversed_creases = int(np.count_nonzero(angles > np.pi + 1e-6))
        if reversed_creases:
            raise ValueError(
                "This folded model has creases folded against their "
                f"mountain/valley labels ({reversed_creases} of {len(created)}), "
                "as in a mirrored model, so it cannot be folded on. Fold the flat "
                "pattern instead."
            )
    for cid in creases.values():
        data = model.constraints[cid].data
        data["target_increment"] = float(data["sign"] * fold_amount)
    _set_frame(model, fixed)

    pinned_points = set()
    for triangle, kind in triangle_kinds.items():
        if kind == "valley":
            constraint_id = f"valley_z_{triangle}"
            constraint = model.constraints.get(constraint_id)
            if constraint is None:
                model.add_surface_z_value_constraint(
                    triangle, z_value=valley_z, constraint_id=constraint_id,
                )
                constraint = model.constraints[constraint_id]
                constraint.data["from_valley_z"] = True
            elif constraint.data.get("from_valley_z"):
                # Repeated setup: follow a changed valley_z. A height
                # constraint the caller added under this ID is theirs
                # and keeps its own value.
                constraint.data["z_value"] = float(valley_z)
            if (constraint.kind == "surface_z_value"
                    and constraint.data["surface"] == triangle):
                # Equal absolute vertex heights already imply every
                # horizontal-surface equation for this triangle.
                pinned_points.update(model._surface_vertices(triangle))
                continue
        if f"horizontal_{triangle}" not in model.constraints:
            model.add_horizontal_surface_constraint(triangle)

    for cid in [
        cid for cid, constraint in model.constraints.items()
        if constraint.kind == "fixed_coordinate" and "frame" in constraint.data
    ]:
        data = model.constraints[cid].data
        if data["axis"] == "z" and data["point"] in pinned_points:
            # The frame only removes rigid-body motion, and a pinned height
            # already does that for this coordinate. Keeping the frame's own
            # height as well would fight valley_z whenever the two differ.
            del model.constraints[cid]

    return ConstraintInfo(
        fixed_triangle=fixed,
        num_dihedral_constraints=len(creases),
        dihedral_constraint_ids=tuple(creases.values()),
    )


def _starting_fold_angle(model: Cadder, constraint_ids, coordinates: np.ndarray) -> Optional[float]:
    """Return the dihedral angle the creases share at ``coordinates``.

    A model that has never been folded is at pi. A model that an earlier
    solve already folded is at that solve's angle, which is where tangent
    prediction has to start. Return None when the creases disagree, because
    no single starting angle describes such a state.
    """
    constraints = [model.constraints[cid] for cid in constraint_ids]
    if not constraints:
        return float(np.pi)
    try:
        residual = CompiledConstraints(model, constraints).residual(coordinates)
    except ValueError:
        # Unusable coordinates are reported by the predictor itself.
        return float(np.pi)
    targets = np.array([c.data["target_increment"] for c in constraints])
    signs = np.array([c.data["sign"] for c in constraints], dtype=float)
    increments = (residual + targets + np.pi) % (2.0 * np.pi) - np.pi
    angles = np.pi - signs * increments
    if float(np.ptp(angles)) > 1e-5:
        return None
    angle = float(np.mean(angles))
    if abs(angle - np.pi) <= 1e-9:
        return float(np.pi)
    return angle if 0.0 < angle < np.pi else None


def _initial_guess(
    model: Cadder,
    structure: HexagonStructure,
    mountain_height: float,
    valley_height: float = 0.0,
) -> np.ndarray:
    """The current x-y coordinates with every triangle at its kind's height."""
    X0 = model.coordinate_vector.copy()
    point_to_index = {pid: i for i, pid in enumerate(model.point_ids)}
    proposed_z = {}
    for surface_id, kind in structure.triangle_kinds.items():
        z_target = valley_height if kind == "valley" else mountain_height
        for pid in model._surface_vertices(surface_id):
            if pid in proposed_z and abs(proposed_z[pid] - z_target) > 1e-9:
                raise ValueError(
                    f"Point '{pid}' is shared by triangle panels that request "
                    f"different initial heights: {proposed_z[pid]} and "
                    f"{z_target}."
                )
            proposed_z[pid] = z_target
    for pid, z in proposed_z.items():
        X0[3 * point_to_index[pid] + 2] = z
    return X0


def _automatic_mountain_height(
    model: Cadder,
    structure: HexagonStructure,
    dihedral_angle: float,
    valley_height: float = 0.0,
) -> float:
    """Return the initial mountain elevation from the hexagon geometry.

    For a hexagon with side length ``d`` and dihedral angle ``theta`` (in
    radians), the mountain-to-valley height is

        h = sqrt(3) / 2 * d * sin(theta).

    ``d`` is the side of the triangles, which are all equilateral, so
    callers do not need to repeat the pattern's ``l`` parameter.
    """
    side_lengths = []
    for surface_id in structure.triangle_kinds:
        corners = [model.point_array(pid) for pid in model._surface_vertices(surface_id)]
        side_lengths.extend(
            float(np.linalg.norm(corners[(index + 1) % 3] - corners[index]))
            for index in range(3)
        )
    side_length = float(np.mean(side_lengths))
    length_tolerance = 1e-6 * max(1.0, side_length)
    if not np.isfinite(side_length) or side_length <= length_tolerance:
        raise ValueError("The measured hexagon side length must be positive.")
    if max(abs(length - side_length) for length in side_lengths) > length_tolerance:
        raise ValueError(
            "The hexagon triangles have different side lengths; one value of d "
            "cannot be used in the automatic height formula."
        )
    return float(valley_height) + float(
        np.sqrt(3.0) / 2.0 * side_length * np.sin(dihedral_angle)
    )


def _print_structure_summary(structure: HexagonStructure) -> None:
    kinds = list(structure.triangle_kinds.values())
    print("Hexagon structure")
    print("-----------------")
    print(f"Valley triangles:    {kinds.count('valley')}")
    print(f"Mountain triangles:  {kinds.count('mountain')}")
    print(f"Creases:             {len(structure.creases)}")


def _print_dihedral_status(
    model: Cadder,
    max_items: int = 20,
    unit: Literal["rad", "deg"] = "deg",
) -> None:
    rows = []
    for cid, constraint in model.constraints.items():
        if constraint.kind != "dihedral_signed_increment":
            continue
        data = constraint.data
        current_angle = model.signed_dihedral_angle(
            data["edge_start"], data["edge_end"],
            data["point_left"], data["point_right"],
        )
        actual_increment = model._wrap_to_pi(current_angle - data["initial_angle"])
        target_increment = data["target_increment"]
        residual = model._wrap_to_pi(actual_increment - target_increment)
        values = (
            abs(current_angle),
            np.pi - abs(target_increment),
            actual_increment,
            residual,
        )
        if unit == "deg":
            values = tuple(np.rad2deg(v) for v in values)
        rows.append((abs(residual), cid, data.get("crease_kind"), *values))

    rows.sort(reverse=True, key=lambda row: row[0])
    print("Dihedral status")
    print("----------------")
    print(
        f"{'constraint':45s} {'kind':10s} "
        f"{'dihedral':>12s} {'target':>12s} "
        f"{'signed fold':>12s} {'error':>12s}"
    )
    for _, cid, kind, dihedral, target, fold_angle, residual in rows[:max_items]:
        print(
            f"{cid:45s} {str(kind):10s} "
            f"{dihedral:12.4f} {target:12.4f} "
            f"{fold_angle:12.4f} {residual:12.4f}"
        )


def fold(
    model: Cadder,
    final_dihedral: float = 110.0,
    unit: Literal["rad", "deg"] = "deg",
    fixed_triangle_surface_id: Optional[str] = None,
    valley_z: float = 0.0,
    mountain_height: Optional[float] = None,
    valley_height: float = 0.0,
    X0: Optional[np.ndarray] = None,
    max_nfev: Optional[int] = 5000,
    tol: float = 1e-10,
    residual_warning_tol: float = 1e-5,
    verbose: bool = False,
    print_metadata_summary: bool = False,
    print_constraint_info: bool = False,
    print_solve_report: bool = False,
    print_dihedral_status: bool = False,
    print_residual_warning: bool = False,
    dihedral_status_max_items: int = 20,
    x_scale: float | np.ndarray | Literal["jac"] = "jac",
    steps: int = 3,
    linear_solver: Literal["direct", "lsmr"] = "direct",
) -> FoldResult:
    """Fold a hexagon model to ``final_dihedral`` and return the folded model.

    ``model`` itself is not changed. ``result.model`` is a new model with
    the folded coordinates and the hexagon constraints; it shares the
    unchanged topology (lines, surfaces, holes, attrs) with ``model``, so
    treat that topology as read-only, or work on ``model.copy()``.
    ``result.report``, ``result.constraint_info``, and ``result.hybrid``
    describe the solve.

    The fold reads the hexagon structure from the geometry: every crease
    joins a triangle and a parallelogram, and a triangle's creases give its
    kind. Every crease gets the constraint ``crease_<line ID>`` of
    :meth:`Cadder.add_crease_constraints`, all at one angle; panels are
    rigid and flat (see :meth:`Cadder.add_panel_flatness_constraints`), a
    hard constraint that any compromise keeps (see :meth:`Cadder.solve`);
    the fixed triangle, by default the first valley triangle, holds the
    frame; valley triangles sit at ``valley_z`` and mountain triangles stay
    level. ``print_metadata_summary`` prints the structure.

    The fold uses hybrid tangent/nonlinear steps. ``steps`` is a nonnegative
    integer, defaulting to 3. Positive values take ``steps`` equal tangent
    increments from the angle the model is at, 180 degrees when flat, to
    ``final_dihedral``, then refine with the nonlinear solver. No nonlinear
    starting-pose solve is performed. ``steps=0`` solves directly at the
    final angle from a height guess. If tangent prediction fails, the
    endpoint solve falls back to that guess.

    A folded model can be folded again: ``fold(result.model, 120.0)``. Its
    constraints are retargeted instead of being added a second time, and
    the tangent steps start from the angle that model is folded to. If the
    creases of the starting coordinates are not at one common angle,
    prediction is skipped and ``result.hybrid.fallback_reason`` says so. A
    folded model without these constraints, such as one loaded from a 3D
    JSON file (constraints are not saved), folds again the same way: its
    creases are measured from its ``flat_points``. A folded model without
    flat coordinates, or with creases folded against their mountain/valley
    labels, as in a mirrored model, raises ValueError.

    ``valley_z`` is the height the valley panels are pinned to. It need not
    match the pattern's current height, and folding again with a different
    value moves the panels there.

    Holes move with their panels and add no solver variables.

    Rank and mobility are not calculated. Their SolveReport fields are -1
    (not computed). Use :func:`origamicad.analyze_kinematics` separately to
    evaluate them at the folded configuration; that diagnostic does not
    perform another solve.

    ``linear_solver="direct"`` (the default) uses sparse direct
    factorizations for both the tangent steps and the refinement. ``"lsmr"``
    uses the iterative LSMR solver for both, with ``atol=btol=1e-10`` and
    ``maxiter=5000``, inside SciPy's trust-region solver for the refinement.
    ``tol`` is the outer stopping tolerance of either. For ``steps=0``, the
    automatic initial guess keeps the pattern's x-y coordinates and sets
    triangle heights using
    ``valley_height + sqrt(3) / 2 * d * sin(final_dihedral)`` for mountain
    height. ``d`` is the triangles' side, measured from the pattern, and
    ``unit`` applies to ``final_dihedral``. ``mountain_height`` overrides
    this formula. For positive steps, ``X0`` supplies the starting
    coordinates when provided; otherwise the model's current coordinates are
    used.

    ``max_nfev`` (default 5000) is the evaluation budget for final refinement.
    ``result.hybrid`` records requested/completed tangent steps, refinement
    evaluations, tangent LSMR iterations (zero with the direct solver), and
    any fallback reason. Tangent steps do not consume ``max_nfev``.

    ``x_scale`` defaults to ``"jac"`` to scale variables by inverse Jacobian
    column norms. Use ``1.0`` to disable scaling, or positive per-coordinate
    scales in coordinate-vector order. The same scaling applies to tangent
    prediction. Scaling does not change the residual equations or their
    weights.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer.")
    if max_nfev is not None and (
        isinstance(max_nfev, bool) or not isinstance(max_nfev, Integral) or max_nfev < 1
    ):
        raise ValueError("max_nfev must be a positive integer or None.")
    if unit not in ("deg", "rad"):
        raise ValueError("unit must be 'rad' or 'deg'.")
    theta = _dihedral_rad(final_dihedral, unit, "final_dihedral")
    model = _working_copy(model)
    structure = hexagon_structure(model)

    if print_metadata_summary:
        _print_structure_summary(structure)
    constraint_info = _add_hexagon_constraints(
        model, structure, np.pi - theta, fixed_triangle_surface_id, valley_z,
    )
    if print_constraint_info:
        print(constraint_info)

    hybrid = {
        "requested_steps": int(steps), "completed_steps": 0,
        "refinement_nfev": 0, "linear_iterations": 0, "fallback_reason": None,
    }
    guess = None
    if steps:
        driven_ids = constraint_info.dihedral_constraint_ids
        final_targets = {
            cid: model.constraints[cid].data["target_increment"] for cid in driven_ids
        }
        start_coordinates = (
            np.asarray(X0, dtype=float).copy()
            if X0 is not None else model.coordinate_vector.copy()
        )
        # pi for a flat model; the previous angle when re-solving a model
        # that is already folded.
        start_theta = _starting_fold_angle(model, driven_ids, start_coordinates)
    if steps and start_theta is None:
        hybrid["fallback_reason"] = (
            "The starting coordinates are not at one uniform dihedral "
            "angle, so tangent prediction was skipped."
        )
    elif steps:
        try:
            for cid in driven_ids:
                data = model.constraints[cid].data
                data["target_increment"] = float(data["sign"] * (np.pi - start_theta))
            # Every crease of a hexagon fold follows the same angles.
            schedule = np.linspace(start_theta, theta, int(steps) + 1)
            prediction = predict_dihedral_tangent(
                model, np.repeat(schedule[:, None], len(driven_ids), axis=1),
                X0=start_coordinates, constraint_ids=driven_ids,
                linear_tol=1e-10, maxiter=5000, x_scale=x_scale,
                linear_solver=linear_solver,
            )
            hybrid["completed_steps"] = prediction.completed_steps
            hybrid["linear_iterations"] = prediction.linear_iterations
            if prediction.success:
                guess = prediction.x
            else:
                hybrid["fallback_reason"] = prediction.failure_reason
        finally:
            # A failed predictor must never leave the public model
            # configured for an intermediate angle.
            for cid, target in final_targets.items():
                model.constraints[cid].data["target_increment"] = target

    if guess is None and X0 is not None:
        guess = np.asarray(X0, dtype=float).copy()
    elif guess is None:
        height = mountain_height
        if height is None:
            height = _automatic_mountain_height(
                model, structure, theta, valley_height=valley_height,
            )
        guess = _initial_guess(
            model, structure, mountain_height=height, valley_height=valley_height,
        )
    report = model.solve(
        X0=guess,
        update_model=True,
        max_nfev=max_nfev,
        tol=tol,
        compute_rank=False,
        x_scale=x_scale,
        linear_solver=linear_solver,
    )
    hybrid["refinement_nfev"] = report.nfev

    if verbose:
        print(
            f"[fold] target_dihedral={final_dihedral:.3f} {unit}, "
            f"max_residual={report.max_abs_residual:.3e}, "
            f"success={report.success}"
        )
    if print_solve_report:
        model.print_solve_report(report)
    if print_dihedral_status:
        _print_dihedral_status(model, max_items=dihedral_status_max_items, unit=unit)
    if (verbose or print_residual_warning) and report.max_abs_residual > residual_warning_tol:
        print("WARNING: constraints are not sufficiently satisfied.")

    return FoldResult(
        model=model, report=report, constraint_info=constraint_info,
        hybrid=HybridInfo(**hybrid),
    )
