"""Hexagon folds: :func:`origamicad.fold_creases` with the hexagon's conditions.

Every crease of a hexagon pattern folds to one dihedral angle. The valley
triangles stay level at one height and the mountain triangles level above
them. :func:`fold` folds with :func:`origamicad.fold_creases`, which keeps
panels rigid and flat and holds one panel in place, and adds these
conditions through its ``add_constraints``. It uses the public core API
only, as any pattern family can.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np

from ..._validation import finite
from ...core.folding import HybridInfo, fold_creases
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


def _corner_ids(model: Cadder, surface_id: str) -> list[str]:
    """A panel's corners, in order."""
    return list(model.surfaces[surface_id]["vertices"])


def _wrap(angle: float) -> float:
    """``angle`` wrapped to [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _lies_flat(model: Cadder) -> bool:
    """Whether all points have one height, to 1e-9 of the pattern's width."""
    xyz = model.coordinates
    if not len(xyz):
        return True
    return float(np.ptp(xyz[:, 2])) <= 1e-9 * float(np.ptp(xyz[:, :2], axis=0).max())


def _fold_angle(final_dihedral, unit: str) -> float:
    """``final_dihedral`` in radians, strictly between 0 and pi."""
    angle = finite("final_dihedral", final_dihedral)
    theta = float(np.deg2rad(angle)) if unit == "deg" else angle
    if not 0.0 < theta < np.pi:
        raise ValueError("final_dihedral must be between 0 and 180 degrees.")
    return theta


def _fixed_triangle(structure: HexagonStructure, requested: Optional[str]) -> str:
    """The triangle that holds the frame: the requested one, or the first valley triangle."""
    triangle_kinds = structure.triangle_kinds
    valley = [sid for sid, kind in triangle_kinds.items() if kind == "valley"]
    fixed = requested or (valley[0] if valley else next(iter(triangle_kinds)))
    if fixed not in triangle_kinds:
        raise ValueError(f"Fixed surface '{fixed}' is not a triangle.")
    if valley and triangle_kinds[fixed] != "valley":
        raise ValueError(
            f"Fixed surface '{fixed}' is {triangle_kinds[fixed]}, but valley panels "
            "are pinned to valley_z. Choose a valley triangle such as "
            f"'{valley[0]}'."
        )
    return fixed


def _check_labels(model: Cadder, created) -> None:
    """Refuse a folded model whose new crease constraints find creases reversed.

    ``created`` are crease constraints this fold made on the model, which
    measure their creases from the flat pattern. On a folded model, a crease
    folded to the other side than its mountain/valley label means a mirror
    image, which cannot be folded on.
    """
    if not created or _lies_flat(model):
        return
    reversed_creases = 0
    for cid in created:
        data = model.constraints[cid].data
        angle = model.signed_dihedral_angle(
            data["edge_start"], data["edge_end"], data["point_left"], data["point_right"],
        )
        if data["sign"] * _wrap(angle - data["initial_angle"]) < -1e-6:
            reversed_creases += 1
    if reversed_creases:
        raise ValueError(
            "This folded model has creases folded against their "
            f"mountain/valley labels ({reversed_creases} of {len(created)}), "
            "as in a mirrored model, so it cannot be folded on. Fold the flat "
            "pattern instead."
        )


def _add_hexagon_conditions(
    model: Cadder,
    structure: HexagonStructure,
    valley_z: float,
    created=(),
) -> None:
    """Add, or retarget on a folded model, the hexagon's own constraints.

    Valley triangles sit at ``valley_z``, and mountain triangles stay level.
    A height constraint the caller added under a ``valley_z_<triangle>`` ID
    keeps its own value. ``created`` are the crease constraints the fold
    has just made; see :func:`_check_labels`.
    """
    _check_labels(model, created)
    for triangle, kind in structure.triangle_kinds.items():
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
                continue
        if f"horizontal_{triangle}" not in model.constraints:
            model.add_horizontal_surface_constraint(triangle)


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
        for pid in _corner_ids(model, surface_id):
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
        corners = [model.point_array(pid) for pid in _corner_ids(model, surface_id)]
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
        actual_increment = _wrap(current_angle - data["initial_angle"])
        target_increment = data["target_increment"]
        residual = _wrap(actual_increment - target_increment)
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
    kind. It is :func:`origamicad.fold_creases` with every crease at
    ``final_dihedral``, each with its constraint ``crease_<line ID>``;
    panels are rigid and flat (see :meth:`Cadder.add_panel_flatness_constraints`),
    a hard constraint that any compromise keeps (see :meth:`Cadder.solve`);
    the fixed triangle, by default the first valley triangle, holds the
    frame. The hexagon adds its own conditions: valley triangles sit at
    ``valley_z`` and mountain triangles stay level.
    ``print_metadata_summary`` prints the structure.

    The fold uses the hybrid tangent/nonlinear steps of ``fold_creases``.
    ``steps`` is a nonnegative integer, defaulting to 3. Positive values
    take ``steps`` equal tangent increments from the angle the model is at,
    180 degrees when flat, to ``final_dihedral``, then refine with the
    nonlinear solver. No nonlinear starting-pose solve is performed.
    ``steps=0`` solves directly at the final angle from a height guess. If
    tangent prediction fails, the endpoint solve falls back to that guess.

    A folded model can be folded again: ``fold(result.model, 120.0)``. Its
    constraints are retargeted instead of being added a second time, and
    the tangent steps start from the angles that model is folded to.
    Starting coordinates that do not keep the panels rigid skip prediction,
    and ``result.hybrid.fallback_reason`` says so. A folded model without
    these constraints, such as one loaded from a 3D JSON file (constraints
    are not saved), folds again the same way: its creases are measured from
    its ``flat_points``. A folded model without flat coordinates, or with
    creases folded against their mountain/valley labels, as in a mirrored
    model, raises ValueError.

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
    this formula. ``X0``, when given, supplies the starting coordinates of
    the tangent steps, and of the solve without them, instead of the
    model's current coordinates and the height guess.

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
    theta = _fold_angle(final_dihedral, unit)
    structure = hexagon_structure(model)
    fixed = _fixed_triangle(structure, fixed_triangle_surface_id)
    if print_metadata_summary:
        _print_structure_summary(structure)
    creases = list(structure.creases)
    constraint_info = ConstraintInfo(
        fixed_triangle=fixed,
        num_dihedral_constraints=len(creases),
        dihedral_constraint_ids=tuple(f"crease_{line_id}" for line_id in creases),
    )
    if print_constraint_info:
        print(constraint_info)
    existing = set(model.constraints)

    def hexagon_conditions(folding: Cadder) -> None:
        created = [cid for cid in constraint_info.dihedral_constraint_ids if cid not in existing]
        _add_hexagon_conditions(folding, structure, valley_z, created)

    def height_guess(folding: Cadder) -> np.ndarray:
        height = mountain_height
        if height is None:
            height = _automatic_mountain_height(
                folding, structure, theta, valley_height=valley_height,
            )
        return _initial_guess(
            folding, structure, mountain_height=height, valley_height=valley_height,
        )

    result = fold_creases(
        model, {line_id: theta for line_id in creases}, unit="rad",
        fixed_panel=fixed, add_constraints=hexagon_conditions,
        steps=steps, X0=X0, guess=None if X0 is not None else height_guess,
        tol=tol, max_nfev=max_nfev, x_scale=x_scale, linear_solver=linear_solver,
    )
    folded, report = result.model, result.report

    if verbose:
        print(
            f"[fold] target_dihedral={final_dihedral:.3f} {unit}, "
            f"max_residual={report.max_abs_residual:.3e}, "
            f"success={report.success}"
        )
    if print_solve_report:
        folded.print_solve_report(report)
    if print_dihedral_status:
        _print_dihedral_status(folded, max_items=dihedral_status_max_items, unit=unit)
    if (verbose or print_residual_warning) and report.max_abs_residual > residual_warning_tol:
        print("WARNING: constraints are not sufficiently satisfied.")

    return FoldResult(
        model=folded, report=report, constraint_info=constraint_info, hybrid=result.hybrid,
    )
