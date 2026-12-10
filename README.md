# OrigamiCAD

OrigamiCAD is a small Python toolkit for drawing 2D origami crease patterns,
solving folded 3D kinematic configurations, projecting them back to 2D, and
exporting JSON, FOLD, OBJ, DXF, STL, or STEP files. Its kinematics are those of rigid
folding: panels do not stretch or bend, so behavior that needs deformation,
such as snap-through, is outside its scope.

**Contents**

- [Installation](#installation)
- [Quick start](#quick-start)
- [Examples](#examples)
- [Crease patterns](#crease-patterns)
- [Your own patterns](#your-own-patterns)
- [Laser-cut sheet layouts](#laser-cut-sheet-layouts)
- [Folding kinematics](#folding-kinematics)
- [Models and coordinates](#models-and-coordinates)
- [Cargo dimensions](#cargo-dimensions)
- [Panel clearance](#panel-clearance)
- [Layer stacks](#layer-stacks)
- [Drawing](#drawing)
- [Files](#files)
- [Hexagon structure](#hexagon-structure)
- [Jacobians](#jacobians)
- [Solver internals](#solver-internals)
- [Upgrading from 0.2](#upgrading-from-02)
- [Development](#development)
- [License](#license)

## Installation

OrigamiCAD needs Python 3.10 or newer and git. pip installs its dependencies
(NumPy, SciPy, Matplotlib, ezdxf, and Shapely) automatically.

### Install from GitHub

To use OrigamiCAD without changing its code, install it straight from GitHub:

```bash
python -m pip install "git+https://github.com/pTimYu/OrigamiCAD.git"
```

This installs the latest commit on `main`. To install a particular branch,
tag, or commit instead, append it after `@`:

```bash
python -m pip install "git+https://github.com/pTimYu/OrigamiCAD.git@<branch, tag, or commit>"
```

To update an existing installation, run the same command with
`--force-reinstall --no-deps` added; this reinstalls OrigamiCAD and leaves its
dependencies alone.

### Install for development

To work on the code, clone the repository and install it in editable mode, so
that code changes take effect without reinstalling:

```bash
git clone https://github.com/pTimYu/OrigamiCAD.git
cd OrigamiCAD
python -m pip install -e .
```

### Check the installation

```bash
python -c "import origamicad; print(origamicad.__version__)"
```

## Quick start

Build a hexagon packaging pattern and fold it to 135 degrees:

```python
from origamicad import Cadder
from origamicad.patterns.hexagon import fold, hex_rectangle

pattern = hex_rectangle()                  # a new 2D crease pattern
result = fold(Cadder.from_drawer(pattern), final_dihedral=135.0)
folded = result.model                      # a new, folded 3D model
print(result.report.success, folded.coordinates.shape)
```

As in NumPy, functions such as `hex_rectangle` and `fold` return new objects
and never change their arguments, while methods such as `pattern.add_point`
change the object they belong to. Results are objects with attributes, for
example `result.model` and `result.report`.

## Examples

The `examples/` folder holds runnable scripts. They import the installed
package, so install OrigamiCAD first (see [Installation](#installation)). Run
them from the project root, for example:

```bash
python -m examples.hexagon_example_2d
python -m examples.hexagon_example_3d
python -m examples.custom_hexagon_pattern
python -m examples.simple_hexagon_projection_dxf
```

The scripts write their files to `examples/output/`.

## STEP surface export

Use `model.save_step("folded.step")` or `model.save_cad("folded.step")` to
export a zero-thickness surface model. The STEP describes one shell per
connected sheet. Adjacent coplanar panels merge into one selectable face.
Fold edges and holes remain in the exported geometry. SolidWorks can import
one shell as multiple surface bodies. When it imports the complete sheet as
one body, select that body under **Surface Bodies** for **Up To Body**.
If the STEP opens as separate panels, select the panels in one **Knit Surface**
feature. Select the resulting sheet body for **Up To Body**.
The same sheet can terminate a **Cut-Extrude** through an existing blank.
Selecting a panel with **Up To Surface** uses that panel's face. Along the
extrusion direction, the full sketch profile must fit within the sheet's
projected footprint and clear any openings.

Use `separate_layer_parts=True` for Abaqus/CAE to export one part per stacked
layer, one per entry of `model.layers` (see [Layer stacks](#layer-stacks)), with
its individual panel faces. A positive `thickness` exports a separate solid for
each panel.

`model.save_stl(path, thickness=0.0)` writes a triangle mesh. Panels may be
concave, hole punches stay open, and with a positive `thickness` every panel is
a closed solid with walls around its holes.

### Single SolidWorks surface export

Export a folded model as one zero-thickness ACIS surface using OrigamiCAD's
existing Python dependencies:

```python
model.save_sat("folded.sat")  # or model.save_cad("folded.sat")
```

SAT export requires one connected open sheet of planar panels with
shared model edges. Open the file in SOLIDWORKS and select the sheet
under **Surface Bodies** for **Up To Body**. For **Up To Surface**,
select the imported surface feature in the feature tree to use the
complete folded surface.

## Crease patterns

`hex_rectangle()` and `hex_loops()` each return a new `TwoDDrawer`. Pass
`reverse=True` to exchange all mountain and valley crease labels, and `unit=`
to set the length unit of `l` (default `"mm"`).

### Concentric hexagonal loops

Make concentric hexagonal loops with an optional central cavity:

```python
from origamicad.patterns.hexagon import hex_loops

pattern = hex_loops(n=3, cavity_loops=1)
pattern.draw()
```

`cavity_loops` defaults to `0` and must satisfy `0 <= cavity_loops < n`.
For a three-loop structure, `0` keeps the full pattern, `1` opens the innermost
loop, and `2` leaves only the outer loop. Shared panels and strips projecting
into the cavity are removed, and exposed edges become cut boundaries. The
outer dimensions stay the same. The unit cells keep their original numbering
and reference only surviving geometry.

### Hole punches

Set `enable_hole_punch_outer` to a hole diameter to punch the outer side
parallelograms only, including when a cavity is present:

```python
pattern = hex_loops(n=3, cavity_loops=1, enable_hole_punch_outer=2.5)
```

The default `0.0` disables holes. The diameter uses the pattern's length units
and must be smaller than `sqrt(3) * l / 2`, the diameter of the circle
inscribed in the parallelogram, so the panel stays in one piece.
Interior panels and panels bordering only the cavity are left unpunched.

A hole is a circle that belongs to its panel.
`pattern.add_hole_punch(center, diameter, surface_id=...)` punches a panel of
any pattern and returns the panel's ID; without `surface_id`, the hole goes to
the panel it lies in. The circle must lie inside the panel and apart from the
panel's other holes. It may touch them, or the panel's edge, at single points,
unless a piece of the panel would fall out, as when a hole touches the edge
twice. Otherwise `add_hole_punch` raises `ValueError` naming the problem. To
cut a shape that is not a hole of one panel, draw it with side lines.

Each panel keeps its holes in its own frame, as `PanelHole(position,
diameter)` in `pattern.surfaces[id].holes`: the origin is the panel's first
corner and the first axis runs along its first edge. A hole therefore moves
with its panel through folding, stacking, and any other change of the panel's
corners, and it adds no points, lines, or folding degrees of freedom.
`pattern.holes()` and `model.holes()` list every hole where it is now, as
`Hole(surface, center, diameter)`. Files store each hole with its panel, at
the center where it is now. DXF files cut holes as `CIRCLE` entities, STEP
and SAT files give each one an inner boundary of 32 corners on its circle, and
both previews draw them. The readers, and STEP and SAT export, check that
every hole fits in its panel.

## Your own patterns

A pattern is a `TwoDDrawer`, and a pattern function is any function that
returns one. `hex_loops` and `hex_rectangle` are written that way, from public
pieces you can use as well:

- `add_hex_unit_cell(pattern, start_point, l=15, reverse=False)` adds one
  unit cell: a hexagonal void with six triangles and six parallelograms
  around it, and returns the IDs of those twelve panels. A cell that
  overlaps existing cells shares their points, lines, and panels. The cell
  is numbered after the cells whose IDs the pattern has, and nothing else is
  recorded: `fold` reads the pattern's structure from its lines and panels.
  The cell is added whole or not at all: if one of its creases conflicts
  with a crease of the pattern, `ValueError` is raised and the pattern is
  left as it was.
- `hex_lattice_point(a, b, l=15, origin=(0, 0))` is the start point of the
  cell at lattice position `(a, b)`: `origin + a * u + b * v` with
  `u = (2.5 l, -sqrt(3)/2 l)` and `v = (2 l, sqrt(3) l)`.

```python
from origamicad import Cadder, TwoDDrawer
from origamicad.patterns.hexagon import add_hex_unit_cell, fold, hex_lattice_point

def hex_strip(n=4, l=15.0, unit="mm"):
    """One row of unit cells."""
    pattern = TwoDDrawer(unit=unit)
    for k in range(n):
        add_hex_unit_cell(pattern, hex_lattice_point(k, 0, l), l=l)
    return pattern

folded = fold(Cadder.from_drawer(hex_strip(5)), final_dihedral=135.0).model
```

The cells `(0, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1), (-1, 0)`, in
that order, give exactly `hex_loops(n=2)`. Run
`python -m examples.custom_hexagon_pattern` for a complete script.

Patterns that are not made of hexagon cells use the drawing methods of
`TwoDDrawer` directly: `add_point`, `add_line`, `add_surface`, `add_triangle`,
`add_quadrilateral`, and `add_hole_punch`. Coordinates must be finite numbers.
A point added within `point_tol + rel_tol * max(|x|, |y|)` of an existing
point is that point (defaults `1e-9` and `1e-12`): `point_tol` is a distance
in the pattern's unit, and the `rel_tol` part grows with the distance from the
origin, as floating-point rounding does, so a pattern drawn far from the
origin merges the points it computes twice just as one at the origin does.
Repeated lines and panels merge as well. Two panels match when their corners
follow the same boundary, starting anywhere and traveling in either direction.
A panel must be a simple polygon:
`add_surface` raises `ValueError` for corners that are collinear, so that
the panel has no area, and for an outline that crosses or touches itself; a
straight corner, on the line between its neighbours, is fine. Panels are
joined only at the corners they share (see
[Any crease pattern](#any-crease-pattern)).
Lines that overlap are compared, except construction lines, which may
overlap anything. A line drawn again along the same stretch merges into the
existing line, even between other point IDs, and every line along that
stretch takes the combined kind: the higher one in the order construction,
side, rigid, crease, whichever was drawn first. A side line, the edge of one
panel, gives way to a line between panels, as where two panels meet. A rigid
line only marks the sheet, so it gives way to a crease: in a tessellation
where one cell's rigid line falls on another cell's crease, the crease stays.
A valley and a mountain line along one stretch raise `ValueError`
("Mountain/valley mismatch"), and lines that share only part of their length
raise `ValueError` as well ("Length mismatch"). Lines that
only meet at a point or cross are fine. A drawing call that raises leaves the
pattern as it was; `add_surface(..., auto_boundary=True)` with a refused edge,
for example, adds neither the panel nor any of its edges.

Data that belongs to a pattern family goes into `pattern.attrs`, a plain
dictionary like `pandas.DataFrame.attrs`. The core carries it unchanged
through `Cadder.from_drawer`, `to_2d_drawer`, `copy()`, and JSON files, where
it is the `attrs` entry. The hexagon family keeps nothing there, since its
lines and panels say all it needs. A JSON file holds JSON data: dictionaries with string
keys, lists, strings, numbers, booleans, and None. Tuples and NumPy arrays
are saved as lists and NumPy scalars as numbers; other values, and
dictionary keys that are not strings, raise `TypeError` naming the entry
when the pattern is saved or turned into a dictionary with `to_dict()`.

Three methods help a pattern function build and edit its pattern:

- `with pattern.batch():` groups drawing calls. Inside the block they find
  existing points, lines, and panels through indexes built once, so adding
  thousands costs about as much each as adding the first (a 40 × 40 sheet
  of quadrilaterals draws in 0.02 s instead of 2.6 s), and if the block
  raises, the pattern is left as it was before it, removals and moves
  included. Inside a block, change the pattern only through its methods.
- `pattern.remove_surfaces(ids)` cuts panels out. A crease or rigid line a
  removed panel shared with a panel that stays becomes a side line, the cut
  edge; lines and points nothing uses any more go, and holes go with their
  panels.
- `pattern.transform(rotation=0.0, center=(0, 0), offset=(0, 0),
  mirror=False)` moves the whole pattern rigidly; holes stay on their panels.

`hex_loops` and `hex_rectangle` use only these public methods, so a new
pattern family needs no change to the core: it adds its own module with its
own building blocks, and any pattern folds with `fold_creases` (see
[Any crease pattern](#any-crease-pattern)). The hexagon `fold` too uses only
public core functions: it adds the hexagon's own conditions to `fold_creases`.

## Laser-cut sheet layouts

Nest multiple pattern variants on one sheet and export a DXF. Supply sheet
dimensions, margins, and spacing in millimetres. This example uses a 558.8 mm
by 711.2 mm sheet with a 2 mm edge margin.

```python
from origamicad.io import SheetPattern, save_sheet_dxf
from origamicad.patterns.hexagon import hex_loops

plain = hex_loops(n=2, l=15)
punched = hex_loops(n=2, l=15, enable_hole_punch_outer=2.5)

layout = save_sheet_dxf(
    [SheetPattern("plain", plain), SheetPattern("punched", punched)],
    "mixed_pattern_sheet.dxf",
    width_mm=558.8,
    height_mm=711.2,
    margin_mm=2.0,
)
print(layout.counts, f"{layout.utilization:.1%} footprint coverage")
```

Use `quantity=4` on a `SheetPattern` to request four copies or `quantity=0`
to skip that pattern. Patterns with `quantity=None` take turns filling the
available space after the numbered requests. For a placement preview in code,
call `layout_sheet` with the same layout arguments and inspect
`layout.placements` and `layout.unplaced` before calling `layout.save_dxf(...)`.
Export requires all numbered requests to fit unless you pass `allow_partial=True`.

The layout searches actual outer cut contours at the permitted `rotations_deg`
and can flip individual copies face-down. A flipped copy is mirrored and its
mountain and valley creases are exchanged, so it folds into the same part with
the back of the stock facing up. Pass `allow_flip=False` to keep every copy
face-up. A flipped placement reports `flipped=True`. The search is heuristic,
and the reported footprint coverage includes reserved holes and cavities.
`spacing_mm` defaults to 0, so touching patterns can share a single cut.
Positive spacing keeps the contours apart. The millimetre DXF puts outlines
and hole cuts on `CUT_SIDE` and creases on `CREASE_MOUNTAIN` and `CREASE_VALLEY`.
Creases default to separate 2 mm line segments with 2 mm gaps between them.
Use `crease_style=("real dashed", dash_mm, gap_mm)` to set different lengths.
For creases 2 mm or shorter, choose a shorter dash length so a full dash fits
with clearance at both ends.
The sheet boundary is implicit. Use `include_creases=False` for a cut-only file.

Run `python -m examples.mixed_pattern_sheet_dxf` to write the example to
`examples/output/mixed_pattern_sheet.dxf`.

## Folding kinematics

`fold(model, final_dihedral)` folds a hexagon pattern, every crease to the one
angle `final_dihedral`, and returns a `FoldResult`. It is `fold_creases` (see
[Any crease pattern](#any-crease-pattern)) with every crease at that angle and
the hexagon's own conditions: valley triangles at `valley_z` and mountain
triangles level. `result.model` is a new,
folded model; `result.report`, `result.constraint_info`, and `result.hybrid`
describe the solve. The model passed in is not changed. The new model shares
the unchanged topology (lines, surfaces, holes, and the entries of `attrs`)
with it, so treat that topology as read-only, or work on `model.copy()`, an
independent copy. Each fold owns its coordinates and constraints, so a
pattern callback can retarget a constraint without changing the input model.
`fold` prints nothing unless you pass `verbose=True`.

### Any crease pattern

`fold_creases(model, dihedral)` folds any pattern, not only hexagons. A crease
is a valley or mountain line shared by two panels, and its dihedral angle is
the angle between those two panels, 180 degrees when flat. Panels are rigid
and flat, one panel (`fixed_panel`, by default the first) stays in place, as
does the first panel of every other piece that shares no point with it, and
every driven crease holds its angle, folding to the side its label gives. A
rigid line between two panels does not fold: it keeps the angle it has, flat
in a flat pattern. Nothing else is prescribed: panel heights follow from the
angles.

Panels are joined only at the corners they share. Where a corner of one
panel lies inside an edge of another, a T-junction, that panel needs the
corner too (a straight corner is fine), or the two are not joined there;
`fold_creases` refuses such a pattern with `ValueError` naming the corner
and the edge, and refuses two lines along one edge between two panels as
well. `model.add_crease_constraints()`, which `fold` uses too, makes these
checks. Naming a line that is not a crease between two panels raises
`ValueError` saying why: it is a side or rigid line, or an edge of one panel,
of none, or of three or more.

```python
from origamicad import Cadder, fold_creases

result = fold_creases(Cadder.from_drawer(pattern), {"l1": 120.0, "l5": 90.0})
print(result.creases, result.report.max_abs_residual)
```

`dihedral` maps the line IDs of the creases to drive to their angles, each its
own; the others turn freely, and their labels are then not enforced. The
angles must suit each other, as those of one rigid fold do, and they seldom
agree: for a Miura-ori vertex, for example, the two collinear creases fold by
equal and opposite amounts, and a Miura-ori sheet cannot fold every crease to
one angle. A pattern whose creases all fold to one angle, like the hexagon
patterns, says so in its own fold. Targets that cannot close
leave a least-squares compromise of the crease angles, in which panels stay
rigid and flat (see [Rigid panels](#rigid-panels)): `result.report.success`
only says that the optimizer stopped normally, and `result.report.feasible`
whether every constraint holds (see [Residuals](#residuals)). With `steps=3` (the default)
each crease moves linearly from its current angle to its target in three
first-order steps before a nonlinear solve refines the result.

Starting exactly flat is a branch point: driving some creases can leave the
others free to fold against their labels, as when one straight crease line of
a Miura-ori sheet folds alone, half its creases against their labels.
`result.against_labels` lists such creases. When a fold from flat that drives
some creases ends with any, `fold_creases` folds again with the free creases
nudged toward their labels in the first step and keeps the result with fewer;
for the Miura-ori sheet that is the Miura fold. Free creases that can fold
both ways stay wherever the fold leaves them.

`fold_creases` returns a `CreaseFoldResult` with `model`, `report`,
`creases` (line ID to constraint ID), and `hybrid`, and leaves its input
unchanged, like `fold`. Crease angles are measured from the flat state. A
folded model folds on from the angles it has: one that `fold_creases` or
`fold` returned keeps its crease constraints, and any other measures its
creases from `model.flat_points`, where its points lie in the flat pattern.
Models made with `Cadder.from_drawer` keep them, and so do the 3D JSON files
they are saved to; a folded model without them raises `ValueError`. For the
hexagon patterns, `fold_creases` with every valley and mountain line at 135
degrees gives the same shape as `fold(model, 135.0)`, without the
panel-height constraints. Both use the
same crease constraints, `crease_<line ID>`, so each folds on from a model
the other folded; `fold_creases` keeps the height constraints `fold` added.
`model.add_crease_constraints()` adds
the crease constraints alone, for use with `model.solve()`;
`model.add_rigid_line_constraints()` adds the constraints that keep rigid
lines from folding, and `model.add_panel_flatness_constraints()` those that
keep panels with four or more corners flat.

A pattern family's own fold builds on `fold_creases`, as the hexagon `fold`
does, with two arguments. `add_constraints` is a function that adds the
pattern's own conditions, such as the heights its panels keep, to the model
being folded: it is called after the panel and crease constraints are added
and before the frame is set, the frame leaves alone the coordinates those
conditions fix, and it may raise `ValueError` to refuse a model. `guess` is
where the solve starts when there are no tangent steps (`steps=0`) or they
fail: coordinates, or a function of the model being folded that returns
them, called only then; by default `X0`, else the current coordinates.

```python
def level_panels(model):
    for sid in level:
        if f"level_{sid}" not in model.constraints:  # kept when folding again
            model.add_surface_z_value_constraint(sid, 0.0, f"level_{sid}")

result = fold_creases(model, angles, add_constraints=level_panels)
```

### Hybrid solver

`fold`, like `fold_creases`, uses a hybrid algorithm by default: take
`steps=3` tangent steps from the flat 180-degree coordinates toward
`final_dihedral`, then refine the predicted coordinates with the nonlinear
solver. There is no nonlinear starting-pose solve. Set `steps` to any
nonnegative integer; `steps=0` solves directly at the requested angle from a
height guess. Each tangent step uses the sparse analytic Jacobian to solve the
first-order constraint equations, without nonlinear correction between steps.
If tangent prediction fails, the solver falls back to the direct endpoint
guess. Prediction needs a sound start, so it is skipped when the starting
coordinates miss panel rigidity by more than `1e-6`, or when driven creases
start folded against their labels.

`max_nfev` defaults to 5000 evaluations for final refinement.
`result.report.nfev` counts that nonlinear stage; tangent steps are not
counted in it. `result.hybrid` has `requested_steps`,
`completed_steps`, `refinement_nfev`, `linear_iterations`, and
`fallback_reason` (`None` when no fallback was needed). `linear_iterations`
counts tangent LSMR iterations and is zero with the default direct solver.

### Linear solvers and variable scaling

Both stages use `linear_solver="direct"` by default. Each tangent step and
each step of the trust-region Gauss-Newton refinement factorizes the sparse
normal equations once. Pass `linear_solver="lsmr"` to `fold` or
`Cadder.solve` for the iterative LSMR solver instead (`atol=btol=1e-10`,
`maxiter=5000`), which refines inside SciPy's trust-region solver; it is
several times slower on large patterns and is also what a direct step falls
back to if its factorization fails. Both stop on the same `tol=1e-10` tests by
default, and final refinement owns the full `max_nfev` budget. The kinematics report describes
final refinement at the requested angle. `Cadder.solve` remains the generic
nonlinear solver.

`Cadder.solve` and `fold` use `x_scale="jac"` by default to scale
coordinate updates using Jacobian column norms. Pass `x_scale=1.0` to disable
variable scaling, or supply positive per-coordinate scales. Hybrid tangent
prediction uses the same scaling option. Residual equations and the stopping
tolerances are unchanged by this option.

### Residuals

Residuals are dimensionless, so that one tolerance suits every pattern in any
unit: a bar's residual is the relative change of its length, a fixed
coordinate's, horizontal surface's, or surface height's is an offset divided
by `model.reference_length` (the mean length of the model's bars), and a
dihedral residual is in radians. A pattern drawn in metres folds exactly as
the same pattern in millimetres. `report.feasible` is true when the largest
residual is within `Cadder.solve`'s `feasibility_tol` (default `1e-6`).
The other tests are relative too: whether a model lies flat, whether
corners are collinear, which side a crease folds to, and the solver's
gradient test, whose `tol` applies to the gradient times the reference
length. A Miura-ori sheet folds to the same shape, in the same number of
steps, whether its panels are `1e-8` or `1e9` units across.

### Rigid panels

Panel rigidity is a hard constraint of `Cadder.solve`, and so of `fold` and
`fold_creases`: bar lengths, the flatness of panels with four or more corners,
and rigid lines between panels hold whether or not the other constraints can.
Only crease angles, fixed coordinates, and surface heights give way when
constraints conflict. The solver first solves every constraint alike, by least
squares; a fold whose targets suit each other ends there. If that bends
panels, it seeks the compromise again among rigid configurations: rigidity
rows weigh 100 times more than the others, a few rounds of the method of
multipliers move the compromise onto rigid panels, and Gauss-Newton steps on
the rigidity rows alone remove what is left, down to about `tol` (`1e-10`).
Where rigidity is well conditioned, as for a Miura-ori sheet asked to fold
every crease to one angle, the result is the least-squares compromise of the
other constraints among rigid configurations, the same in any unit. Near a
configuration with self-stress, such as a symmetric fold pulled out of shape
by a conflicting fixed point, rigidity is ill conditioned, and the last steps
can leave the compromise a little short of the best one. Bar lengths that
conflict with each other cannot all hold; when rigidity misses by more than
`feasibility_tol`, `report.message` says so.

### Initial guess

For `steps=0`, the automatic initial guess retains the flat pattern's XY
coordinates and assigns triangle heights. Unless `mountain_height` or `X0`
is supplied, mountain height is
`valley_height + sqrt(3)/2 * d * sin(final_dihedral)`, using the measured
hexagon side length `d`. A partially folded state also requires XY contraction,
which the nonlinear solver determines. Positive-step solves instead begin at
the model's flat 180-degree coordinates; an explicit `X0` may supply those
starting coordinates.

### Folding again at another angle

A folded model can be folded again at another angle:

```python
r150 = fold(model, final_dihedral=150.0)
r120 = fold(r150.model, final_dihedral=120.0)   # continues from 150 degrees
```

The second call retargets the constraints of the model it is given instead of
adding them again, and its tangent steps start from the angle that model is
folded to. A different `valley_z` moves the valley panels to the new height.
Each call returns a new model, so `r150.model` stays at 150 degrees.

A folded model loaded from a 3D JSON file with `Cadder.from_json` has no
constraints, because JSON files do not keep them, but it has its
`flat_points`, where its points lie in the flat pattern. `fold` and
`fold_creases` add the constraints again and measure every crease from the
flat pattern, where it is at 180 degrees, so the loaded model folds on from
the angle it was saved at, however it has been turned since. A mirrored model
has its creases folded against their labels and raises `ValueError`, as does
a folded model without flat coordinates, such as one from a file saved
before they were kept: fold its 2D pattern again instead.

### Valley height

Valley triangles use absolute vertex-height constraints, which also enforce
their horizontality, at the height given by `valley_z` (default `0.0`). The
solver omits the implied horizontal equations and the reference frame's Z
equations for those vertices, so the valley height is set by `valley_z` alone
and need not match the pattern's current height. Existing user constraints are
retained, including a height constraint the caller added under a
`valley_z_<triangle>` ID, which keeps its own value.

### Rank and mobility

`fold` returns after folding, without calculating Jacobian rank or
mobility. Its `result.report.rank` and `.mobility` fields are `-1`, meaning
not computed. Calculate these diagnostics separately when needed:

```python
from origamicad import analyze_kinematics

analysis = analyze_kinematics(result.model, tol=1e-8)
print(analysis.rank, analysis.mobility)
```

This analyzes the model's coordinates without solving again or changing the
model. Its result has `rank`, `mobility`, `num_variables`, and `num_residuals`.
Holes add no variables. The diagnostic
still uses a dense rank calculation, so it can take substantial time and
memory for large models. It does not update the earlier solve report.

## Models and coordinates

A `Cadder` model keeps all point coordinates in one NumPy array:

- `model.coordinate_vector` is that array, `[x0, y0, z0, x1, ...]`: the vector
  the solvers, `residual_vector(X)`, and the Jacobian columns use.
- `model.coordinates` is the same memory as an `(N, 3)` array; row `i` is the
  point `model.point_ids[i]`.
- `model.points[pid]` is one point; reading or assigning `.x`, `.y`, or `.z`
  reads or writes the same array.

These are views, not copies: `model.coordinates[:, 2] += 1.0` raises the whole
model. Assigning either property, in either shape, replaces every coordinate,
so `model.coordinates = result.report.x` works. Use `.copy()` to keep a
snapshot. Adding a point with `add_point` reallocates the array, so arrays
taken earlier no longer follow the model, as with `np.append`; point objects
stay valid. The `model.points` mapping itself is read-only: add points with
`add_point`.

Simple descriptions are properties: `model.num_points`, `model.num_variables`,
and `model.point_ids`, and for a pattern `num_points`, `num_lines`,
`num_surfaces`, `num_creases`, and `line_counts`. Calculations that take
arguments or time, such as `model.jacobian()` and `model.mobility(tol)`,
remain methods.

## Cargo dimensions

Calculate the transverse and longitudinal cargo dimensions for a folded
hexagon package (angles are in degrees by default):

```python
from origamicad.patterns.hexagon import calculate_cargo_size

cargo = calculate_cargo_size(l=15.0, theta=135.0, gamma=3, delta=4)
print(cargo.transverse, cargo.longitudinal)
```

The corresponding folded height is available separately:

```python
from origamicad.patterns.hexagon import calculate_cargo_height

height = calculate_cargo_height(l=15.0, theta=135.0)
```

## Panel clearance

`minimum_panel_clearance(model)` returns a `PanelClearance` with the smallest
gap between panels that do not share an edge (`gap`), the pair it occurs at
(`closest_pair`), and whether any panels pass through each other (`clipping`).
Panels may be concave. Holes are ignored here: a panel counts as solid across
its holes, so one passing through another's hole counts as clipping. The
tests are relative to the panels' size, so a model drawn in metres gives the
same answer as in millimetres. It also unpacks like a tuple:

```python
from origamicad import minimum_panel_clearance

gap, closest_pair, clipping = minimum_panel_clearance(model)
```

## Layer stacks

`stack_layers(model, num_layers)` and `stack_mixed_layers(layers, ...)` stack
folded layers into a static assembly. A layer's contact panels are the ones
that lie level at its lowest and highest heights (`contact_panels(model)`,
`panel_levels(model)`). Even layers keep their orientation; odd layers are
reflected in height and exchange their mountain and valley lines, so each
layer's top panels meet those of the layer above and its bottom panels those
of the layer below. Contact panels match when their boundary corners follow
the same outline within the stacking tolerance. The adhesive area excludes
holes in either face and counts overlapping openings once. A layer with a
cavity bonds to the matching part of a filled layer. Given 2D patterns, the reference
pattern is folded with `solve(model, **solve_options)`, by default
`fold_creases`, and the others, subsets of it, take its folded geometry.

```python
from origamicad import stack_mixed_layers

stack = stack_mixed_layers([filled, cavity], layer_counts=[4, 6],
                           solve_options={"dihedral": angles})  # {line ID: angle}
print(stack.layer_height, [i.adhesive_area for i in stack.interfaces])
```

The assembly names each layer's points and panels `layer_<index>::<ID>`, and
`stack.model.layers` lists the panels of each layer; 3D JSON files keep it,
and `save_step(..., separate_layer_parts=True)` exports one part per layer.
The hexagon functions of the same names check the hexagon structure first and
fold with the hexagon `fold`, so their `solve_options` are those of `fold`,
such as `{"final_dihedral": 135.0}`; `layer_panel_levels(model)` gives the
heights of the valley and mountain triangles.

## Drawing

`TwoDDrawer.draw()` and `Cadder.draw()` work alike. Each returns `(fig, ax)`,
saves the figure when given `save_path` (creating missing folders), and opens
it with `plt.show()`. Pass `show=False` to keep editing the figure, or to draw
without a display; the figure is then yours to close with `plt.close(fig)`.
Matplotlib is imported only when something is drawn, so `import origamicad`
does not load it.

Both previews draw each hole punch where its panel is. The 3D preview scales
its axes to the model, whatever its unit.

## Files

`pattern.save_json(path)` and `model.save_json(path)` save a pattern and a
model; `TwoDDrawer.from_json(path)` and `Cadder.from_json(path)` load them.
`from_metadata` and `from_3d_metadata` read the same data from a dictionary,
and `to_dict()` returns it as new data that does not change with the pattern
or model. A file names its kind in `metadata["format"]` (`"OrigamiCAD 2D"` or
`"OrigamiCAD 3D"`), and each reader refuses the other kind instead of
dropping or inventing heights; a 2D reader also refuses points with a height
in files without that entry. Folded models are 3D: save them with
`model.save_json`, load them with `Cadder.from_json`, and project them with
`to_2d_drawer()` or `save_xy_dxf()`.

The readers check the data as they read it: a file may hold only the
entries of its format (`metadata`, `points`, `lines`, `surfaces`, `attrs`,
and in 3D `flat_points` and `layers`), coordinates must be finite,
line kinds known, lines and panels must use existing points, every panel
must be a simple polygon, as `add_surface` requires (in a 3D file, in its
own plane), and every hole must fit in its panel, in a 3D file also in the
panel's plane. A problem raises `ValueError` naming the record. The savers
check the same, so a file that is written can be read back: the projection
of a folded model in which a panel stands upright, a panel without area in
2D, can be saved as DXF but not as a 2D JSON file; save the 3D model
instead. The object read owns its data, and its new IDs continue after the
largest ones in the file. A panel's entry lists
its holes, each with the `center` where it is now and its `diameter`, so
`to_2d_drawer()` returns a flat model's pattern with its holes. A hole of a
tilted panel projects to an ellipse, which the projection draws with side
lines instead.

A 3D file also keeps `flat_points`, each point's place `[x, y]` in the flat
pattern, so that a folded model can be folded again (see
[Folding again at another angle](#folding-again-at-another-angle)). `attrs`
is a file's `attrs` entry. A stacked model's file keeps its `layers`.

Saving makes the whole file before writing it, so data a file cannot hold,
such as a coordinate that is not finite, raises and leaves an existing file
as it was. The JSON, FOLD, OBJ, STL, STEP, SAT, and DXF writers all work this way.
Saving JSON also refuses what the readers would refuse, such as a line to a
point removed by a direct edit, so every saved file can be read back. DXF
export raises `ValueError` for an unknown line kind, so a misspelled crease
is never cut as a side line.

`unit` is checked when a pattern or model is made and kept as its
abbreviation: `TwoDDrawer(unit="millimeter").unit` is `"mm"`, and
`TwoDDrawer(unit="furlong")` raises `ValueError`.

### FOLD files

[FOLD](https://edemaine.github.io/fold/doc/spec.html) is the JSON format
that origami software, such as Origami Simulator, ORIPA, Oriedita, and
Rabbit Ear, reads. `pattern.save_fold(path)` and `model.save_fold(path)`
write one, `to_fold()` returns the same data as a new dictionary, and
`model.save_cad(path)` writes one for a `.fold` path. The optional `title`,
`author`, and `description` become the file's own. OrigamiCAD writes FOLD
files but does not read them.

```python
from origamicad import Cadder
from origamicad.patterns.hexagon import fold, hex_rectangle

folded = fold(Cadder.from_drawer(hex_rectangle()), final_dihedral=135.0).model
folded.save_fold("hexagon.fold", title="Hexagon at 135 degrees")
```

A file holds the material: every panel is a face and every panel side an
edge. A face lists its corners counterclockwise in the flat pattern, so its
normal points up, toward +z, the side valleys fold to. A pattern, or a model
that lies flat, is one frame, its crease pattern. A folded model is two: its
crease pattern, from its `flat_points`, with each crease's fold angle in
`edges_foldAngle`, which Origami Simulator folds to, and in `file_frames`
the folded frame, which takes everything else from the crease pattern and
gives the 3D coordinates.

| Panel side | Line along it | `edges_assignment` | `edges_foldAngle` |
|---|---|---|---|
| of one panel | any, or none | `B`, boundary | 0 |
| between two panels | valley or mountain | `V` or `M` | its fold angle |
| between two panels | rigid | `F`, a crease held flat | 0 |
| between two panels | side | `C`, a cut | 0 |
| between two panels | none, or construction | `U`, a free hinge | 0 |

A fold angle is the change from flat in degrees: a crease at the dihedral
angle θ has 180 − θ, positive for a valley and negative for a mountain, so
every crease of the hexagon above has 45 or −45. A crease folded to the
side opposite its label (see `result.against_labels` in
[Any crease pattern](#any-crease-pattern)) is assigned the side it folded
to. A line belongs to a side when it runs between the side's two corners.
Construction lines, lines along no panel side, and points that no panel
uses are left out.

FOLD has no circles, so the files leave hole punches out and write punched
panels whole. Save the holes as DXF, STL, STEP, SAT, or JSON.

Lengths keep the unit when FOLD has it (`mm`, `cm`, `m`, `in`) and are
written in millimetres otherwise. The IDs of the points, lines, and panels
are kept in `vertices_origamicad:id`, `edges_origamicad:id` (`null` for a
side without a line), and `faces_origamicad:id`, `attrs` in
`frame_origamicad:attrs`, and a stacked model's layer of each face in
`faces_origamicad:layer`; other software ignores these entries. A stack's
crease pattern places every layer's pattern where it lies flat, so the
layers overlap there.

A model without panels, a side of three or more panels, two panels on one
side of their shared side in the flat pattern, the T-junctions and doubled
hinges that `fold_creases` refuses, and a folded model without
`flat_points` raise `ValueError`, as does anything `save_json` refuses.

### OBJ files

`pattern.save_obj(path)` and `model.save_obj(path)` write a Wavefront OBJ
mesh, which most 3D software opens, such as Blender, Rhino, and MeshLab;
`to_obj()` returns the same text, and `model.save_cad(path)` writes one for
an `.obj` path. A model is written where it is now, folded or flat, and a
pattern flat at z = 0. Every panel is one face, its corners counterclockwise
in the flat pattern, so that all faces turn the same way; a folded model
without `flat_points` keeps its panels' own corner order. The points the
panels use are the vertices, numbered in point order, and the length unit
is named in a comment, as OBJ has none.

| Option | Effect |
|---|---|
| `flat=True` (models) | the flat pattern, from `flat_points`, at z = 0 |
| `triangulate=True` | triangles instead of whole panels, which leave the hole punches open, each outlined by 32 corners |
| `uv=True` | texture coordinates: the flat pattern scaled into the unit square, so that an image of the crease pattern lies on the folded shape |
| `name="..."` | the object's name, `OrigamiCAD` by default |

Whole panels leave hole punches out, as an OBJ face cannot have a hole. A
stacked model's faces are grouped by layer, as `layer_<index>`. OBJ keeps
no line kinds: a FOLD file keeps the mountains, valleys, and fold angles.

The files load in the MERLIN2 origami simulator:

```matlab
[Node, Panel] = ReadOBJ('hexagon.obj');
```

`ReadOBJ` takes the `v` and `f` lines and skips the others, so the
comments, the name, the groups, and the texture coordinates do not reach
it. Every vertex belongs to a face, as a node of no panel would have no
stiffness there. MERLIN2 makes a fold hinge of every side two faces share
and builds its own hinges inside each face, so give it whole panels, the
default: with `triangulate=True` every triangle side folds.

## Hexagon structure

The hexagon functions read everything they need from the pattern's lines and
panels, and store nothing else. Every crease, a valley or mountain line
between two panels, joins a triangle and a parallelogram, and the creases of
one triangle are all of one kind, the triangle's kind: when the pattern
folds, valley triangles stay level at `valley_z` and mountain triangles level
above them. `fold` and the stacking functions check this first, so a line of
the wrong kind, for example in an edited JSON file, raises `ValueError`
naming the crease or triangle instead of showing up as a geometric error,
such as panels at different heights. The check leaves the pattern or model
unchanged. For `steps=0`, the initial guess measures `d` from the triangles,
which must all be equilateral with one side length.

## Jacobians

Analytic constraint Jacobians are available for the full model or one
constraint. Use a model that has constraints, for example `fold(...).model`:

```python
from origamicad import JacobianBuilder

builder = JacobianBuilder(model)
J = builder.build()                         # SciPy CSR matrix
constraint_id = next(iter(model.constraints))
J_constraint = builder.for_constraint(constraint_id)
J_dense = builder.build(sparse=False)        # NumPy array

# Equivalent model methods; X optionally evaluates another configuration
# without changing the model.
J = model.jacobian(X=model.coordinate_vector)
J_constraint = model.constraint_jacobian(constraint_id, sparse=False)
```

Rows follow `residual_vector()` order. Columns follow `model.coordinate_vector`,
`[x0, y0, z0, x1, y1, z1, ...]`, including all model points for an individual
constraint. The constraint kinds are bar lengths, fixed coordinates, signed
dihedral increments, horizontal surfaces, and surface heights, with the
dimensionless residuals described in [Residuals](#residuals). Fixed-point
helpers create three fixed-coordinate rows.

`Cadder.solve()` always uses the sparse analytic Jacobian, and so do the rank
and mobility diagnostics. `Cadder.solve()` skips those diagnostics unless
`compute_rank=True` is passed, because the dense rank is slow for large
models. Derivatives at degenerate geometry or the discontinuity of a wrapped
angle residual raise `ValueError`.

## Solver internals

### Constraint plans

Panel rigidity uses combinations of vertices within each panel, deduplicated
by unordered endpoint IDs. Bar lengths hold a panel with four or more corners
only to second order out of its plane, so a corner can leave the plane by
about the square root of the residual while every bar keeps its length.
`fold_creases` and the hexagon `fold` therefore also hold each corner beyond
the first three in the panel's plane (`add_panel_flatness_constraints`). In
a fold whose targets suit each other the triangles around every
parallelogram would keep it flat anyway, but a compromise could bend it.
The plan preserves the first constraint ID and
insertion order. A temporary index of existing bar constraints handles repeated
setup and conflicting reference lengths. Plans contain connectivity rather
than coordinates or angle targets: folding reuses them, while edits to public
geometry trigger rebuilding before reuse. Plan snapshots are private, derived
data that JSON files do not keep.

### Compiled evaluation

Each solve compiles point indices and sparse assembly structure once. Residuals
and Jacobians evaluate every constraint kind as one array operation and share
geometry at identical trial coordinates, without writing those coordinates
into the model. The plan is discarded after solving; public evaluations
outside a solve observe direct edits to points and constraints.

## Upgrading from 0.2

Version 0.3 changes the API so that functions create and return objects
instead of changing their arguments. Old names were removed rather than kept
as aliases, so code written for 0.2 fails with an error instead of silently
doing something else.

0.3 covers crease patterns and rigid folding only, so the snap-through
insertion simulation of 0.2 was removed with everything built for it:
`simulate_insertion`, `print_insertion_report`, `draw_insertion_simulation`,
`draw_insertion_stack_3d`, `cavity_panel_ids`, `snap_lines`,
`fold_with_snapped_panels`, `most_compact_fold`, `cargo_rectangle`, and
`clipping_pairs`, their result types and defaults, and the elastic solver in
`origamicad.core.mechanics`, `equilibrium`, and `contact`.
`calculate_cargo_size` and `minimum_panel_clearance` remain.

| 0.2 | 0.3 |
| --- | --- |
| `p = TwoDDrawer(...)`; `draw_hex_loops(p, ...)` | `p = hex_loops(...)` |
| `p = TwoDDrawer(...)`; `build_packaging(p, ...)` | `p = hex_rectangle(...)` |
| `hex_unit_chain(p, count=k, ...)` | `add_hex_unit_cell(p, ...)` |
| `solve_kinematics(model, ...)`, then `model` | `fold(model, ...).model` |
| `result["report"]`, `stack["model"]`, ... | `result.report`, `stack.model`, ... |
| `analysis["rank"]` | `analysis.rank` |
| `model.get_coordinate_vector()` | `model.coordinate_vector.copy()` |
| `model.set_coordinate_vector(X)` | `model.coordinate_vector = X` |
| `model.num_points()`, `num_variables()`, `point_ids()` | `model.num_points`, `num_variables`, `point_ids` |
| `pattern.count_lines_by_kind()`, `count_creases()` | `pattern.line_counts`, `num_creases` |
| `pattern.count_valley_creases()` | `pattern.line_counts["valley"]` |
| `pattern.summary()` | `num_points`, `num_lines`, `num_surfaces`, ... |
| `pattern.hex_units`, `pattern.hex_creases` | none: the lines and panels hold the structure |
| `from origamicad.patterns.hexagon import analyze_kinematics` | `from origamicad import analyze_kinematics` |
| `add_hex_unit_cell(...)` returned the cell's record | `add_hex_unit_cell(...)` returns its panel IDs |
| `solve_kinematics(...)` printed a line | `fold(..., verbose=True)` |
| `pattern.draw(save_fig=True, save_path=p)` | `pattern.draw(save_path=p)` |
| `pattern.hole_punches`, `pattern.surface_holes` | `pattern.holes()`, `pattern.surfaces[id].holes` |
| `add_hole_punch(c, d, segments, hole_id, surface_id)` returned the hole ID | `add_hole_punch(c, d, surface_id)` returns the panel ID |

`get_coordinate_vector()` returned a copy; `coordinate_vector` is the model's
own storage, so add `.copy()` where code keeps the old values.

0.3 does not read the JSON files of 0.2: their entries that 0.3 does not
have, such as `hole_punches`, `surface_holes`, `hex_units`, and
`hex_creases`, raise `ValueError`, so draw or fold the pattern again. 0.3
files keep holes in the entries of their panels, `attrs` in its own entry,
and the `format`, `dimension`, and `rel_tol` entries in their metadata.

0.2 drew a hole punch as a ring of points `<hole_id>_p<k>` joined by side
lines. 0.3 keeps it as a circle of its panel, so a punched pattern has fewer
points and lines, DXF files cut holes as circles, and `fold`'s `X0` and
`x_scale` take one size only, without hole points.

The drawing arguments after `figsize` (and `view`) are keyword-only.

0.2 accepted coordinates that were not finite, hole punches outside their
panel, packaging holes as wide as their parallelogram's inscribed circle,
which cut the panel in two, and any unit until a file was exported. 0.3
raises `ValueError` for them as soon as they are given, and so for
constraint lengths, values, and angles that are not finite numbers, a crease
`sign` other than +1 or -1, booleans or text given as numbers (a fold angle
of `True` or `"120"`), coordinates set to NaN through `model.points` or
`model.coordinates`, a `tol` that is not positive, a `max_nfev` below 1, and
an `x_scale` with the wrong number of scales. `Cadder.solve`'s gradient test
now compares the gradient times the model's reference length with `tol`, so
it no longer stops early on large models.

0.2 measured the creases of a folded model loaded from a 3D JSON file from
the angle it was loaded at: folding a model saved at 135 degrees to 120
degrees ended at 75 degrees and still reported success. 0.3 measures them
from the flat pattern, which its 3D files keep as `flat_points`, and reaches
120 degrees.

0.3 reads the hexagon structure from the geometry, so patterns and models
keep no `hex_units` or `hex_creases`. `fold` uses the crease
constraints of `fold_creases`, `crease_<line ID>`, and its frame,
`frame_<panel>_<point>_<axis>`, instead of `dihedral_signed_u*` and
`hex_frame_*`; its `strict_unique_edges` parameter and the skipped and
shared fields of `ConstraintInfo` are gone.

Residuals are dimensionless in 0.3: bar residuals are relative changes of
length, and coordinate residuals offsets over `model.reference_length`.
Code that compared `residual_vector()` or `max_abs_residual` with lengths
compares them with these now; `report.feasible` says whether every
constraint holds. Constraints that cannot all hold no longer bend panels:
panel rigidity is a hard constraint, and the hexagon `fold` adds the
`flat_<panel>_<point>` constraints of `fold_creases`, so its models have
one more constraint per parallelogram. `TwoDDrawer.add_parallelogram` is
`add_quadrilateral`, and
`minimum_panel_clearance`, `analyze_kinematics`, and the generic stacking
functions are imported from `origamicad`; `origamicad.patterns` no longer
lists the hexagon functions, which come from `origamicad.patterns.hexagon`.
Stack results name the layers' contact panels by side: `bottom_levels` and
`bottom_level` replace `valley_levels` and `valley_level`, and an interface's
`contact_side` (`"top"` or `"bottom"`) replaces `contact_kind` (`"mountain"`
or `"valley"`).

0.3 refuses a panel that is not a simple polygon, with collinear corners,
two corners in a row at one place, or an outline that crosses or touches
itself, when it is drawn and when a file is read, so a file with one no
longer loads; such a panel used to be accepted and to fail later, in a
fold, in clearance, or in export. `fold_creases` and
`model.add_crease_constraints()` refuse a T-junction, a corner of one panel
inside an edge of another, and two lines along one edge between two
panels: either leaves panels apart that look joined, or a hinge with two
kinds. `minimum_panel_clearance` tests relative to the panels' size, so it
finds crossings between small panels in a large unit, such as millimetre
panels drawn in metres, which it used to miss.

`add_line` in 0.2 compared a new line only with a line between the same two
points; there it kept the first of a side and a rigid line and let a crease
replace a rigid line. 0.3 compares every overlap except those of construction
lines, and the higher kind wins whichever is drawn first: a rigid line now
replaces a side line in either order, and a crease still replaces a rigid
line. Lines that share only part of their length raise `ValueError`, so a
drawing that relied on them now raises.

## Development

### Package layout

The reusable core is kept separate from pattern-specific code:

```text
origamicad/
  _validation.py        # argument checks shared by builders, solvers, exporters
  _units.py             # supported length units
  _json.py              # JSON data and files for the 2D and 3D formats
  core/                 # generic 2D/3D models and constraint solver
    two_d_drawer.py     # TwoDDrawer: 2D points, lines, surfaces, attrs, preview
    cadder.py           # Cadder: 3D coordinate array, constraints, nonlinear solve
    visualization.py    # 3D preview drawn by Cadder.draw()
    topology.py         # panel rigidity plans, hinge lines, connected pieces
    holes.py            # circular holes kept in their panels' frames
    jacobian.py         # analytic per-constraint and assembled Jacobians
    _evaluation.py      # solve-scoped constraint batches and sparse assembly
    _direct.py          # trust-region solver with sparse direct linear solves
    _tangent.py         # first-order dihedral prediction for hybrid solves
    folding.py          # fold_creases() and analyze_kinematics() for any pattern
    triangulation.py    # triangles of concave and punched panels
    clearance.py        # gaps and intersections between folded panels
    stacking.py         # layer stacks of any layers with level panels
  patterns/
    hexagon/
      layout.py         # unit cells, lattice points, hex_loops, hex_rectangle
      structure.py      # triangles and creases read from the geometry
      kinematics.py     # fold(): fold_creases with the hexagon's conditions
      cargo.py          # cargo dimensions of a folded package
      stacking.py       # hexagon layer stacks: checks and the hexagon fold
  io/                   # JSON, FOLD, OBJ, DXF, STL, and STEP export
    cad_export.py       # JSON, STL, and STEP export of 3D models
    fold_export.py      # FOLD export of patterns and models
    obj_export.py       # OBJ export of patterns and models
    dxf_export.py       # DXF export of 2D patterns
    sheet_layout.py     # pattern nesting and sheet DXF export
```

### Version

The version is written only in `origamicad/__init__.py` (`__version__`);
`pyproject.toml` reads it from there.

## License

OrigamiCAD is released under the MIT License; see `LICENSE`.
