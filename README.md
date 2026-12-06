# OrigamiCAD

OrigamiCAD is a small Python toolkit for drawing 2D origami crease patterns,
solving folded 3D kinematic configurations, projecting them back to 2D, and
exporting JSON, DXF, STL, or STEP files.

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
- [Snap-through insertion](#snap-through-insertion)
- [Drawing](#drawing)
- [Files](#files)
- [Crease metadata](#crease-metadata)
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
python -m examples.simple_hexagon_insertion_projection_dxf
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
layer with its individual panel faces. A positive `thickness` exports
a separate solid for each panel.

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

`hex_rectangle()` and `hex_loops()` each return a new `TwoDDrawer`. Their unit
cells are recorded in `pattern.attrs["hex_units"]`. Pass `reverse=True` to
exchange all mountain and valley crease labels and their kinematic metadata,
and `unit=` to set the length unit of `l` (default `"mm"`).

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
When using `Cadder.from_drawer(pattern)` and `fold`, hole contours move with
their panels without adding folding degrees of freedom. The 3D preview and
zero-thickness STEP export preserve the openings, including in stacked layers.

`pattern.add_hole_punch(center, diameter, surface_id=...)` punches a panel of
any pattern. The cut must lie inside that panel and apart from the panel's
other holes, where it may touch them at a single point; otherwise it raises
`ValueError` naming the problem. STEP and SAT export check the same of every
panel's holes, so a hole changed or loaded from a file cannot produce a face
whose hole lies outside it.

## Your own patterns

A pattern is a `TwoDDrawer`, and a pattern function is any function that
returns one. `hex_loops` and `hex_rectangle` are written that way, from public
pieces you can use as well:

- `add_hex_unit_cell(pattern, start_point, l=15, reverse=False)` adds one
  unit cell: a hexagonal void with six triangles and six parallelograms
  around it. A cell that overlaps existing cells shares their points, lines,
  and panels. The cell is numbered after the existing ones and recorded in
  `pattern.attrs`, so the finished pattern can be folded with `fold`. The
  cell is added whole or not at all: if one of its creases conflicts with a
  crease of the pattern, `ValueError` is raised and the pattern is left as
  it was.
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
`add_parallelogram`, and `add_hole_punch`. Coordinates must be finite numbers.
A point added within `point_tol + rel_tol * max(|x|, |y|)` of an existing
point is that point (defaults `1e-9` and `1e-12`): `point_tol` is a distance
in the pattern's unit, and the `rel_tol` part grows with the distance from the
origin, as floating-point rounding does, so a pattern drawn far from the
origin merges the points it computes twice just as one at the origin does.
Repeated lines and panels merge as well.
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
each entry is a top-level key; the hexagon family keeps `hex_units` and
`hex_creases` there. A JSON file holds JSON data: dictionaries with string
keys, lists, strings, numbers, booleans, and None. Tuples and NumPy arrays
are saved as lists and NumPy scalars as numbers; other values, and
dictionary keys that are not strings, raise `TypeError` naming the entry
when the pattern is saved or turned into a dictionary with `to_dict()`. A new pattern family therefore needs no change to the
core: it adds its own module with its own building blocks, and any pattern
folds with `fold_creases` (see [Any crease pattern](#any-crease-pattern)).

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

`fold(model, final_dihedral)` returns a `FoldResult`. `result.model` is a new,
folded model; `result.report`, `result.constraint_info`, and `result.hybrid`
describe the solve. The model passed in is not changed. The new model shares
the unchanged topology (lines, surfaces, holes, and the entries of `attrs`)
with it, so treat that topology as read-only, or work on `model.copy()`, an
independent copy. Only the coordinates and the constraints that folding
retargets are copied, which takes about 0.3 % of the time of the fold itself.
`fold` prints nothing unless you pass `verbose=True`.

### Any crease pattern

`fold_creases(model, dihedral)` folds any pattern, not only hexagons. A crease
is a valley or mountain line shared by two panels, and its dihedral angle is
the angle between those two panels, 180 degrees when flat. Panels are rigid
and flat, one panel (`fixed_panel`, by default the first) stays in place, and
every driven crease holds its angle, folding to the side its label gives. A
rigid line between two panels does not fold: it keeps the angle it has, flat
in a flat pattern. Nothing else is prescribed: panel heights follow from the
angles.

```python
from origamicad import Cadder, fold_creases

result = fold_creases(Cadder.from_drawer(pattern), 135.0)        # every crease
result = fold_creases(model, {"l1": 120.0, "l5": 90.0})         # chosen creases
print(result.creases, result.report.max_abs_residual)
```

A mapping drives only the named creases; the others turn freely, and their
labels are then not enforced. The angles must suit each other, as those of
one rigid fold do. For a Miura-ori vertex, for example, the two collinear
creases fold by equal and opposite amounts. Targets that cannot close
leave a least-squares compromise, which `result.report.max_abs_residual`
shows. With `steps=3` (the default) each crease moves linearly from its
current angle to its target in three first-order steps before a nonlinear
solve refines the result. Starting exactly flat is a branch point, so drive
every crease there and let the labels choose the branch.

`fold_creases` returns a `CreaseFoldResult` with `model`, `report`,
`creases` (line ID to constraint ID), and `hybrid`, and leaves its input
unchanged, like `fold`. Crease angles are measured from the flat state.
Start from the flat model, or from a model that `fold_creases` returned,
which keeps its crease constraints; other folded models, such as one loaded
from a 3D JSON file, raise `ValueError`. For the hexagon patterns
`fold_creases(model, 135.0)` gives the same shape as `fold(model, 135.0)`,
without the panel-height constraints. `model.add_crease_constraints()` adds
the crease constraints alone, for use with `model.solve()`;
`model.add_rigid_line_constraints()` adds the constraints that keep rigid
lines from folding, and `model.add_panel_flatness_constraints()` those that
keep panels with four or more corners flat.

### Hybrid solver

`fold` uses a hybrid algorithm by default: take `steps=3` tangent
steps from the flat 180-degree coordinates toward `final_dihedral`, then refine
the predicted coordinates with the nonlinear solver. There is no nonlinear
starting-pose solve. Set `steps` to any nonnegative integer; `steps=0` solves
directly at the requested angle from a height guess. Each tangent step uses
the sparse analytic Jacobian to solve the first-order constraint equations,
without nonlinear correction between steps. If tangent prediction fails, the
solver falls back to the direct endpoint guess.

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
prediction uses the same scaling option. Residual equations, their physical
units, and the stopping tolerances are unchanged by this option.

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

A folded model loaded from a 3D JSON file with `Cadder.from_json` has
no constraints, because JSON files do not keep them. `fold` adds them again
and measures every crease from the flat pattern, where it is at 180 degrees,
so the loaded model also folds on from the angle it was saved at. This
relies on the triangles staying level and face up, as they do in every
hexagon fold; a model turned upside down or mirrored raises `ValueError`.
`fold_creases` cannot do this, because its panels need not stay level.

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
from origamicad.patterns.hexagon import analyze_kinematics

analysis = analyze_kinematics(result.model, tol=1e-8)
print(analysis.rank, analysis.mobility)
```

This analyzes the model's coordinates without solving again or changing the
model. Its result has `rank`, `mobility`, `num_variables`, and `num_residuals`,
excluding hole-contour-only points from the variable count. The diagnostic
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
It also unpacks like a tuple:

```python
from origamicad.patterns.hexagon import minimum_panel_clearance

gap, closest_pair, clipping = minimum_panel_clearance(model)
```

## Snap-through insertion

Find the snapped state of a folded pattern that is squeezed from all sides:

```python
from origamicad.patterns.hexagon import print_insertion_report, simulate_insertion

result = simulate_insertion(inner_dihedral_deg=135.0, num_loops=2)
print_insertion_report(result)
```

### Compact method (default)

Two facts about rigid folds of this pattern make this fast.

- **Snap lines.** Triangles stay horizontal and can only translate, and a
  parallelogram moves its two triangles apart by its width times the cosine of
  its fold angle. Snapping a parallelogram through 90 degrees gives it the
  supplementary angle, so the same distance with the opposite sign. Around a
  unit chain the six contributions must cancel, which they do when opposite
  parallelograms of the unit are in the same state. Opposite parallelograms
  are parallel and each is shared with the next unit, so the state runs on:
  all parallelograms across one row of unit chains snap together.
  `snap_lines(model)` lists these sets. The one exception is a unit whose six
  parallelograms alternate between the two states; every line through such a
  unit changes state there.
- **Closed-form fold.** For any compatible choice of snapped parallelograms
  `fold_with_snapped_panels(model, dihedral_deg, snapped)` returns the exact
  folded coordinates without solving anything.

Squeezing drives the pattern towards the fold that takes the least room, and
every snapped parallelogram pulls two triangles together by the same amount.
The default `method="compact"` therefore looks for the rigid fold with the
most snapped parallelograms that closes everywhere, keeps the cargo where it
is, and lets no panels pass through each other (`most_compact_fold`). The
first two conditions are linear, so this is a small mixed-integer program;
intersections are checked on the exact fold, and each one found excludes the
panel states that cause it before the program is solved again. Two loops take
0.1 s and a 2-2-3-4 package about 1 s.

For a `hex_rectangle` pattern the cargo is the rectangle that rests on the
vertices of the cavity in the unsnapped fold (`cargo_rectangle`; its size
equals `calculate_cargo_size`). The vertices it rests on keep resting on the
same face of the cargo and no other point may enter the rectangle. By default
they may slide along that face (`cargo_contact="slide"`), which lets a wall
shorten along the cargo so that it snaps along its whole length;
`cargo_contact="fixed"` keeps them exactly in place, and then nothing can
snap between two of them. `whole_lines=True` allows only complete snap lines
and no alternating units, which shears the walls instead. A side on which the
cavity is open is left free, so an open package needs no second half. For a
pattern without a cavity, or when `held` is given, the held parallelograms
keep the fold angle instead (by default those of the innermost unit chain).
The result is an exact rigid fold, so `result.assembly` stacks it.

### Pressure method

`method="pressure"` follows the squeeze itself and returns where a given
pressure leaves the structure. It is far slower, and walls snap one after
another, so a low `pressure_max` leaves some sides unsnapped.

In the pressure method the pattern is folded uniformly to `inner_dihedral_deg`. The creases of the
held cavity panels then stay at that angle while a uniform in-plane pressure
on the outer boundary is raised from zero. Which panels snap through 90
degrees, at which pressure, and where they come to rest is computed, not
prescribed. The model is a bar-and-hinge model:

- triangles are rigid and horizontal; valley triangles stay at one height and
  each mountain triangle is free to rise on its own;
- parallelograms can stretch slightly (`panel_stiffness_ratio`, default 1000,
  is their stiffness relative to a crease);
- every crease that is not held is a rotational spring of stiffness
  `hinge_stiffness` per unit length, relaxed at `rest_dihedral_deg` (flat);
- panels closer than `contact_distance` (default 3 % of the side length)
  repel each other, so they cannot pass through one another;
- the load is the potential `pressure * enclosed area` of the outer boundary,
  which pushes every boundary edge inward with the same force per length.

`held` selects what is held: unit counts hold that unit chain's
parallelograms, and panel IDs hold every crease of that panel. By default it
is the panels bordering the cavity, or the innermost unit chain when the
pattern has no cavity. `constraints` takes a function that receives the folded
working model and may add any other `Cadder` constraints, which are then
enforced exactly as well.

The pressure rises until `pressure_max`. Without it, the ramp ends when no
panel snaps while the pressure triples (`hold_factor`), or when a panel is
strained beyond `strain_limit`. `result.snap_events` lists every snap with
its pressure, the panels involved, and the energy released; `result.path`
holds the pressure, energy, enclosed area, and lowest stiffness eigenvalue of
every equilibrium. `result.model` is the state right after the last snap.
If that state is an exact rigid folding (`rigid_compatible`), the model holds
the exact geometry; otherwise panels are held against each other in a strained
state, and `max_panel_strain` reports the largest strain.
`stable_without_load` tells whether the state stays snapped when the pressure
is removed. Stacking needs all mountain triangles at one height, so
`result.assembly` is `None` for a strained state.

Results depend on the stiffness ratio and on the contact distance, and more
than one stable snapped state can exist for the same pressure. The simulation
returns the state reached by raising the pressure quasi-statically from the
uniformly folded pattern.

### Open packages in the pressure method

In the pressure method a pattern from `hex_rectangle` with one side open
has no closed boundary to press on. Pass it as `model=`: it is completed with the same lattice continued
over its 180-degree rotation, the closed ring is simulated, and the supplied
half is returned (`result.closed_model` is the ring). A mirrored copy is
not used because the lattice is chiral.

### The underlying mechanics solver

The solver behind it is generic and can be used directly:
`origamicad.core.mechanics.MechanicalModel` combines hard constraints, elastic
elements, and load potentials; `origamicad.core.equilibrium.ramp_load` raises
a load through stable equilibria and across snaps;
`origamicad.core.contact.ContactBarrier` is the panel contact energy.

## Drawing

`TwoDDrawer.draw()`, `Cadder.draw()`, `draw_insertion_simulation()`, and
`draw_insertion_stack_3d()` work alike. Each returns `(fig, ax)`, saves the
figure when given `save_path` (creating missing folders), and opens it with
`plt.show()`. Pass `show=False` to keep editing the figure, or to draw
without a display; the figure is then yours to close with `plt.close(fig)`.
Matplotlib is imported only when something is drawn, so `import origamicad`
does not load it.

The 2D preview shows each hole punch through its own points, so the hole
moves with them. The 3D preview scales its axes to the model, whatever its
unit.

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

The readers check the data as they read it: coordinates must be finite,
line kinds known, and lines, panels, and holes must use existing points and
panels. A problem raises `ValueError` naming the record. The object read owns
its data, and its new IDs continue after the largest ones in the file. A
model file keeps the hole-punch records of its pattern as well as the hole
contours, so `to_2d_drawer()` returns the pattern with its holes.

Saving makes the whole file before writing it, so data a file cannot hold,
such as a coordinate that is not finite, raises and leaves an existing file
as it was. The JSON, STL, STEP, SAT, and DXF writers all work this way.
Saving JSON also refuses what the readers would refuse, such as a line to a
point removed by a direct edit, so every saved file can be read back. DXF
export raises `ValueError` for an unknown line kind, so a misspelled crease
is never cut as a side line.

`unit` is checked when a pattern or model is made and kept as its
abbreviation: `TwoDDrawer(unit="millimeter").unit` is `"mm"`, and
`TwoDDrawer(unit="furlong")` raises `ValueError`.

## Crease metadata

### Crease registry

Hexagon patterns store each physical hinge once in
`pattern.attrs["hex_creases"]` (and in the model's `attrs` after conversion).
Each unit's `local_creases` list
contains references with its local index, side, and edge direction. To read
the resolved crease geometry, including the original local orientation, use:

```python
from origamicad.patterns.hexagon import iter_local_creases

for unit in pattern.attrs["hex_units"]:
    for crease in iter_local_creases(pattern, unit):
        print(crease["edge"], crease["triangle"], crease["quad"], crease["kind"])
```

The iterator returns snapshots; edit physical definitions through
`pattern.attrs["hex_creases"]`. JSON export includes the registry and local
references. Older files with inline crease records still load and work; the
hexagon functions read crease records in either form. Projection and model
conversion preserve the registry and unit memberships. Custom code that read `unit["local_creases"]` directly for physical
fields should use `iter_local_creases` instead.

### Shared references

Consistent shared references are valid even with `strict_unique_edges=True`.
Conflicting fold assignments or adjacent panels raise before constraints are
added; strict mode also rejects missing geometry. `constraint_info` reports
`num_shared_crease_references` and `shared_crease_references`, counting
references beyond the first owner. Local ownership is retained for cavity,
hole-boundary, and insertion operations.

### Mountain and valley labels

Mountain/valley classifications come from the 2D builder's `triangle_kinds`
and physical crease metadata. The pattern functions validate these records
when they build a pattern. Every function that reads them later validates
them first: `fold`, the stacking and snap-line functions,
`most_compact_fold`, `cargo_rectangle`, `cavity_panel_ids`, and
`simulate_insertion`. Wrong labels, for example in an edited JSON file, then
raise `ValueError` naming the triangle or crease, rather than showing up as a
geometric error such as panels at different heights. The check leaves the
caller's pattern or model unchanged, and its result is cached until the
metadata or topology changes. Kinematics and initialization read the stored
labels directly; they do not rediscover them by searching the drawing's lines.
Missing or conflicting triangle labels require correcting/rebuilding the 2D
metadata. Older inline crease records with triangle labels remain supported.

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
dihedral increments, horizontal surfaces, and surface heights. Fixed-point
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
`fold_creases` therefore also holds each corner beyond the first three in
the panel's plane (`add_panel_flatness_constraints`); the hexagon `fold` does
not need this, because the triangles around every parallelogram keep it
flat. The plan preserves the first constraint ID and
insertion order. A temporary index of existing bar constraints handles repeated
setup and conflicting reference lengths. Plans contain connectivity rather
than coordinates or angle targets: folding reuses them, while edits to public
geometry or metadata trigger validation and rebuilding before reuse. Plan
snapshots are private, derived data; JSON retains the existing metadata format.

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
| `pattern.hex_units`, `pattern.hex_creases` | `pattern.attrs["hex_units"]`, `pattern.attrs["hex_creases"]` |
| `solve_kinematics(...)` printed a line | `fold(..., verbose=True)` |
| `pattern.draw(save_fig=True, save_path=p)` | `pattern.draw(save_path=p)` |
| `path = draw_insertion_simulation(r, save_path=p)` | `fig, ax = draw_insertion_simulation(r, save_path=p)` |

`get_coordinate_vector()` returned a copy; `coordinate_vector` is the model's
own storage, so add `.copy()` where code keeps the old values. JSON files
from 0.2 load unchanged, unless they hold a problem the 0.2 readers let
through, such as an unknown line kind or a hole of a missing panel; that now
raises `ValueError` naming it. 2D files gain the `format`, `dimension`, and
`rel_tol` entries in their metadata, and 3D files a `hole_punches` entry.

The drawing arguments after `figsize` (and `view`) are keyword-only, and
`draw_insertion_simulation` and `draw_insertion_stack_3d` keep the figure
open with `show=False`, like the other drawing functions, instead of closing
it.

0.2 accepted coordinates that were not finite, hole punches outside their
panel, packaging holes as wide as their parallelogram's inscribed circle,
which cut the panel in two, and any unit until a file was exported. 0.3
raises `ValueError` for them as soon as they are given.

0.2 measured the creases of a folded model loaded from a 3D JSON file from
the angle it was loaded at: folding a model saved at 135 degrees to 120
degrees ended at 75 degrees and still reported success. 0.3 measures them
from the flat pattern and reaches 120 degrees.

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
    topology.py         # panel rigidity plans, boundary loops, loop areas
    panel_holes.py      # keeps panel holes attached without extra freedom
    jacobian.py         # analytic per-constraint and assembled Jacobians
    _evaluation.py      # solve-scoped constraint batches and sparse assembly
    _direct.py          # trust-region solver with sparse direct linear solves
    _tangent.py         # first-order dihedral prediction for hybrid solves
    folding.py          # fold_creases(): fold any pattern by its crease angles
    clearance.py        # gaps and intersections between folded panels
    mechanics.py        # elastic energy, load potentials, hard constraints
    equilibrium.py      # stable equilibria, snaps, and load ramps
    contact.py          # barrier energy that keeps panels apart
  patterns/
    hexagon/
      layout.py         # unit cells, lattice points, hex_loops, hex_rectangle
      metadata.py       # hexagon metadata kept in attrs
      kinematics.py     # fold(): hexagon constraints and solving
      cargo.py          # cargo dimensions of a folded package
      stacking.py       # layer stacks from solved models or 2D patterns
      snap_lines.py     # snap lines and the closed-form rigid fold
      compact_fold.py   # most compact rigid fold around a cargo
      closure.py        # half-turn closure of a pattern open on one side
      insertion_simulation.py  # snap-through insertion under side pressure
  io/                   # JSON, DXF, STL, and STEP export
    cad_export.py       # JSON, STL, and STEP export of 3D models
    dxf_export.py       # DXF export of 2D patterns
    sheet_layout.py     # pattern nesting and sheet DXF export
```

### Version

The version is written only in `origamicad/__init__.py` (`__version__`);
`pyproject.toml` reads it from there.

## License

OrigamiCAD is released under the MIT License; see `LICENSE`.
