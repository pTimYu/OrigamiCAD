"""Fold a hexagon pattern and save its projection onto the x-y plane as DXF.

``PATTERN`` chooses the pattern: "loops", two concentric hexagonal loops
folded to 120 degrees, or "packaging", a rectangle of unit cells around a
cavity folded to 130 degrees.

Run from the project root:

    python -m examples.hexagon_projection_dxf

You can also run this file directly from an IDE.
"""

from pathlib import Path

from origamicad import Cadder
from origamicad.patterns.hexagon import fold, hex_loops, hex_rectangle

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PATTERN = "loops"


def main() -> None:
    if PATTERN == "loops":
        pattern = hex_loops(n=2, start_point=(0, 0), l=15)
        final_dihedral, name = 120, "simple_hexagon_projection_120deg.dxf"
    else:
        pattern = hex_rectangle(l=15, alpha=2, beta=2, gamma=4, delta=3, enable_left_open=False)
        final_dihedral, name = 130, "hexagon_projection_130deg_2243.dxf"
    model = fold(Cadder.from_drawer(pattern), final_dihedral=final_dihedral, tol=1e-10).model

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = model.save_xy_dxf(
        OUTPUT_DIR / name,
        include_creases=True,
        crease_style="dashed",
        include_construction=False,
        include_rigid=True,
        include_side=True,
        point_tol=1e-6,
    )
    print(f"Saved projected DXF to {saved_path}")


if __name__ == "__main__":
    main()
