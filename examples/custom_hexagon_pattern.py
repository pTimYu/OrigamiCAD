"""Build your own pattern from hexagon unit cells and fold it.

``hex_loops`` and ``hex_rectangle`` are ordinary functions built from the
same pieces used here: ``add_hex_unit_cell`` adds one unit cell to a pattern
and records it for folding, and ``hex_lattice_point`` gives the start point
of a lattice cell. A pattern of your own is a function that returns a
``TwoDDrawer``, like this ``hex_strip``.

Run from the project root:

    python -m examples.custom_hexagon_pattern
"""

from pathlib import Path

from origamicad import Cadder, TwoDDrawer
from origamicad.patterns.hexagon import add_hex_unit_cell, fold, hex_lattice_point

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def hex_strip(n: int = 5, l: float = 15.0, unit: str = "mm") -> TwoDDrawer:
    """One row of ``n`` unit cells along the lattice direction ``u``."""
    pattern = TwoDDrawer(unit=unit)
    for k in range(n):
        add_hex_unit_cell(pattern, hex_lattice_point(k, 0, l), l=l)
    return pattern


def main() -> None:
    pattern = hex_strip(n=5)
    pattern.print_summary()

    result = fold(Cadder.from_drawer(pattern), final_dihedral=135.0)
    print(
        f"Folded to 135 degrees: success={result.report.success}, "
        f"max residual={result.report.max_abs_residual:.1e}"
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    dxf_path = pattern.save_dxf(OUTPUT_DIR / "custom_hex_strip.dxf")
    print(f"Saved flat pattern: {dxf_path}")

    result.model.draw(show_surfaces=True, figsize=(10, 6))


if __name__ == "__main__":
    main()
