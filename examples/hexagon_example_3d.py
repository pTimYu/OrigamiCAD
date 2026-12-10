"""Generate, fold, and draw a 3D hexagon pattern.

``PATTERN`` chooses the pattern: "packaging", a rectangle of unit cells
around a cavity, folded to 135 degrees, or "loops", two concentric
hexagonal loops, folded to 80 degrees and also saved as a STEP file.

Run from the project root:

    python -m examples.hexagon_example_3d

You can also run this file directly from an IDE.
"""

from pathlib import Path

from origamicad import Cadder, analyze_kinematics
from origamicad.patterns.hexagon import fold, hex_loops, hex_rectangle

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PATTERN = "packaging"


def main() -> None:
    if PATTERN == "loops":
        pattern, final_dihedral, figsize = hex_loops(n=2, start_point=(0, 0), l=15), 80.0, (10, 10)
    else:
        pattern = hex_rectangle(
            l=15,
            alpha=10,
            beta=10,
            gamma=10,
            delta=10,
            enable_left_open=True,
            rotate_cavity_to_horizon=True,
            fill_cavity=True,
        )
        final_dihedral, figsize = 135.0, (8, 7)

    model = fold(Cadder.from_drawer(pattern), final_dihedral=final_dihedral, tol=1e-10).model

    # analysis = analyze_kinematics(model)
    # print(analysis.rank, analysis.mobility)

    OUTPUT_DIR.mkdir(exist_ok=True)
    if PATTERN == "loops":
        model.save_cad(f"{OUTPUT_DIR}/3D_simple_hexagon_136_03deg.step")
    # model.save_cad(f"{OUTPUT_DIR}/3D_hexagon.step")

    model.draw(
        figsize=figsize,
        # save_path=f"{OUTPUT_DIR}/3D_hexagon_{PATTERN}.png"
    )


if __name__ == "__main__":
    main()
