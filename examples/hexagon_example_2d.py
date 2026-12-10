"""Generate and draw a 2D hexagon crease pattern.

``PATTERN`` chooses the pattern: "packaging", a rectangle of unit cells
around a cavity, which is also saved as a laser-cut DXF, or "loops", two
concentric hexagonal loops.

Run from the project root:

    python -m examples.hexagon_example_2d

You can also run this file directly from an IDE.
"""

from pathlib import Path

from origamicad.patterns.hexagon import hex_loops, hex_rectangle

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PATTERN = "packaging"


def main() -> None:
    if PATTERN == "loops":
        pattern = hex_loops(n=2)
    else:
        pattern = hex_rectangle(
            l=15,
            alpha=2,
            beta=2,
            gamma=2,
            delta=3,
            enable_left_open=True,
            enable_hole_punch_outer=2.5,
            enable_hole_punch_cavity=2.5,
            rotate_cavity_to_horizon=True,
            fill_cavity=True,
        )
    pattern.print_summary()
    pattern.draw(
        # save_path=f"{OUTPUT_DIR}/2D_hexagon_{PATTERN}.png"
    )
    if PATTERN == "packaging":
        pattern.save_dxf(
            f"{OUTPUT_DIR}/2D_hexagon_2by3_solid.dxf",
            crease_style=["real dashed", 1.5, 1.5],
            connecting_dots=True,
        )


if __name__ == "__main__":
    main()
