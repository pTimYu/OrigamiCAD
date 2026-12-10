from pathlib import Path

from origamicad import Cadder
from origamicad.patterns.hexagon import fold, hex_loops


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DXF_PATH = OUTPUT_DIR / "simple_hexagon_projection_120deg.dxf"


def main() -> None:
    pattern = hex_loops(n=2, start_point=(0, 0), l=15)
    model = fold(Cadder.from_drawer(pattern), final_dihedral=120, tol=1e-10).model

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = model.save_xy_dxf(
        DXF_PATH,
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
