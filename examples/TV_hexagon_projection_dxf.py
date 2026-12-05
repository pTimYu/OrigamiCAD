from pathlib import Path

from origamicad import Cadder
from origamicad.patterns.hexagon import fold, hex_rectangle


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DXF_PATH = OUTPUT_DIR / "hexagon_projection_130deg_2243.dxf"


def main() -> None:
    pattern = hex_rectangle(l=15, alpha=2, beta=2, gamma=4, delta=3, enable_left_open=False)
    model = fold(Cadder.from_drawer(pattern), final_dihedral=130, tol=1e-10).model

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
