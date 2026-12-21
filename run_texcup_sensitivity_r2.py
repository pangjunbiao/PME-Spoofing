"""Redraw sensitivity around B using the accepted joint-grid evidence."""
from pathlib import Path
from src.experiments.sensitivity_r2_figure import main

if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parent))
