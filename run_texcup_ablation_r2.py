"""B ablations, or presentation-only horizontal figure regeneration."""
import sys
from pathlib import Path


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parent
    if '--figure-only' in arguments:
        from src.experiments.ablation_r2_horizontal_plot import main as redraw
        return redraw(root, [a for a in arguments if a != '--figure-only'])
    from src.experiments.texcup_ablation_r2 import main as ablations
    return ablations(root, arguments)


if __name__ == '__main__':
    raise SystemExit(main())
