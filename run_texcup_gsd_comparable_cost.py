"""Full experiment by default; optional saved-result matrix refresh."""
from pathlib import Path
import sys

if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    if '--replot-only' in sys.argv[1:]:
        from src.experiments.gsd_cost_replot import main
        raise SystemExit(main(root))
    from src.experiments.gsd_comparable_cost import main
    raise SystemExit(main(root))
