"""Single entry point for the staged PME-GSD experiment project."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
# Small deterministic frozen matrix operations avoid nested BLAS thread overhead.
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    if sys.argv[1:2] == ["--supplement-reliability"]:
        from src.experiments.supplement_reliability import main as supplement_reliability
        return supplement_reliability(PROJECT_ROOT, sys.argv[2:])
    if sys.argv[1:2] == ["--supplement-robustness"]:
        from src.experiments.supplement_robustness import main as supplement_robustness
        return supplement_robustness(PROJECT_ROOT, sys.argv[2:])
    if sys.argv[1:2] == ["--supplement-mechanism"]:
        from src.experiments.supplement_mechanism_causality import main as supplement_mechanism
        return supplement_mechanism(PROJECT_ROOT, sys.argv[2:])
    if sys.argv[1:2] == ["--computational-cost"]:
        from src.experiments.computational_cost import main as computational_cost
        return computational_cost(PROJECT_ROOT, sys.argv[2:])
    if sys.argv[1:2] == ["--paper-evidence"]:
        from src.experiments.paper_mechanism_conditions import main as paper_evidence
        return paper_evidence(PROJECT_ROOT, sys.argv[2:])
    if sys.argv[1:2] == ["--plot-sensitivity"]:
        from src.experiments.sensitivity_figure import main as plot_sensitivity
        return plot_sensitivity(PROJECT_ROOT, sys.argv[2:])
    # Do not import the empty modules belonging to later implementation stages.
    from src.pipeline import run_project
    return run_project(PROJECT_ROOT, sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
