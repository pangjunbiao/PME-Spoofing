"""Run the complete GSD grid without replacing the project's main.py."""
import os
import sys
from pathlib import Path

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
sys.dont_write_bytecode = True

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    from src.experiments.gsd_joint_search import main
    raise SystemExit(main(Path(__file__).resolve().parent))
