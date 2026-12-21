"""Filesystem layout only; no detector/calibration/evaluation calculations."""
from pathlib import Path

OUTPUT_RELATIVE = Path('outputs') / 'supplementary_r2'


def output_root(root):
    return Path(root).resolve() / OUTPUT_RELATIVE


def candidate_runs(root, pattern):
    """Discover new grouped runs and verified legacy runs without moving either."""
    root=Path(root).resolve()
    paths=set()
    for folder in (output_root(root),root/'outputs'):
        paths.update(p for p in folder.glob(pattern) if p.is_dir())
    return sorted(paths,key=lambda p:(p.name,str(p)),reverse=True)
