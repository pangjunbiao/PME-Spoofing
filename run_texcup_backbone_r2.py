"""Frozen MLP/CfC B-setting replay; no training or architecture search."""
from pathlib import Path
from src.experiments.backbone_r2 import main

if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parent))
