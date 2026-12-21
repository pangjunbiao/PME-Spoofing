"""Compatibility command: forwards the previous mechanism entry point to V2."""
from pathlib import Path
from src.experiments.mechanism_validation_v2 import main
if __name__=='__main__':raise SystemExit(main(Path(__file__).resolve().parent))
