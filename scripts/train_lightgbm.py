"""Train the global LightGBM baseline and export 2025 validation results."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.lightgbm_baseline import main

if __name__ == "__main__":
    main()
