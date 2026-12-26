"""Run the encoder-only Transformer on the full development cohort."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.train_neural import main

if __name__ == "__main__":
    main("Transformer")
