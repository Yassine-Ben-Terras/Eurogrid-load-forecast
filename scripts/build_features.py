"""Build only the training and validation feature partitions."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.features import main

if __name__ == "__main__":
    main()
