"""Write a mechanical coverage report for the acquisition gate."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edf.coverage import main

if __name__ == "__main__":
    sys.exit(main())
