"""Standalone entry point for generating floorplans from custom specs: `python infer.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from condiffplan.infer import main

if __name__ == "__main__":
    main()
