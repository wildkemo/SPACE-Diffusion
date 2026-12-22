"""Standalone entry point for exporting furnished floorplans to 3ds Max-ready glTF 2.0: `python export_glb.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from glb_export.cli import main

if __name__ == "__main__":
    main()
