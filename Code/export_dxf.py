"""Standalone entry point for converting generated floorplan JSONs to CAD DXF: `python export_dxf.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cad_export.cli import main

if __name__ == "__main__":
    main()
