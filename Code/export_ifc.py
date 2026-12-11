"""Standalone entry point for converting generated floorplan JSONs to BIM IFC4: `python export_ifc.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ifc_export.cli import main

if __name__ == "__main__":
    main()
