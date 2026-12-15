"""Standalone entry point for launching the 3D floorplan viewer/editor: `python view_3d.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from viewer_3d.cli import main

if __name__ == "__main__":
    main()
