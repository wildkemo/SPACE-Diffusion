"""Standalone entry point for assembling furnished floorplan SVGs: `python assemble_furnished.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from room_rep.cli import assemble_main

if __name__ == "__main__":
    assemble_main()
