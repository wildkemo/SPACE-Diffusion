"""Standalone entry point for extracting per-room metric descriptions: `python extract_rooms.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from room_rep.cli import extract_main

if __name__ == "__main__":
    extract_main()
