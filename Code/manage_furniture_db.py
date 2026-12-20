"""Standalone entry point for managing/querying the PostgreSQL furniture DB: `python Code/furniture_db.py ...`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from furniture_db.cli import main

if __name__ == "__main__":
    main()
