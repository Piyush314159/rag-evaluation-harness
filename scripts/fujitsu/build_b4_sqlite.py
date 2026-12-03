"""Rebuild the B4 fixture database from a project checkout."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from agent.b4.seed import main

    main()
