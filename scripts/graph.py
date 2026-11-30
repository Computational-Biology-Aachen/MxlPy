# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Typed dependency graph + capability map of MxlPy; see `scripts/mxlgraph`.

uv run python scripts/graph.py --help
"""

import sys

from mxlgraph.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
