# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""mkdocs hook writing the dependency graph snapshot for `dev/graph.md`.

Builds (or reuses the cached) graph of `scripts/mxlgraph` and writes its compact
JSON next to the page, so every docs version carries the graph of its release
including the planned APIs at that time.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).parent))

from mxlgraph.build import ensure
from mxlgraph.viewer import write_snapshot

__all__ = ["on_post_build"]

if TYPE_CHECKING:
    from mkdocs.config.defaults import MkDocsConfig


def on_post_build(config: MkDocsConfig) -> None:
    """Write `dev/graph.json` into the built site."""
    g, _ = ensure()
    write_snapshot(g, Path(config["site_dir"]) / "dev" / "graph.json")
