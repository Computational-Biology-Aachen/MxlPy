# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Standalone viewer page (`graph.py serve`) and the docs snapshot.

The standalone page inlines the graph, the viewer and its libraries so it works
from `file://` and offline once the libraries are cached in `graph/build/vendor/`.
The libraries are verified against the same SRI hashes as the docs page uses.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import urllib.request
from typing import TYPE_CHECKING

from .build import ROOT

if TYPE_CHECKING:
    from pathlib import Path

    from .model import Graph

__all__ = ["ASSETS", "REPO_URL", "VENDOR", "write_snapshot", "write_standalone"]

ASSETS = ROOT / "docs" / "assets" / "graph"
VENDOR = ROOT / "graph" / "build" / "vendor"
REPO_URL = "https://github.com/Computational-Biology-Aachen/MxlPy"
_LIB = re.compile(
    r'src: "(https://cdn\.jsdelivr\.net/[^"]+)",\s*integrity: "(sha384-[^"]+)"'
)


def _vendored() -> list[str]:
    """Library sources, downloaded once and checked against their SRI hash."""
    VENDOR.mkdir(parents=True, exist_ok=True)
    out = []
    for url, integrity in _LIB.findall((ASSETS / "viewer.js").read_text()):
        path = VENDOR / url.rsplit("/", 1)[1]
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310
                path.write_bytes(r.read())
        digest = (
            "sha384-"
            + base64.b64encode(hashlib.sha384(path.read_bytes()).digest()).decode()
        )
        if digest != integrity:
            path.unlink()
            msg = f"{url}: integrity mismatch"
            raise RuntimeError(msg)
        out.append(path.read_text())
    return out


def _script(code: str) -> str:
    return "<script>\n" + code.replace("</script", "<\\/script") + "\n</script>"


def write_standalone(g: Graph, out: Path | None = None) -> Path:
    """Write the self-contained viewer page and return its path."""
    out = out or ROOT / "graph" / "build" / "viewer.html"
    data = json.dumps(g.to_json(compact=True), separators=(",", ":"))
    scripts = [
        *_vendored(),
        f"globalThis.MXLGRAPH_DATA = {data};",
        (ASSETS / "core.js").read_text(),
        (ASSETS / "viewer.js").read_text(),
    ]
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MxlPy graph</title>
<style>
:root {{ color-scheme: light dark; }}
body {{
  --md-default-fg-color: #1f2328; --md-default-fg-color--light: #57606a;
  --md-default-fg-color--lightest: #d0d7de; --md-default-bg-color: #fff;
  --md-code-bg-color: #f6f8fa; --md-primary-fg-color: #00796b; --md-accent-fg-color: #e0a526;
  margin: 0; padding: 1rem; font-family: system-ui, sans-serif; font-size: 16px;
  color: var(--md-default-fg-color); background: var(--md-default-bg-color);
}}
@media (prefers-color-scheme: dark) {{
  body {{
    --md-default-fg-color: #e6edf3; --md-default-fg-color--light: #9198a1;
    --md-default-fg-color--lightest: #3d444d; --md-default-bg-color: #0d1117;
    --md-code-bg-color: #161b22; --md-primary-fg-color: #4db6ac;
  }}
}}
.md-button {{ font: inherit; cursor: pointer; color: var(--md-default-fg-color);
  background: transparent; border: 1px solid var(--md-default-fg-color--lightest); border-radius: 0.2rem; }}
.md-button--primary {{ background: var(--md-primary-fg-color); color: var(--md-default-bg-color); }}
a {{ color: var(--md-primary-fg-color); }}
{(ASSETS / "viewer.css").read_text()}
</style>
</head>
<body>
<h1 style="font-size:1.2rem;margin:0 0 .5rem">MxlPy dependency graph</h1>
<div id="mxlgraph" data-repo="{REPO_URL}"></div>
{chr(10).join(_script(s) for s in scripts)}
</body>
</html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out


def write_snapshot(g: Graph, out: Path) -> None:
    """Compact graph JSON for the docs page."""
    g.write(out, compact=True)
