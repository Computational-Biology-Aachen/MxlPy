# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Build the full graph (code + capabilities + planned + issues) with caching."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .capabilities import apply_capabilities
from .extract import Resolver, extract_code
from .issues import derive_blocks
from .lint import lint
from .model import Graph
from .planned import apply_stubs, load_stubs
from .skeleton import apply_skeleton

__all__ = ["BuildReport", "ROOT", "SCHEMA_VERSION", "build", "ensure", "source_hash"]

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 2


@dataclass
class BuildReport:
    """Validation results of a build."""

    errors: list[str] = field(default_factory=list)
    implemented: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """No errors and no implemented-but-still-planned symbols."""
        return not self.errors and not self.implemented


def _sources(root: Path) -> list[Path]:
    files = [
        *(root / "src" / "mxlpy").rglob("*.py"),
        *(root / "tests").rglob("*.py"),
        *(root / "docs").glob("*.ipynb"),
        *(root / "graph" / "planned").glob("*.pyi"),
        *Path(__file__).parent.glob("*.py"),
    ]
    cap = root / "graph" / "capabilities.yaml"
    if cap.exists():
        files.append(cap)
    return sorted(files)


def source_hash(root: Path = ROOT) -> str:
    """Hash of every input of the graph."""
    h = hashlib.sha256(str(SCHEMA_VERSION).encode())
    for f in _sources(root):
        h.update(
            str(f.relative_to(root) if f.is_relative_to(root) else f.name).encode()
        )
        h.update(f.read_bytes())
    return h.hexdigest()


def build(root: Path = ROOT) -> tuple[Graph, BuildReport]:
    """Extract and validate the graph of the repository at `root`."""
    g, idx = extract_code(root)
    res = Resolver(g, idx)
    report = BuildReport()
    planned_dir = root / "graph" / "planned"
    if planned_dir.exists():
        stub_result = apply_stubs(g, res, load_stubs(planned_dir, root))
        report.errors.extend(stub_result.errors)
        report.implemented.extend(stub_result.implemented)
    # Skeleton code (`todo(N)` / `@planned(N)`) before capabilities, so capabilities
    # provided only by skeletons count as planned, not implemented.
    report.errors.extend(apply_skeleton(g, root / "src"))
    cap = root / "graph" / "capabilities.yaml"
    if cap.exists():
        report.errors.extend(apply_capabilities(g, res, cap))
    g.prune_dangling()
    derive_blocks(g)
    counts: dict[str, Any] = {}
    for n in g.nodes.values():
        counts[f"{n.kind}:{n.status}"] = counts.get(f"{n.kind}:{n.status}", 0) + 1
    g.meta = {
        "schema": SCHEMA_VERSION,
        "source_hash": source_hash(root),
        "counts": dict(sorted(counts.items())),
        "errors": report.errors,
        "implemented": report.implemented,
        "lint": lint(g),
    }
    return g, report


def ensure(root: Path = ROOT, out: Path | None = None) -> tuple[Graph, BuildReport]:
    """Read the cached graph if its sources are unchanged, else rebuild + write it."""
    out = out or root / "graph" / "build" / "graph.json"
    if out.exists():
        data = json.loads(out.read_text())
        if data.get("meta", {}).get("source_hash") == source_hash(root):
            g = Graph.from_json(data)
            return g, BuildReport(
                g.meta.get("errors", []), g.meta.get("implemented", [])
            )
    g, report = build(root)
    g.write(out)
    return g, report
