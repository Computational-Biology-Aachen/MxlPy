# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Naming / typing convention lint over public code and planned APIs.

Rules (findings are keyed so a baseline can absorb today's state):

- `type-names`: one mxlpy type is passed under different parameter names
  (key = type, variants = parameter names).
- `name-types`: one parameter name carries different annotations
  (key = parameter name, variants = normalised annotations; one-letter names,
  usually math symbols, are skipped).
- `return-types`: public functions of the same name return different types
  (key = function name, variants = normalised return annotations).

`graph/lint-baseline.json` stores `{rule: {key: [variants]}}`; a finding is new
when its key is new or it has a variant the baseline lacks.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from .model import Graph

__all__ = ["lint", "new_findings", "normalise", "read_baseline", "write_baseline"]

_MIN_VARIANTS = 2
_SKIP_PARAMS = frozenset({"self", "cls", "args", "kwargs"})
_DOTTED = re.compile(r"\b(?:[A-Za-z_]\w*\.)+([A-Za-z_]\w*)")
_OPTIONAL = re.compile(r"^Optional\[(.*)\]$")


def normalise(annotation: str | None) -> str | None:
    """Drop quotes, spaces, module prefixes and `| None`; sort union members."""
    if not annotation:
        return None
    s = annotation.replace('"', "").replace("'", "").replace(" ", "")
    s = _DOTTED.sub(r"\1", s)
    m = _OPTIONAL.match(s)
    if m:
        s = m.group(1)
    parts = sorted({p for p in _split_union(s) if p != "None"})
    return "|".join(parts) if parts else None


def _split_union(s: str) -> list[str]:
    """Top-level members of `A|B[C|D]|E`."""
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "|" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def _owner(g: Graph, nid: str) -> str:
    n = g.nodes[nid]
    return f"{n.name} (planned)" if n.status == "planned" else n.name


def lint(g: Graph) -> list[dict[str, Any]]:
    """All findings, sorted by rule and key."""
    type_names = {
        n.id.rsplit(".", 1)[-1]
        for n in g.nodes.values()
        if n.kind in ("class", "type_alias") and not n.private
    }
    by_type: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    by_name: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    by_ret: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for n in g.nodes.values():
        if n.kind not in ("function", "method") or n.params is None:
            continue
        if n.private or n.id.rsplit(".", 1)[-1].startswith("_"):
            continue
        owner = _owner(g, n.id)
        for p in n.params:
            if (
                p.name in _SKIP_PARAMS
                or len(p.name) == 1
                or p.kind.startswith("variadic")
            ):
                continue
            ann = normalise(p.annotation)
            if ann is None:
                continue
            by_name[p.name][ann].append(owner)
            if ann in type_names:
                by_type[ann][p.name].append(owner)
        if n.kind == "function":
            ret = normalise(n.returns)
            if ret:
                by_ret[n.id.rsplit(".", 1)[-1]][ret].append(owner)
    findings = []
    for rule, table in (
        ("type-names", by_type),
        ("name-types", by_name),
        ("return-types", by_ret),
    ):
        for key in sorted(table):
            variants = table[key]
            if len(variants) < _MIN_VARIANTS:
                continue
            findings.append(
                {
                    "rule": rule,
                    "key": key,
                    "variants": {
                        v: sorted(owners) for v, owners in sorted(variants.items())
                    },
                }
            )
    return findings


def read_baseline(path: Path) -> dict[str, dict[str, list[str]]]:
    """Baseline `{rule: {key: [variants]}}` (empty if missing)."""
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def write_baseline(path: Path, findings: list[dict[str, Any]]) -> None:
    """Store the current findings as the baseline."""
    data: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for f in findings:
        data[f["rule"]][f["key"]] = sorted(f["variants"])
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def new_findings(
    findings: list[dict[str, Any]], baseline: dict[str, dict[str, list[str]]]
) -> list[dict[str, Any]]:
    """Findings with a key or variant missing from the baseline."""
    out = []
    for f in findings:
        known = set(baseline.get(f["rule"], {}).get(f["key"], []))
        new = sorted(set(f["variants"]) - known)
        if new and (known or len(f["variants"]) >= _MIN_VARIANTS):
            out.append({**f, "new_variants": new})
    return out
