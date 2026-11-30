# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Issue dependencies derived from the planned APIs.

Issue Y blocks issue X when a planned symbol of X
- requires a capability that has no code provider and is provided by a planned
  symbol of Y (or by Y itself, `issue:` in the capability catalogue), or
- uses / calls / inherits a planned symbol of Y.

`gh_blocked_by` fetches GitHub's "blocked by" links (manual use only, never CI).
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from typing import TYPE_CHECKING

from .model import Edge, Graph

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "derive_blocks",
    "gh_blocked_by",
    "issue_pairs",
    "mermaid",
    "transitive_reduction",
]

_STRUCTURAL = ("uses_type", "calls", "inherits", "implements")


def _issue_of(g: Graph, node_id: str) -> int | None:
    n = g.nodes.get(node_id)
    if n is None or n.status != "planned" or n.kind == "capability":
        return None
    return n.issue


def derive_blocks(g: Graph) -> None:
    """Add derived `blocks` edges (role="derived") between issue nodes."""
    providers: dict[str, set[int]] = defaultdict(set)
    for e in g.edges:
        if e.type == "provides" and e.target in g.nodes:
            if g.nodes[e.target].status == "implemented":
                continue
            i = _issue_of(g, e.source)
            if i is not None:
                providers[e.target].add(i)
    derived: set[tuple[int, int]] = set()
    for e in list(g.edges):
        x = _issue_of(g, e.source)
        if x is None or g.nodes[e.source].kind == "issue":
            continue
        if e.type == "requires_capability":
            for y in providers.get(e.target, ()):
                if y != x:
                    derived.add((y, x))
        elif e.type in _STRUCTURAL:
            y = _issue_of(g, e.target)
            if y is not None and y != x:
                derived.add((y, x))
    for y, x in sorted(derived):
        if f"issue:{y}" in g.nodes and f"issue:{x}" in g.nodes:
            g.add_edge(
                Edge(
                    f"issue:{y}",
                    f"issue:{x}",
                    "blocks",
                    role="derived",
                    status="planned",
                )
            )


def issue_pairs(g: Graph, role: str) -> set[tuple[int, int]]:
    """`(blocker, blocked)` pairs of `blocks` edges with `role`."""
    return {
        (g.nodes[e.source].issue, g.nodes[e.target].issue)  # type: ignore[misc]
        for e in g.edges
        if e.type == "blocks" and e.role == role
    }


def transitive_reduction(pairs: Iterable[tuple[int, int]]) -> set[tuple[int, int]]:
    """Drop `a -> c` when `a -> ... -> c` exists through other edges."""
    pairs = set(pairs)
    succ: dict[int, set[int]] = defaultdict(set)
    for a, b in pairs:
        succ[a].add(b)

    def reachable(a: int, skip: tuple[int, int]) -> set[int]:
        seen: set[int] = set()
        todo = [b for b in succ[a] if (a, b) != skip]
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            todo.extend(succ[n])
        return seen

    return {(a, b) for a, b in pairs if b not in reachable(a, (a, b))}


def mermaid(g: Graph) -> str:
    """Mermaid `graph TD` of issue links.

    Solid: derived from the planned APIs (transitively reduced). Dashed: declared
    in a stub (`Blocked-by:`) but not implied by the derived links, e.g. done
    prerequisites or soft dependencies.
    """
    derived = issue_pairs(g, "derived")
    pairs = transitive_reduction(derived)
    closure = set(derived)
    changed = True
    while changed:
        new = {(a, d) for a, b in closure for c, d in closure if b == c} - closure
        changed = bool(new)
        closure |= new
    declared = sorted(issue_pairs(g, "declared") - closure)
    issues = sorted(
        {n.issue for n in g.nodes.values() if n.kind == "issue" and n.issue is not None}
    )
    lines = ["```mermaid", "graph TD"]
    for i in issues:
        label = g.nodes[f"issue:{i}"].name.replace('"', "'")
        lines.append(f'    I{i}["{label}"]')
    lines.append("")
    lines.extend(f"    I{a} --> I{b}" for a, b in sorted(pairs))
    lines.extend(f"    I{a} -.-> I{b}" for a, b in declared)
    lines.append("```")
    return "\n".join(lines)


def gh_blocked_by(repo: str, issues: Iterable[int]) -> set[tuple[int, int]]:
    """GitHub "blocked by" links as `(blocker, blocked)` pairs (needs `gh`)."""
    owner, name = repo.split("/")
    pairs: set[tuple[int, int]] = set()
    for i in issues:
        query = (
            "query($o:String!,$n:String!,$i:Int!){repository(owner:$o,name:$n)"
            "{issue(number:$i){blockedBy(first:50){nodes{number}}}}}"
        )
        out = subprocess.run(  # noqa: S603  (fixed `gh` command)
            [  # noqa: S607  (`gh` from PATH, like the other repo scripts)
                "gh",
                "api",
                "graphql",
                "-f",
                f"query={query}",
                "-F",
                f"o={owner}",
                "-F",
                f"n={name}",
                "-F",
                f"i={i}",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        issue = json.loads(out)["data"]["repository"]["issue"]
        if issue is None:
            continue
        pairs.update((b["number"], i) for b in issue["blockedBy"]["nodes"])
    return pairs
