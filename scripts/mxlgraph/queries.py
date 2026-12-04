# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Named graph queries.

The same semantics are implemented in `docs/assets/graph/core.js` for the viewer;
`tests/test_graph_tool.py` checks both against `tests/assets/graph/queries.json`.
`planned` (what an issue still has to implement) is command line only.

Traversal follows the chosen edge types; a capability node passes on to its
providers (deps) or from its providers to its requirers (rdeps), so "X requires
capability C" makes X depend on whatever provides C.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .model import DEP_EDGES, EDGE_TYPES, Edge, Graph

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "IMPACT_EDGES",
    "Index",
    "deps",
    "impact",
    "missing",
    "node_info",
    "parse_edges",
    "path",
    "planned",
    "rdeps",
    "resolve",
    "untested",
]

IMPACT_EDGES = tuple(e for e in DEP_EDGES if e != "imports")
_CALLABLE = ("function", "method", "class")


def _edict(e: Edge) -> dict[str, Any]:
    d: dict[str, Any] = {"source": e.source, "target": e.target, "type": e.type}
    if e.role:
        d["role"] = e.role
    return d


@dataclass
class Index:
    """Adjacency lists over a graph."""

    g: Graph
    out: dict[str, list[Edge]]
    inc: dict[str, list[Edge]]

    @classmethod
    def build(cls, g: Graph) -> Index:
        """Index all edges of `g`."""
        out: dict[str, list[Edge]] = defaultdict(list)
        inc: dict[str, list[Edge]] = defaultdict(list)
        for e in g.edges:
            out[e.source].append(e)
            inc[e.target].append(e)
        return cls(g, out, inc)

    def step_out(self, n: str, edges: frozenset[str]) -> Iterable[tuple[str, Edge]]:
        """Dependencies of `n` along `edges` (capabilities pass to providers)."""
        for e in self.out.get(n, ()):
            if e.type in edges:
                yield e.target, e
        if "requires_capability" in edges and self.g.nodes[n].kind == "capability":
            for e in self.inc.get(n, ()):
                if e.type == "provides":
                    yield e.source, e

    def step_in(self, n: str, edges: frozenset[str]) -> Iterable[tuple[str, Edge]]:
        """Dependents of `n` along `edges` (providers pass to requirers)."""
        for e in self.inc.get(n, ()):
            if e.type in edges:
                yield e.source, e
        if "requires_capability" in edges:
            for e in self.out.get(n, ()):
                if e.type == "provides":
                    yield e.target, e


def parse_edges(spec: str | None, default: Iterable[str] = DEP_EDGES) -> frozenset[str]:
    """Comma-separated edge types (`all` = every type)."""
    if not spec:
        return frozenset(default)
    if spec == "all":
        return frozenset(EDGE_TYPES)
    types = frozenset(s.strip() for s in spec.split(",") if s.strip())
    unknown = types - set(EDGE_TYPES)
    if unknown:
        msg = f"unknown edge types: {', '.join(sorted(unknown))}"
        raise ValueError(msg)
    return types


def resolve(g: Graph, query: str) -> list[str]:
    """Node ids matching `query`: id, alias, display name, `#N`, or unique dotted suffix."""
    q = query.strip()
    if q.startswith("#") and q[1:].isdigit():
        q = f"issue:{q[1:]}"
    if q.isdigit() and f"issue:{q}" in g.nodes:
        return [f"issue:{q}"]
    for cand in (q, f"mxlpy.{q}", f"cap:{q}"):
        if cand in g.nodes:
            return [cand]
    exact = sorted(
        n.id
        for n in g.nodes.values()
        if n.name == q or q in n.aliases or f"mxlpy.{q}" in n.aliases
    )
    if exact:
        return exact
    suffix = "." + q
    return sorted(
        n.id
        for n in g.nodes.values()
        if n.id.endswith(suffix)
        or n.name.endswith(suffix)
        or any(a.endswith(suffix) for a in n.aliases)
    )


def _status_ok(g: Graph, n: str, status: str) -> bool:
    if status == "all":
        return True
    node = g.nodes[n]
    if node.kind in ("capability", "issue"):
        return True
    return node.status == status


def _bfs(
    idx: Index,
    start: str,
    edges: frozenset[str],
    depth: int | None,
    *,
    reverse: bool,
) -> tuple[dict[str, int], list[Edge]]:
    dist = {start: 0}
    used: list[Edge] = []
    todo = deque([start])
    step = idx.step_in if reverse else idx.step_out
    while todo:
        n = todo.popleft()
        if depth is not None and dist[n] >= depth:
            continue
        for m, e in step(n, edges):
            if m not in idx.g.nodes:
                continue
            used.append(e)
            if m not in dist:
                dist[m] = dist[n] + 1
                todo.append(m)
    return dist, used


def _result(
    idx: Index, start: str, dist: dict[str, int], used: list[Edge], status: str
) -> dict[str, Any]:
    keep = {n for n in dist if n != start and _status_ok(idx.g, n, status)}
    nodes = sorted(keep, key=lambda n: (dist[n], n))
    allowed = keep | {start}
    edges = sorted(
        {
            (e.source, e.target, e.type, e.role or "")
            for e in used
            if e.source in allowed and e.target in allowed
        }
    )
    return {
        "root": start,
        "nodes": [{"id": n, "depth": dist[n]} for n in nodes],
        "edges": [
            {
                k: v
                for k, v in zip(("source", "target", "type", "role"), e, strict=True)
                if v
            }
            for e in edges
        ],
    }


def deps(
    idx: Index,
    node: str,
    edges: frozenset[str] = frozenset(DEP_EDGES),
    depth: int | None = 1,
    status: str = "all",
) -> dict[str, Any]:
    """What `node` depends on."""
    dist, used = _bfs(idx, node, edges, depth, reverse=False)
    return _result(idx, node, dist, used, status)


def rdeps(
    idx: Index,
    node: str,
    edges: frozenset[str] = frozenset(DEP_EDGES),
    depth: int | None = 1,
    status: str = "all",
) -> dict[str, Any]:
    """What depends on `node`."""
    dist, used = _bfs(idx, node, edges, depth, reverse=True)
    return _result(idx, node, dist, used, status)


def impact(idx: Index, node: str, status: str = "all") -> dict[str, Any]:
    """Transitive dependents of `node` (code + planned) plus the tests / notebooks to rerun."""
    dist, used = _bfs(idx, node, frozenset(IMPACT_EDGES), None, reverse=True)
    res = _result(idx, node, dist, used, status)
    affected = set(dist)
    tests: set[str] = set()
    notebooks: set[str] = set()
    for n in affected:
        for e in idx.out.get(n, ()):
            if e.type == "tested_by":
                tests.add(e.target)
            elif e.type == "documented_in":
                notebooks.add(e.target)
    res["tests"] = sorted(tests)
    res["notebooks"] = sorted(notebooks)
    return res


def path(
    idx: Index, a: str, b: str, edges: frozenset[str] = frozenset(DEP_EDGES)
) -> dict[str, Any]:
    """Shortest directed dependency path from `a` to `b` (empty if none)."""
    prev: dict[str, tuple[str, Edge] | None] = {a: None}
    todo = deque([a])
    while todo:
        n = todo.popleft()
        if n == b:
            break
        for m, e in idx.step_out(n, edges):
            if m not in prev and m in idx.g.nodes:
                prev[m] = (n, e)
                todo.append(m)
    if b not in prev:
        return {"root": a, "nodes": [], "edges": []}
    chain: list[str] = [b]
    used: list[Edge] = []
    cur = b
    while (p := prev[cur]) is not None:
        cur, e = p
        used.append(e)
        chain.append(cur)
    chain.reverse()
    used.reverse()
    return {
        "root": a,
        "nodes": [{"id": n, "depth": i} for i, n in enumerate(chain) if n != a],
        "edges": [_edict(e) for e in used],
    }


def missing(idx: Index, target: str) -> dict[str, Any]:
    """Capabilities the planned work behind `target` needs but nothing in code provides.

    `target` is an issue (all its planned symbols) or a node. The closure follows
    dependency edges through planned nodes only.
    """
    g = idx.g
    if g.nodes[target].kind == "issue":
        start = [e.source for e in idx.inc.get(target, ()) if e.type == "part_of"]
    else:
        start = [target]
    seen = set(start)
    todo = list(start)
    caps: dict[str, set[str]] = defaultdict(set)
    edges = frozenset(e for e in DEP_EDGES if e != "requires_capability")
    while todo:
        n = todo.pop()
        for e in idx.out.get(n, ()):
            if (
                e.type == "requires_capability"
                and g.nodes[e.target].status != "implemented"
            ):
                caps[e.target].add(n)
            elif (
                e.type in edges
                and e.target not in seen
                and g.nodes[e.target].status == "planned"
            ):
                seen.add(e.target)
                todo.append(e.target)
    rows = []
    for c in sorted(caps):
        providers = sorted(e.source for e in idx.inc.get(c, ()) if e.type == "provides")
        issues = sorted(
            {g.nodes[p].issue for p in providers if g.nodes[p].issue is not None}  # type: ignore[misc]
        )
        rows.append(
            {
                "capability": c,
                "status": g.nodes[c].status,
                "providers": providers,
                "issues": issues,
                "required_by": sorted(caps[c]),
            }
        )
    return {"root": target, "missing": rows}


def planned(idx: Index, target: str) -> list[dict[str, Any]]:
    """Symbols still planned for issue `target` (stub symbols + skeleton code).

    `partial` marks existing code that plans only a part (a `todo(N)` guard for a
    new parameter / branch). An issue is implemented when this list is empty.
    """
    g = idx.g
    rows = []
    for e in idx.inc.get(target, ()):
        if e.type != "part_of":
            continue
        n = g.nodes[e.source]
        rows.append(
            {
                "id": n.id,
                "kind": n.kind,
                "where": "stub" if (n.file or "").endswith(".pyi") else "code",
                "partial": n.status != "planned",
                "file": n.file,
                "line": n.line,
            }
        )
    return sorted(rows, key=lambda r: (r["file"] or "", r["line"] or 0, r["id"]))


def untested(
    idx: Index, prefix: str = "", *, include_private: bool = False
) -> list[str]:
    """Code functions / methods / classes without a `tested_by` edge."""
    out = []
    for n in idx.g.nodes.values():
        if n.status != "code" or n.kind not in _CALLABLE:
            continue
        if n.private and not include_private:
            continue
        last = n.id.rsplit(".", 1)[-1]
        if last.startswith("__") or (last.startswith("_") and not include_private):
            continue
        if prefix and not (n.id.startswith(prefix) or n.name.startswith(prefix)):
            continue
        if not any(e.type == "tested_by" for e in idx.out.get(n.id, ())):
            out.append(n.id)
    return sorted(out)


def node_info(idx: Index, node: str) -> dict[str, Any]:
    """Details of one node plus its edge counts by type and direction."""
    n = idx.g.nodes[node]
    counts: dict[str, int] = defaultdict(int)
    for e in idx.out.get(node, ()):
        counts[f"out:{e.type}"] += 1
    for e in idx.inc.get(node, ()):
        counts[f"in:{e.type}"] += 1
    return {
        "id": n.id,
        "kind": n.kind,
        "status": n.status,
        "name": n.name,
        "aliases": n.aliases,
        "file": n.file,
        "line": n.line,
        "signature": n.signature(),
        "doc": n.doc,
        "issue": n.issue,
        "labels": n.labels,
        "edges": dict(sorted(counts.items())),
    }
