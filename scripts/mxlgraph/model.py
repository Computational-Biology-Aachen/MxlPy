# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Nodes, edges and the graph container, plus JSON (de)serialisation.

Node ids are dotted paths: canonical code paths (`mxlpy.identify._fisher.fisher_information`),
public paths for planned APIs (`mxlpy.design.Candidate`), `cap:<id>` for capabilities,
`issue:<n>` for issues, `test:<file>::<name>` for tests, `nb:<file>` for notebooks.
Public import paths of a code node are kept in `aliases`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

__all__ = [
    "DEP_EDGES",
    "EDGE_TYPES",
    "Edge",
    "Graph",
    "NODE_KINDS",
    "Node",
    "Param",
]

NODE_KINDS = (
    "module",
    "class",
    "function",
    "method",
    "type_alias",
    "capability",
    "issue",
    "test",
    "notebook",
)

EDGE_TYPES = (
    "contains",
    "imports",
    "calls",
    "uses_type",
    "inherits",
    "implements",
    "provides",
    "requires_capability",
    "tested_by",
    "documented_in",
    "part_of",
    "blocks",
)

# Edges along which "A depends on B" (deps / rdeps / impact default)
DEP_EDGES = (
    "calls",
    "uses_type",
    "inherits",
    "implements",
    "requires_capability",
    "imports",
)


@dataclass(slots=True)
class Param:
    """One parameter of a function signature."""

    name: str
    annotation: str | None = None
    default: str | None = None
    kind: str = "positional or keyword"


@dataclass(slots=True)
class Node:
    """A graph node.

    `status` is `code` (exists in `src/`), `planned` (only in a stub under
    `graph/planned/`) or, for capabilities, `implemented` / `planned` / `none`
    depending on its providers.
    """

    id: str
    kind: str
    status: str = "code"
    name: str = ""
    private: bool = False
    aliases: list[str] = field(default_factory=list)
    file: str | None = None
    line: int | None = None
    params: list[Param] | None = None
    returns: str | None = None
    doc: str | None = None
    issue: int | None = None
    labels: list[str] = field(default_factory=list)

    def signature(self) -> str | None:
        """Render the signature as one line, or None for non-callables."""
        if self.params is None:
            return None
        parts: list[str] = []
        seen_kw_only = False
        for p in self.params:
            prefix = ""
            if p.kind == "variadic positional":
                prefix = "*"
                seen_kw_only = True
            elif p.kind == "variadic keyword":
                prefix = "**"
            elif p.kind == "keyword-only" and not seen_kw_only:
                parts.append("*")
                seen_kw_only = True
            s = f"{prefix}{p.name}"
            if p.annotation:
                s += f": {p.annotation}"
            if p.default is not None:
                s += f" = {p.default}"
            parts.append(s)
        ret = f" -> {self.returns}" if self.returns else ""
        return f"({', '.join(parts)}){ret}"


@dataclass(slots=True, frozen=True)
class Edge:
    """A typed, directed edge `source -[type]-> target`."""

    source: str
    target: str
    type: str
    role: str | None = None
    confidence: str = "high"
    status: str = "code"


@dataclass
class Graph:
    """Nodes + edges with adjacency indices."""

    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    _edge_set: set[Edge] = field(default_factory=set, repr=False)

    def add_node(self, node: Node) -> Node:
        """Add `node` unless a node with its id exists; return the stored node."""
        return self.nodes.setdefault(node.id, node)

    def add_edge(self, edge: Edge) -> None:
        """Add `edge` (deduplicated; self loops dropped)."""
        if edge.source == edge.target or edge in self._edge_set:
            return
        self._edge_set.add(edge)
        self.edges.append(edge)

    def remove_node(self, node_id: str) -> None:
        """Remove a node and its edges."""
        self.nodes.pop(node_id, None)
        self.edges = [e for e in self.edges if node_id not in (e.source, e.target)]
        self._edge_set = set(self.edges)

    def out_edges(self, node_id: str) -> Iterable[Edge]:
        """Edges starting at `node_id` (linear scan; use `queries.Index` for many)."""
        return (e for e in self.edges if e.source == node_id)

    def prune_dangling(self) -> None:
        """Drop edges whose endpoints are not nodes."""
        self.edges = [
            e for e in self.edges if e.source in self.nodes and e.target in self.nodes
        ]
        self._edge_set = set(self.edges)

    def to_json(self, *, compact: bool = False) -> dict[str, Any]:
        """Node-link JSON, sorted for deterministic output.

        `compact` (docs snapshot, viewer) drops structured params and encodes edges
        as `[source index, target index, type index, role?, "p" if planned?]` with
        `edge_types` listing the types; `core.js` decodes it.
        """
        nodes = []
        order = sorted(self.nodes.values(), key=lambda n: n.id)
        for n in order:
            d = asdict(n)
            d["signature"] = n.signature()
            if compact:
                d.pop("params", None)
                # derivable fields, restored by core.js `decode`
                if n.name in (n.id.removeprefix("mxlpy."), n.id.removeprefix("test:")):
                    d.pop("name")
                if n.kind == "test":
                    d.pop("file")
            nodes.append(
                {
                    k: v
                    for k, v in d.items()
                    if v not in (None, "", False) and (v != [] or k == "params")
                }
            )
        if compact:
            pos = {n.id: i for i, n in enumerate(order)}
            types = {t: i for i, t in enumerate(EDGE_TYPES)}
            rows: list[list[Any]] = []
            for e in sorted(
                self.edges, key=lambda e: (pos[e.source], e.type, pos[e.target])
            ):
                row: list[Any] = [pos[e.source], pos[e.target], types[e.type]]
                if e.role or e.status != "code":
                    row.append(e.role or 0)
                if e.status != "code":
                    row.append("p")
                rows.append(row)
            return {
                "meta": self.meta,
                "nodes": nodes,
                "edge_types": list(EDGE_TYPES),
                "edges": rows,
            }
        edges = [
            {
                k: v
                for k, v in asdict(e).items()
                if not (k == "confidence" and v == "high")
                and not (k == "status" and v == "code")
                and v is not None
            }
            for e in sorted(
                self.edges, key=lambda e: (e.source, e.type, e.target, e.role or "")
            )
        ]
        return {"meta": self.meta, "nodes": nodes, "edges": edges}

    def write(self, path: Path, *, compact: bool = False) -> None:
        """Write the graph as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_json(compact=compact)
        indent = None if compact else 1
        sep = (",", ":") if compact else None
        path.write_text(
            json.dumps(data, indent=indent, separators=sep, ensure_ascii=False)
        )

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Graph:
        """Inverse of `to_json` (non-compact)."""
        g = cls(meta=data.get("meta", {}))
        for raw in data["nodes"]:
            d = dict(raw)
            d.pop("signature", None)
            params = d.pop("params", None)
            node = Node(**d)
            if params is not None:
                node.params = [Param(**p) for p in params]
            g.nodes[node.id] = node
        for d in data["edges"]:
            g.add_edge(Edge(**d))
        return g

    @classmethod
    def read(cls, path: Path) -> Graph:
        """Read a graph written by `write`."""
        return cls.from_json(json.loads(path.read_text()))
