# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Capability catalogue `graph/capabilities.yaml`.

    forward_sensitivities:
      description: Parameter sensitivities dy/dp along a time course
      providers: [forward_sensitivities.time_course]
      requirers: [identify.fisher_information]
      issue: 256          # optional: delivered by an issue without a stub

Providers / requirers are dotted paths (the `mxlpy.` prefix is optional) of code or
planned symbols. A capability is `implemented` when a code symbol provides it,
`planned` when only planned symbols (or an issue) do, otherwise `none`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml

from .extract import PACKAGE, Resolver
from .model import Edge, Graph, Node

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["apply_capabilities", "capability_status"]


def _resolve(g: Graph, res: Resolver, name: str) -> str | None:
    for cand in (name, f"{PACKAGE}.{name}"):
        if cand in g.nodes and g.nodes[cand].kind not in ("capability", "issue"):
            return cand
        n = res.node(cand)
        if n is not None:
            return n
    # planned symbols are indexed by their declared (public) name
    for node in g.nodes.values():
        if node.status == "planned" and node.name == name.removeprefix(PACKAGE + "."):
            return node.id
    return None


def apply_capabilities(g: Graph, res: Resolver, path: Path) -> list[str]:
    """Add capability nodes + provides / requires edges; return errors."""
    errors: list[str] = []
    data: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    for cap, raw in sorted(data.items()):
        spec = raw or {}
        cid = f"cap:{cap}"
        g.add_node(
            Node(
                cid, "capability", status="none", name=cap, doc=spec.get("description")
            )
        )
        for etype, key in (
            ("provides", "providers"),
            ("requires_capability", "requirers"),
        ):
            for name in spec.get(key, []) or []:
                target = _resolve(g, res, name)
                if target is None:
                    errors.append(f"{path.name}: {cap}.{key}: unresolved `{name}`")
                    continue
                g.add_edge(Edge(target, cid, etype, status=g.nodes[target].status))
        if spec.get("issue") is not None:
            iid = f"issue:{int(spec['issue'])}"
            if iid not in g.nodes:
                g.add_node(
                    Node(
                        iid,
                        "issue",
                        status="planned",
                        name=f"#{spec['issue']}",
                        issue=int(spec["issue"]),
                    )
                )
            g.add_edge(Edge(iid, cid, "provides", status="planned"))
    # Capabilities used by stubs but missing from the catalogue
    errors.extend(
        f"capability `{end[4:]}` used by `{e.source}` is not in {path.name}"
        for e in g.edges
        for end in (e.source, e.target)
        if end.startswith("cap:") and end not in g.nodes
    )
    for node in g.nodes.values():
        if node.kind == "capability":
            node.status = capability_status(g, node.id)
    return sorted(set(errors))


def capability_status(g: Graph, cid: str) -> str:
    """`implemented` / `planned` / `none` from the providers of `cid`."""
    providers = [
        g.nodes[e.source]
        for e in g.edges
        if e.type == "provides" and e.target == cid and e.source in g.nodes
    ]
    if any(p.status == "code" for p in providers):
        return "implemented"
    if providers:
        return "planned"
    return "none"
