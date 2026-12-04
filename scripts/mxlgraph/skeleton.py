# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Planned symbols that already exist as skeleton code in `src/mxlpy`.

The planned API of an issue is written as real, type-checked code with the markers
of `mxlpy._planned`:

- a function / method whose **last statement** is `todo(N, ...)` is planned for
  issue N (its body sketches the call sequence, `todo` is `NoReturn`);
- a `todo(N)` anywhere else (e.g. `if x is not None: todo(N)`) plans a part of an
  existing symbol (a new parameter / branch): the symbol stays `code` and only gets
  a `part_of` edge to the issue;
- a class decorated with `@planned(N)` is planned for issue N; its members are
  planned with it unless they end in their own `todo(M)`.

Planned code nodes get `status="planned"`, `issue=N` and a `part_of` edge, exactly
like stub symbols, so `issues`, `query missing` and capability statuses treat them
the same. Their capabilities are declared in `graph/capabilities.yaml`.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from .extract import _iter_defs, _module_files
from .model import Edge, Graph, Node

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["apply_skeleton", "marker_issue"]

_TODO = "todo"
_PLANNED = "planned"


def _call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Name):
            return f.id
        if isinstance(f, ast.Attribute):
            return f.attr
    return None


def marker_issue(call: ast.expr, name: str) -> int | None:
    """Issue number of a `todo(N, ...)` / `planned(N)` call, else None."""
    if not isinstance(call, ast.Call) or _call_name(call) != name:
        return None
    if not call.args:
        return None
    first = call.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, int):
        return first.value
    return None


def _final_todo(d: ast.FunctionDef | ast.AsyncFunctionDef) -> int | None:
    last = d.body[-1]
    if isinstance(last, ast.Expr):
        return marker_issue(last.value, _TODO)
    return None


def _inner_todos(d: ast.AST, final: ast.stmt | None) -> set[int]:
    out: set[int] = set()
    for sub in ast.walk(d):
        if isinstance(sub, ast.Expr) and sub is not final:
            n = marker_issue(sub.value, _TODO)
            if n is not None:
                out.add(n)
    return out


def _class_issue(d: ast.ClassDef) -> int | None:
    for dec in d.decorator_list:
        n = marker_issue(dec, _PLANNED)
        if n is not None:
            return n
    return None


def _issue_node(g: Graph, n: int) -> str:
    iid = f"issue:{n}"
    g.add_node(Node(iid, "issue", status="planned", name=f"#{n}", issue=n))
    return iid


def _plan(g: Graph, node_id: str, n: int) -> None:
    node = g.nodes[node_id]
    node.status = "planned"
    node.issue = n
    g.add_edge(Edge(node_id, _issue_node(g, n), "part_of", status="planned"))


def apply_skeleton(g: Graph, src: Path) -> list[str]:
    """Mark skeleton symbols in `g` as planned; return errors (malformed markers)."""
    errors: list[str] = []
    for module, path, _ in _module_files(src):
        if module not in g.nodes:
            continue
        text = path.read_text()
        if _TODO not in text and _PLANNED not in text:
            continue
        tree = ast.parse(text)
        class_issue: dict[str, int] = {}
        for node_id, d, cls in _iter_defs(tree.body, module):
            if node_id not in g.nodes:
                continue
            where = f"{path.relative_to(src.parent)}:{d.lineno}"
            if isinstance(d, ast.ClassDef):
                n = _class_issue(d)
                if n is not None:
                    class_issue[node_id] = n
                    _plan(g, node_id, n)
                elif any(_call_name(dec) == _PLANNED for dec in d.decorator_list):
                    errors.append(f"{where}: `@planned` needs a literal issue number")
                continue
            final = d.body[-1]
            n = _final_todo(d)
            if (
                n is None
                and isinstance(final, ast.Expr)
                and _call_name(final.value) == _TODO
            ):
                errors.append(f"{where}: `todo` needs a literal issue number")
            if n is None and cls is not None and cls in class_issue:
                n = class_issue[cls]
            if n is not None:
                _plan(g, node_id, n)
            for m in _inner_todos(d, final if _final_todo(d) is not None else None):
                g.add_edge(
                    Edge(node_id, _issue_node(g, m), "part_of", status="planned")
                )
    return errors
