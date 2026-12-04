# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Planned APIs from the stubs in `graph/planned/*.pyi`.

Planned APIs are usually skeleton code in `src/mxlpy` (see `skeleton.py`); the
stub of an issue then only holds its header. A stub may also declare symbols in
plain Python stub syntax (quick sketches before the skeleton exists).
Its module docstring holds `Key: value` header fields:

    Module: mxlpy.design        (module the top-level symbols land in; only
                                 needed when the stub declares symbols)
    Issue: 260
    Title: Candidate experiments + local FIM design criteria
    Blocked-by: 257, 258        (optional; declared, compared with derived links)

Docstrings of classes, functions and methods may hold the fields

    Module: mxlpy.fit           (top-level symbols only: overrides the header)
    Name: adequacy              (top-level symbols only: public name, e.g. to put
                                 `plot.adequacy` next to `select.adequacy`)
    Calls: identify.fisher_information, fit._problem._Problem.prediction_jacobian
    Requires: prediction_jacobian, noise_model     (capability ids)
    Provides: candidate_experiment                 (capability ids)

Top-level `type X = ...` aliases are planned type aliases; a string statement right
after the alias is its docstring (and may hold the same fields).

A stub class whose path already exists in the code extends that class: only its
members missing from the code are planned (e.g. a new method `fit.Noise.d_sigma`).
Its path is `<Module>.<name>`, or the imported path when the stub imports the name
from mxlpy (`from mxlpy.fit import Noise` + `class Noise: ...`).
Names in annotations and bases resolve through the stub's imports to code or to
other planned symbols (any stub); `Calls:` entries may also be plain mxlpy paths
(`identify.profile_likelihood`). Unresolvable mxlpy names are errors.
"""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .extract import PACKAGE, Resolver, module_scope
from .model import Edge, Graph, Node, Param

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "PlannedSymbol",
    "Stub",
    "StubResult",
    "apply_stubs",
    "load_stubs",
    "parse_fields",
]

_FIELD = re.compile(r"^\s*([A-Z][A-Za-z-]+):\s*(.*)$")
_SYMBOL_FIELDS = ("Module", "Name", "Calls", "Requires", "Provides")
_HEADER_FIELDS = ("Module", "Issue", "Title", "Blocked-by", "Status")
# Third-party / stdlib roots that annotations may use without resolving into mxlpy
_EXTERNAL_OK = frozenset(dir(builtins)) | {
    "typing",
    "collections",
    "abc",
    "np",
    "numpy",
    "pd",
    "pandas",
    "Any",
    "Literal",
    "Self",
    "Callable",
    "Mapping",
    "Sequence",
    "Iterable",
    "Iterator",
    "Protocol",
    "TypeVar",
    "Generic",
    "ClassVar",
    "Array",
    "ArrayLike",
    "NDArray",
    "Path",
    "dataclass",
    "field",
}


def parse_fields(
    doc: str | None, allowed: tuple[str, ...]
) -> tuple[dict[str, str], str]:
    """`Key: value` fields of a docstring and its first line."""
    if not doc:
        return {}, ""
    fields: dict[str, str] = {}
    lines = doc.strip().splitlines()
    for line in lines:
        m = _FIELD.match(line)
        if m and m.group(1) in allowed:
            fields[m.group(1)] = m.group(2).strip()
    first = lines[0].strip() if lines else ""
    return fields, "" if _FIELD.match(first) else first


def _split(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in re.split(r"[,\s]+", value) if v.strip()]


@dataclass
class PlannedSymbol:
    """One class / function / method declared in a stub."""

    path: str  # path as declared: module.Name or module.Class.member
    kind: str
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | ast.TypeAlias
    doc: str
    fields: dict[str, str]
    parent: str | None = None  # declared path of the enclosing class
    id: str = ""  # graph id (canonical class path for extension members)
    extension: bool = False  # a class that exists in code, re-opened by the stub


@dataclass
class Stub:
    """One parsed stub file."""

    file: str
    module: str
    issue: int | None
    title: str
    blocked_by: list[int]
    scope: dict[str, str]
    symbols: list[PlannedSymbol] = field(default_factory=list)


def load_stubs(planned_dir: Path, root: Path) -> list[Stub]:
    """Parse every `*.pyi` under `planned_dir` (sorted by name)."""
    stubs = []
    for f in sorted(planned_dir.glob("*.pyi")):
        tree = ast.parse(f.read_text(), filename=str(f))
        header, _ = parse_fields(ast.get_docstring(tree), _HEADER_FIELDS)
        # Header-only stubs (the API lives as skeleton code in src) need no module
        has_symbols = any(
            isinstance(
                st,
                (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.TypeAlias),
            )
            for st in tree.body
        )
        module = header.get("Module") or PACKAGE
        if has_symbols and not header.get("Module"):
            msg = f"{f}: missing `Module:` header"
            raise ValueError(msg)
        issue = int(header["Issue"].lstrip("#")) if header.get("Issue") else None
        scope, _ = module_scope(tree, module, is_pkg=True)
        import_only = ast.Module(
            body=[
                st for st in tree.body if isinstance(st, (ast.Import, ast.ImportFrom))
            ],
            type_ignores=[],
        )
        imported_names, _ = module_scope(import_only, module, is_pkg=True)
        stub = Stub(
            file=str(f.relative_to(root)),
            module=module,
            issue=issue,
            title=header.get("Title", f.stem),
            blocked_by=[int(x.lstrip("#")) for x in _split(header.get("Blocked-by"))],
            scope=scope,
        )
        for i, st in enumerate(tree.body):
            if isinstance(st, ast.TypeAlias) and isinstance(st.name, ast.Name):
                # A string statement right after the alias is its docstring
                nxt = tree.body[i + 1] if i + 1 < len(tree.body) else None
                doc = (
                    nxt.value.value
                    if isinstance(nxt, ast.Expr)
                    and isinstance(nxt.value, ast.Constant)
                    and isinstance(nxt.value.value, str)
                    else None
                )
                fields, first = parse_fields(doc, _SYMBOL_FIELDS)
                name = fields.get("Name", st.name.id)
                path = f"{fields.get('Module', module)}.{name}"
                stub.scope[st.name.id] = path
                stub.symbols.append(
                    PlannedSymbol(path, "type_alias", st, first, fields)
                )
            if isinstance(st, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                fields, first = parse_fields(ast.get_docstring(st), _SYMBOL_FIELDS)
                path = f"{fields.get('Module', module)}.{fields.get('Name', st.name)}"
                # `from mxlpy import X` + `class X: ...` re-opens the imported class
                imported = imported_names.get(st.name)
                if (
                    isinstance(st, ast.ClassDef)
                    and "Module" not in fields
                    and imported is not None
                    and imported.startswith(PACKAGE + ".")
                ):
                    path = imported
                stub.scope[st.name] = path
                kind = "class" if isinstance(st, ast.ClassDef) else "function"
                stub.symbols.append(PlannedSymbol(path, kind, st, first, fields))
                if isinstance(st, ast.ClassDef):
                    for sub in st.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            sf, sfirst = parse_fields(
                                ast.get_docstring(sub), _SYMBOL_FIELDS
                            )
                            stub.symbols.append(
                                PlannedSymbol(
                                    f"{path}.{sub.name}",
                                    "method",
                                    sub,
                                    sfirst,
                                    sf,
                                    parent=path,
                                )
                            )
        stubs.append(stub)
    return stubs


def _annotation_names(expr: ast.expr | None) -> list[list[str]]:
    """Dotted names in an annotation (string annotations parsed)."""
    if expr is None:
        return []
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        try:
            expr = ast.parse(expr.value, mode="eval").body
        except SyntaxError:
            return []
    out: list[list[str]] = []
    skip: set[int] = set()
    for sub in ast.walk(expr):
        if id(sub) in skip:
            continue
        if isinstance(sub, ast.Subscript) and ast.unparse(sub.value).endswith(
            "Literal"
        ):
            skip.update(id(x) for x in ast.walk(sub.slice))
            continue
        if isinstance(sub, (ast.Attribute, ast.Name)):
            parts: list[str] = []
            cur: ast.expr = sub
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
                skip.add(id(cur))
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                out.append(parts[::-1])
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.extend(_annotation_names(sub))
    return out


def _params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[Param]:
    a = fn.args
    out: list[Param] = []
    pos = [*a.posonlyargs, *a.args]
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for arg, d in zip(pos, defaults, strict=True):
        kind = "positional-only" if arg in a.posonlyargs else "positional or keyword"
        out.append(Param(arg.arg, _unparse(arg.annotation), _unparse(d), kind))
    if a.vararg:
        out.append(
            Param(
                a.vararg.arg, _unparse(a.vararg.annotation), None, "variadic positional"
            )
        )
    for arg, d in zip(a.kwonlyargs, a.kw_defaults, strict=True):
        out.append(
            Param(arg.arg, _unparse(arg.annotation), _unparse(d), "keyword-only")
        )
    if a.kwarg:
        out.append(
            Param(a.kwarg.arg, _unparse(a.kwarg.annotation), None, "variadic keyword")
        )
    return out


def _unparse(expr: ast.expr | None) -> str | None:
    if expr is None:
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    return ast.unparse(expr)


@dataclass
class StubResult:
    """Errors and reconciliation reports from applying the stubs."""

    errors: list[str] = field(default_factory=list)
    implemented: list[str] = field(default_factory=list)  # drift reports


def apply_stubs(g: Graph, res: Resolver, stubs: list[Stub]) -> StubResult:
    """Add planned nodes + edges to `g`; report errors and implemented symbols."""
    out = StubResult()
    planned_paths: dict[str, PlannedSymbol] = {}

    # 1. Assign ids, detect extensions and already-implemented symbols
    for stub in stubs:
        for sym in stub.symbols:
            parent = planned_paths.get(sym.parent) if sym.parent else None
            code = res.node(sym.path)
            if (
                sym.kind == "class"
                and code is not None
                and g.nodes[code].kind == "class"
            ):
                sym.id, sym.extension = code, True
            elif code is not None:
                out.implemented.append(_drift(g, stub, sym, code))
                sym.id = code
                continue
            elif parent is not None:
                sym.id = f"{parent.id}.{sym.node.name}"
            else:
                sym.id = sym.path
            if sym.path in planned_paths and not sym.extension:
                out.errors.append(f"{stub.file}: `{sym.path}` declared twice")
            planned_paths[sym.path] = sym

    # 2. Nodes
    issue_nodes: dict[int, str] = {}
    for stub in stubs:
        if stub.issue is not None:
            iid = f"issue:{stub.issue}"
            issue_nodes[stub.issue] = iid
            g.add_node(
                Node(
                    iid,
                    "issue",
                    status="planned",
                    name=f"#{stub.issue} {stub.title}",
                    file=stub.file,
                    issue=stub.issue,
                )
            )
        for sym in stub.symbols:
            if sym.path not in planned_paths or planned_paths[sym.path] is not sym:
                continue
            if sym.extension:
                continue
            module = sym.id.rsplit(".", 1)[0] if sym.kind != "method" else None
            if module and res.node(module) is None and module not in g.nodes:
                g.add_node(
                    Node(
                        module,
                        "module",
                        status="planned",
                        name=module.removeprefix(PACKAGE + "."),
                        issue=stub.issue,
                        file=stub.file,
                    )
                )
            if module:
                g.add_edge(
                    Edge(
                        res.node(module) or module, sym.id, "contains", status="planned"
                    )
                )
            elif sym.parent:
                g.add_edge(
                    Edge(
                        planned_paths[sym.parent].id,
                        sym.id,
                        "contains",
                        status="planned",
                    )
                )
            fn = (
                sym.node
                if isinstance(sym.node, (ast.FunctionDef, ast.AsyncFunctionDef))
                else None
            )
            g.add_node(
                Node(
                    sym.id,
                    sym.kind,
                    status="planned",
                    name=sym.path.removeprefix(PACKAGE + "."),
                    file=stub.file,
                    line=sym.node.lineno,
                    params=_params(fn) if fn else None,
                    returns=_unparse(fn.returns) if fn else None,
                    doc=sym.doc or None,
                    issue=stub.issue,
                    labels=_labels(sym.node),
                )
            )
            if stub.issue is not None:
                g.add_edge(
                    Edge(sym.id, issue_nodes[stub.issue], "part_of", status="planned")
                )

    # 3. Edges
    def resolve(stub: Stub, parts: list[str], where: str) -> str | None:
        head, rest = parts[0], parts[1:]
        if head not in stub.scope:
            if head not in _EXTERNAL_OK and not head.startswith("_"):
                out.errors.append(f"{where}: undefined name `{'.'.join(parts)}`")
            return None
        path = ".".join([stub.scope[head], *rest])
        if not (path == PACKAGE or path.startswith(PACKAGE + ".")):
            return None
        if path in planned_paths:
            return planned_paths[path].id
        n = res.node(path)
        if n is not None:
            return n
        if path in g.nodes:
            return path
        # `alias.Class.member` where the member is planned on a code class
        segs = path.split(".")
        for k in range(len(segs) - 1, 0, -1):
            base = res.node(".".join(segs[:k]))
            if base is not None:
                cand = ".".join([base, *segs[k:]])
                if cand in g.nodes:
                    return cand
                break
        out.errors.append(f"{where}: unresolved `{'.'.join(parts)}` ({path})")
        return None

    for stub in stubs:
        for sym in stub.symbols:
            if sym.path not in planned_paths or planned_paths[sym.path] is not sym:
                continue
            where = f"{stub.file}:{sym.node.lineno} {sym.path}"
            src = sym.id

            def typed(
                names: list[list[str]],
                role: str,
                *,
                stub: Stub = stub,
                where: str = where,
                src: str = src,
            ) -> None:
                for parts in names:
                    t = resolve(stub, parts, where)
                    if t and g.nodes[t].kind in ("class", "type_alias"):
                        g.add_edge(
                            Edge(src, t, "uses_type", role=role, status="planned")
                        )

            node = sym.node
            if isinstance(node, ast.TypeAlias):
                typed(_annotation_names(node.value), "alias")
            elif isinstance(node, ast.ClassDef):
                # Bases of an extension class are planned new bases of the code class
                existing = (
                    {(e.target, e.type) for e in g.edges if e.source == src}
                    if sym.extension
                    else set()
                )
                for b in node.bases:
                    for parts in _annotation_names(b):
                        t = resolve(stub, parts, where)
                        if t and g.nodes[t].kind == "class":
                            lab = g.nodes[t].labels
                            et = (
                                "implements"
                                if {"protocol", "abc"} & set(lab)
                                else "inherits"
                            )
                            if (t, et) not in existing:
                                g.add_edge(Edge(src, t, et, status="planned"))
                for st in node.body:
                    if isinstance(st, ast.AnnAssign) and not sym.extension:
                        typed(_annotation_names(st.annotation), "field")
            else:
                for p in [
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                    *([node.args.vararg] if node.args.vararg else []),
                    *([node.args.kwarg] if node.args.kwarg else []),
                ]:
                    typed(_annotation_names(p.annotation), "param")
                typed(_annotation_names(node.returns), "return")
            for raw in _split(sym.fields.get("Calls")):
                name = raw
                parts = name.removeprefix(PACKAGE + ".").split(".")
                if parts[0] not in stub.scope:
                    # `Calls:` may name any mxlpy path without importing it in the stub
                    name = f"{PACKAGE}.{name.removeprefix(PACKAGE + '.')}"
                    parts = name.removeprefix(PACKAGE + ".").split(".")
                if name.startswith(PACKAGE + ".") and parts[0] not in stub.scope:
                    t = res.node(name) or (
                        planned_paths[name].id if name in planned_paths else None
                    )
                    if t is None:
                        out.errors.append(f"{where}: unresolved call `{name}`")
                else:
                    t = resolve(stub, parts, where)
                if t:
                    g.add_edge(Edge(src, t, "calls", status="planned"))
            for cap in _split(sym.fields.get("Requires")):
                g.add_edge(
                    Edge(src, f"cap:{cap}", "requires_capability", status="planned")
                )
            for cap in _split(sym.fields.get("Provides")):
                g.add_edge(Edge(src, f"cap:{cap}", "provides", status="planned"))
        for b in stub.blocked_by:
            if stub.issue is None:
                continue
            bid = f"issue:{b}"
            g.add_node(Node(bid, "issue", status="planned", name=f"#{b}", issue=b))
            g.add_edge(
                Edge(
                    bid,
                    f"issue:{stub.issue}",
                    "blocks",
                    role="declared",
                    status="planned",
                )
            )
    return out


def _labels(node: ast.AST) -> list[str]:
    labels: set[str] = set()
    for d in getattr(node, "decorator_list", []):
        name = ast.unparse(d)
        if "dataclass" in name:
            labels.add("dataclass")
        elif name in ("property", "classmethod", "staticmethod", "abstractmethod"):
            labels.add(name)
    if isinstance(node, ast.ClassDef):
        for b in node.bases:
            s = ast.unparse(b)
            if s.endswith("Protocol") or "Protocol[" in s:
                labels.add("protocol")
            if s in ("ABC", "abc.ABC"):
                labels.add("abc")
    return sorted(labels)


def _drift(g: Graph, stub: Stub, sym: PlannedSymbol, code: str) -> str:
    """Report for a planned symbol that now exists in code."""
    lines = [
        (
            f"{stub.file}:{sym.node.lineno}: `{sym.path}` is implemented as `{code}`;"
            " delete it from the stub"
        )
    ]
    node = g.nodes[code]
    if (
        isinstance(sym.node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.params is not None
    ):
        planned = {p.name: p for p in _params(sym.node)}
        actual = {p.name: p for p in node.params}
        lines.extend(
            f"    param `{name}` planned but missing"
            for name in sorted(planned.keys() - actual.keys())
        )
        lines.extend(
            f"    param `{name}` added (not in plan)"
            for name in sorted(actual.keys() - planned.keys() - {"self", "cls"})
        )
        for name in planned.keys() & actual.keys():
            pa, aa = planned[name].annotation, actual[name].annotation
            if pa and aa and pa.replace(" ", "") != aa.replace(" ", ""):
                lines.append(f"    param `{name}`: planned `{pa}`, actual `{aa}`")
        pr = _unparse(sym.node.returns)
        if pr and node.returns and pr.replace(" ", "") != node.returns.replace(" ", ""):
            lines.append(f"    returns: planned `{pr}`, actual `{node.returns}`")
    return "\n".join(lines)
