# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Static extraction of the code graph from `src/mxlpy`, `tests/` and `docs/*.ipynb`.

griffe provides the symbol table (modules, classes, functions, type aliases),
signatures, annotations, bases and public re-exports. An own `ast` pass over every
function body resolves calls and references through the module's imports, `self`
/ `cls` and locally typed receivers (annotated parameters, `x = Cls(...)`,
`x = f(...)` with an annotated return). Attribute calls on receivers of unknown
type are linked by method name when exactly one mxlpy class defines that method,
with `confidence="low"`.
"""

from __future__ import annotations

import ast
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import griffe

from .model import Edge, Graph, Node, Param

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

__all__ = [
    "BodyVisitor",
    "CodeIndex",
    "PACKAGE",
    "Ref",
    "Resolver",
    "extract_code",
    "module_scope",
]

_LOGGER = logging.getLogger(__name__)

PACKAGE = "mxlpy"

# Method names too generic to link by name alone
_GENERIC_METHODS = frozenset(
    {
        "copy",
        "get",
        "items",
        "keys",
        "values",
        "update",
        "append",
        "extend",
        "pop",
        "add",
        "remove",
        "clear",
        "run",
        "fit",
        "plot",
        "show",
        "save",
        "load",
        "__call__",
        "__init__",
        "close",
        "result",
        "to_dict",
        "from_dict",
    }
)


def _is_private_path(path: str) -> bool:
    return any(
        part.startswith("_") and not (part.startswith("__") and part.endswith("__"))
        for part in path.split(".")
    )


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a.split("."), b.split("."), strict=False):
        if x != y:
            break
        n += 1
    return n


def _first_line(doc: griffe.Docstring | None) -> str | None:
    if doc is None or not doc.value:
        return None
    return doc.value.strip().splitlines()[0]


def _expr_str(expr: Any) -> str | None:
    if expr is None:
        return None
    return str(expr)


def _expr_names(expr: Any) -> list[str]:
    """Canonical-ish paths of all names in a griffe expression."""
    if not isinstance(expr, griffe.Expr):
        return []
    out = []
    for part in expr.iterate(flat=True):
        if isinstance(part, griffe.ExprName):
            try:
                out.append(part.canonical_path)
            except Exception:  # noqa: BLE001
                out.append(part.name)
    return out


@dataclass
class CodeIndex:
    """griffe view of the package with path canonicalisation."""

    collection: griffe.ModulesCollection
    _canon: dict[str, str | None] = field(default_factory=dict)

    @classmethod
    def load(cls, src: Path) -> CodeIndex:
        """Load `mxlpy` from `src` statically."""
        loader = griffe.GriffeLoader(search_paths=[str(src)], allow_inspection=False)
        loader.load(PACKAGE)
        loader.resolve_aliases(implicit=True, external=False)
        return cls(loader.modules_collection)

    def obj(self, path: str) -> griffe.Object | None:
        """The (alias-resolved) object at `path`, or None."""
        if not (path == PACKAGE or path.startswith(PACKAGE + ".")):
            return None
        try:
            o = self.collection.get_member(path)
        except (
            KeyError,
            ValueError,
            griffe.AliasResolutionError,
            griffe.CyclicAliasError,
        ):
            # Inherited members are not found by `get_member`
            head, _, tail = path.rpartition(".")
            parent = self.obj(head) if head else None
            if parent is None or not parent.is_class or tail not in parent.all_members:
                return None
            o = parent.all_members[tail]
        try:
            while isinstance(o, griffe.Alias):
                o = o.final_target
        except (griffe.AliasResolutionError, griffe.CyclicAliasError):
            return None
        return o

    def canon(self, path: str) -> str | None:
        """Canonical path of the object reachable as `path` (None if not mxlpy)."""
        if path not in self._canon:
            o = self.obj(path)
            self._canon[path] = None if o is None else o.path
        return self._canon[path]


def _params(fn: griffe.Function) -> list[Param]:
    return [
        Param(
            name=p.name,
            annotation=_expr_str(p.annotation),
            default=_expr_str(p.default),
            kind=p.kind.value if p.kind else "positional or keyword",
        )
        for p in fn.parameters
    ]


def _class_labels(cls: griffe.Class) -> list[str]:
    labels = set(cls.labels)
    for b in cls.bases:
        names = _expr_names(b)
        if any(n.endswith(".Protocol") or n == "Protocol" for n in names):
            labels.add("protocol")
        if any(n in ("abc.ABC", "ABC") for n in names):
            labels.add("abc")
    for kw in getattr(cls, "keywords", {}) or {}:
        if kw == "metaclass":
            labels.add("abc")
    return sorted(labels)


def _iter_objects(obj: griffe.Object) -> Iterator[griffe.Object]:
    for mem in obj.members.values():
        if isinstance(mem, griffe.Alias):
            continue
        yield mem
        if mem.is_module or mem.is_class:
            yield from _iter_objects(mem)


def _symbols(g: Graph, idx: CodeIndex, root: Path) -> None:
    """Nodes + contains / uses_type / inherits / implements from griffe."""
    pkg = idx.collection[PACKAGE]
    objs = [pkg, *_iter_objects(pkg)]

    def rel(o: griffe.Object) -> str | None:
        try:
            return str(o.filepath.relative_to(root))  # type: ignore[union-attr]
        except (ValueError, AttributeError):
            return None

    for o in objs:
        kind: str | None
        params = returns = None
        labels: list[str] = []
        if o.is_module:
            kind = "module"
        elif o.is_class:
            kind = "class"
            labels = _class_labels(o)
        elif o.is_function:
            kind = (
                "method" if o.parent is not None and o.parent.is_class else "function"
            )
            params = _params(o)
            returns = _expr_str(o.returns)
            labels = sorted(o.labels)
        elif o.is_type_alias:
            kind = "type_alias"
        else:
            continue
        g.add_node(
            Node(
                id=o.path,
                kind=kind,
                name=o.path.removeprefix(PACKAGE + "."),
                file=rel(o),
                line=o.lineno or 1,
                params=params,
                returns=returns,
                doc=_first_line(o.docstring),
                labels=labels,
            )
        )
        if o.parent is not None:
            g.add_edge(Edge(o.parent.path, o.path, "contains"))

    def typed(src: str, names: Iterable[str], role: str) -> None:
        for n in names:
            c = idx.canon(n)
            if c and c in g.nodes and g.nodes[c].kind in ("class", "type_alias"):
                g.add_edge(Edge(src, c, "uses_type", role=role))

    protocols: dict[str, set[str]] = {}
    for o in objs:
        if o.is_function:
            for p in o.parameters:
                typed(o.path, _expr_names(p.annotation), "param")
            typed(o.path, _expr_names(o.returns), "return")
        elif o.is_type_alias:
            typed(o.path, _expr_names(o.value), "alias")
        elif o.is_class:
            for mem in o.members.values():
                if not mem.is_alias and mem.is_attribute:
                    typed(o.path, _expr_names(mem.annotation), "field")
            for b in o.bases:
                for n in _expr_names(b):
                    c = idx.canon(n)
                    if not c or c not in g.nodes or g.nodes[c].kind != "class":
                        continue
                    base_labels = g.nodes[c].labels
                    etype = (
                        "implements"
                        if "protocol" in base_labels or "abc" in base_labels
                        else "inherits"
                    )
                    g.add_edge(Edge(o.path, c, etype))
            if "protocol" in g.nodes[o.path].labels:
                protocols[o.path] = {
                    k
                    for k, m in o.members.items()
                    if not k.startswith("_") and not m.is_alias
                }

    # Structural conformance to mxlpy Protocols (by member names)
    for o in objs:
        if not o.is_class or o.path in protocols:
            continue
        names = set(o.all_members)
        for proto, members in protocols.items():
            if members and members <= names:
                g.add_edge(Edge(o.path, proto, "implements", role="structural"))

    # Public re-exports
    for o in [pkg, *_iter_objects(pkg)]:
        if not o.is_module:
            continue
        for name, mem in o.members.items():
            if not mem.is_alias or _is_private_path(f"{o.path}.{name}"):
                continue
            target = idx.canon(mem.path)
            if target and target in g.nodes and target != mem.path:
                node = g.nodes[target]
                if mem.path not in node.aliases:
                    node.aliases.append(mem.path)
    for node in g.nodes.values():
        node.aliases.sort(key=lambda a: (a.count("."), a))
        # Display name: shortest public path, ties go to the one closest to the definition
        public = sorted(
            (a for a in [node.id, *node.aliases] if not _is_private_path(a)),
            key=lambda a, nid=node.id: (a.count("."), -_common_prefix(a, nid), a),
        )
        node.private = not public
        if public:
            node.name = public[0].removeprefix(PACKAGE + ".")


# ---------------------------------------------------------------------------
# AST resolution of calls and references
# ---------------------------------------------------------------------------


def _resolve_relative(
    module: str, level: int, target: str | None, *, is_pkg: bool
) -> str:
    parts = module.split(".")
    if not is_pkg:
        parts = parts[:-1]
    if level > 1:
        parts = parts[: len(parts) - (level - 1)]
    base = ".".join(parts)
    return f"{base}.{target}" if target else base


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def module_scope(
    tree: ast.Module, module: str, *, is_pkg: bool
) -> tuple[dict[str, str], list[tuple[str, bool]]]:
    """Local name -> dotted path for imports and top-level defs; plus imported modules.

    Returns the scope and a list of `(imported path, type_checking_only)`.
    """
    scope: dict[str, str] = {}
    imports: list[tuple[str, bool]] = []

    def visit(stmts: list[ast.stmt], *, tc: bool) -> None:
        for st in stmts:
            if isinstance(st, ast.Import):
                for a in st.names:
                    imports.append((a.name, tc))
                    if a.asname:
                        scope[a.asname] = a.name
                    else:
                        head = a.name.split(".")[0]
                        scope[head] = head
            elif isinstance(st, ast.ImportFrom):
                base = (
                    _resolve_relative(module, st.level, st.module, is_pkg=is_pkg)
                    if st.level
                    else (st.module or "")
                )
                for a in st.names:
                    if a.name == "*":
                        continue
                    path = f"{base}.{a.name}"
                    scope[a.asname or a.name] = path
                    imports.append((path, tc))
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope[st.name] = f"{module}.{st.name}"
            elif isinstance(st, ast.If):
                visit(st.body, tc=tc or _is_type_checking(st.test))
                visit(st.orelse, tc=tc)
            elif isinstance(st, ast.Try):
                visit(st.body, tc=tc)
                for h in st.handlers:
                    visit(h.body, tc=tc)
            elif isinstance(st, ast.TypeAlias) and isinstance(st.name, ast.Name):
                scope[st.name.id] = f"{module}.{st.name.id}"
            elif isinstance(st, (ast.Assign, ast.AnnAssign)):
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        scope[t.id] = f"{module}.{t.id}"

    visit(tree.body, tc=False)
    return scope, imports


def _dotted(expr: ast.expr) -> list[str] | None:
    parts: list[str] = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if isinstance(expr, ast.Name):
        parts.append(expr.id)
        return parts[::-1]
    return None


@dataclass
class Ref:
    """A resolved reference from a body to a graph node."""

    target: str
    is_call: bool
    confidence: str = "high"


class Resolver:
    """Resolves dotted expressions in a module scope to graph node ids."""

    def __init__(self, g: Graph, idx: CodeIndex) -> None:
        self.g = g
        self.idx = idx
        by_name: dict[str, set[str]] = defaultdict(set)
        for n in g.nodes.values():
            if n.kind == "method":
                by_name[n.id.rsplit(".", 1)[1]].add(n.id)
        self.method_by_name = {
            k: next(iter(v))
            for k, v in by_name.items()
            if len(v) == 1 and k not in _GENERIC_METHODS and not k.startswith("_")
        }
        self._returns: dict[str, list[str]] = defaultdict(list)
        for e in g.edges:
            if e.type == "uses_type" and e.role == "return":
                self._returns[e.source].append(e.target)

    def node(self, path: str) -> str | None:
        """Graph node id for a dotted path (through aliases)."""
        if path in self.g.nodes:
            return path
        c = self.idx.canon(path)
        return c if c in self.g.nodes else None

    def member(self, cls: str, name: str) -> str | None:
        """Node id of `cls.name` including inherited members."""
        return self.node(f"{cls}.{name}")

    def classes_of(self, ann: ast.expr | None, scope: dict[str, str]) -> list[str]:
        """Mxlpy classes named in an annotation expression."""
        if ann is None:
            return []
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            try:
                ann = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return []
        out = []
        for sub in ast.walk(ann):
            if isinstance(sub, (ast.Name, ast.Attribute)):
                d = _dotted(sub)
                if d and d[0] in scope:
                    n = self.node(".".join([scope[d[0]], *d[1:]]))
                    if n and self.g.nodes[n].kind == "class":
                        out.append(n)
        return out

    def returns_of(self, fn: str) -> list[str]:
        """Classes a function is annotated to return (calling a class returns it)."""
        node = self.g.nodes.get(fn)
        if node is None:
            return []
        if node.kind == "class":
            return [fn]
        return [r for r in self._returns.get(fn, []) if self.g.nodes[r].kind == "class"]


class BodyVisitor(ast.NodeVisitor):
    """Collects references (calls + loads) of one body, tracking local types."""

    def __init__(
        self,
        res: Resolver,
        scope: dict[str, str],
        *,
        self_class: str | None = None,
        local_types: dict[str, list[str]] | None = None,
    ) -> None:
        self.res = res
        self.scope = scope
        self.self_class = self_class
        self.types: dict[str, list[str]] = dict(local_types or {})
        self.refs: list[Ref] = []
        self._call_funcs: set[int] = set()
        self.local_calls: set[str] = set()

    # -- typing of locals ---------------------------------------------------
    def bind_args(self, args: ast.arguments) -> None:
        """Type parameters from their annotations; `self` / `cls` from the class."""
        allargs = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        for i, a in enumerate(allargs):
            if i == 0 and self.self_class and a.arg in ("self", "cls"):
                self.types[a.arg] = [self.self_class]
                continue
            cls = self.res.classes_of(a.annotation, self.scope)
            if cls:
                self.types[a.arg] = cls

    def _expr_types(self, value: ast.expr) -> list[str]:
        if isinstance(value, ast.Call):
            target = self._resolve(value.func)
            if target:
                return self.res.returns_of(target.target)
        if isinstance(value, ast.Name) and value.id in self.types:
            return self.types[value.id]
        return []

    def visit_Assign(self, node: ast.Assign) -> None:
        """Track the inferred types of assigned names."""
        t = self._expr_types(node.value)
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                if t:
                    self.types[tgt.id] = t
                else:
                    self.types.pop(tgt.id, None)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Track the types of annotated names."""
        if isinstance(node.target, ast.Name):
            t = self.res.classes_of(node.annotation, self.scope) or (
                self._expr_types(node.value) if node.value else []
            )
            if t:
                self.types[node.target.id] = t
        if node.value:
            self.visit(node.value)

    # -- references -----------------------------------------------------------
    def _resolve(self, expr: ast.expr) -> Ref | None:
        d = _dotted(expr)
        if d is None:
            return None
        head, rest = d[0], d[1:]
        if head in self.types:
            if not rest:
                return None
            for cls in self.types[head]:
                m = self.res.member(cls, rest[0])
                if m:
                    return Ref(m, is_call=False)
            return self._by_name(rest[-1])
        if head in self.scope:
            path = ".".join([self.scope[head], *rest])
            n = self.res.node(path)
            if n:
                return Ref(n, is_call=False)
            # `module.Class.method` through an alias chain, one level at a time
            for k in range(len(rest), 0, -1):
                n = self.res.node(".".join([self.scope[head], *rest[:k]]))
                if n:
                    return Ref(n, is_call=False)
            return None
        if rest:
            return self._by_name(rest[-1])
        return None

    def _by_name(self, name: str) -> Ref | None:
        m = self.res.method_by_name.get(name)
        return Ref(m, is_call=False, confidence="low") if m else None

    def visit_Call(self, node: ast.Call) -> None:
        """Record a call edge."""
        ref = self._resolve(node.func)
        if ref:
            ref.is_call = True
            self.refs.append(ref)
            self._call_funcs.add(id(node.func))
        elif isinstance(node.func, ast.Name):
            self.local_calls.add(node.func.id)
        self.generic_visit(node)

    def _load(self, node: ast.Name | ast.Attribute) -> None:
        if id(node) in self._call_funcs:
            return
        ref = self._resolve(node)
        if ref and ref.confidence == "high":
            if self.res.g.nodes[ref.target].kind != "module":
                self.refs.append(ref)
            # Don't double count the inner parts of `a.b.c`
            inner = node
            while isinstance(inner, ast.Attribute):
                inner = inner.value
                self._call_funcs.add(id(inner))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """Record a reference to an attribute path."""
        if isinstance(node.ctx, ast.Load):
            self._load(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        """Record a reference to a name."""
        if isinstance(node.ctx, ast.Load):
            self._load(node)


def _edges_from_refs(
    g: Graph, src: str, refs: Iterable[Ref], *, reference_role: bool = True
) -> None:
    for r in refs:
        kind = g.nodes[r.target].kind
        if r.is_call:
            g.add_edge(Edge(src, r.target, "calls", confidence=r.confidence))
        elif kind in ("class", "type_alias"):
            g.add_edge(Edge(src, r.target, "uses_type", role="runtime"))
        elif kind in ("function", "method") and reference_role:
            g.add_edge(
                Edge(src, r.target, "calls", role="reference", confidence=r.confidence)
            )


def _iter_defs(
    stmts: list[ast.stmt], prefix: str
) -> Iterator[
    tuple[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, str | None]
]:
    """(node id, def, enclosing class id) for module-level and class-level defs."""
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"{prefix}.{st.name}", st, None
        elif isinstance(st, ast.ClassDef):
            cid = f"{prefix}.{st.name}"
            yield cid, st, None
            for sub in st.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield f"{cid}.{sub.name}", sub, cid
        elif isinstance(st, ast.If):
            yield from _iter_defs(st.body, prefix)
            yield from _iter_defs(st.orelse, prefix)


def _module_files(src: Path) -> Iterator[tuple[str, Path, bool]]:
    pkg_root = src / PACKAGE
    for f in sorted(pkg_root.rglob("*.py")):
        rel = f.relative_to(src).with_suffix("")
        parts = list(rel.parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        yield ".".join(parts), f, is_pkg


def _calls_and_imports(g: Graph, res: Resolver, src: Path) -> None:
    for module, path, is_pkg in _module_files(src):
        if module not in g.nodes:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            _LOGGER.warning("cannot parse %s", path)
            continue
        scope, imports = module_scope(tree, module, is_pkg=is_pkg)
        for imp, tc in imports:
            target = None
            parts = imp.split(".")
            for k in range(len(parts), 0, -1):
                cand = ".".join(parts[:k])
                if cand in g.nodes and g.nodes[cand].kind == "module":
                    target = cand
                    break
            if target and target != module:
                g.add_edge(
                    Edge(
                        module, target, "imports", role="type_checking" if tc else None
                    )
                )
        defs = list(_iter_defs(tree.body, module))
        def_nodes = {id(d) for _, d, _ in defs}
        for node_id, d, cls in defs:
            if node_id not in g.nodes:
                continue
            v = BodyVisitor(res, scope, self_class=cls)
            if isinstance(d, ast.ClassDef):
                for st in d.body:
                    if id(st) not in def_nodes:
                        v.visit(st)
                for b in d.bases:
                    v.visit(b)
            else:
                v.bind_args(d.args)
                for st in d.body:
                    v.visit(st)
                for dec in d.decorator_list:
                    v.visit(dec)
            _edges_from_refs(g, node_id, v.refs)
        # Module-level code
        v = BodyVisitor(res, scope)
        for st in tree.body:
            if id(st) in def_nodes or isinstance(
                st, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)
            ):
                continue
            if isinstance(st, ast.If) and _is_type_checking(st.test):
                continue
            v.visit(st)
        _edges_from_refs(g, module, v.refs, reference_role=False)


# ---------------------------------------------------------------------------
# Tests and notebooks
# ---------------------------------------------------------------------------


def _test_module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _tests(g: Graph, res: Resolver, root: Path) -> None:
    tests_dir = root / "tests"
    conftest_refs: dict[str, list[Ref]] = {}
    files = sorted(
        f
        for f in tests_dir.rglob("*.py")
        if "assets" not in f.relative_to(tests_dir).parts
    )
    for f in files:
        if f.name != "conftest.py":
            continue
        conftest_refs.update(_function_refs(res, f, root)[0])
    for f in files:
        if not (f.name.startswith("test_") or f.name.endswith("_test.py")):
            continue
        fn_refs, fn_calls, tests = _function_refs(res, f, root)
        rel = str(f.relative_to(root))
        for test_name, args in tests:
            seen: set[str] = set()
            todo = [test_name, *args]
            refs: list[Ref] = []
            while todo:
                name = todo.pop()
                if name in seen:
                    continue
                seen.add(name)
                if name in fn_refs:
                    refs.extend(fn_refs[name])
                    todo.extend(fn_calls.get(name, ()))
                elif name in conftest_refs:
                    refs.extend(conftest_refs[name])
            if not refs:
                continue
            tid = f"test:{rel}::{test_name}"
            g.add_node(
                Node(
                    id=tid,
                    kind="test",
                    name=f"{rel}::{test_name}",
                    file=rel,
                    line=None,
                )
            )
            for r in refs:
                if r.confidence == "high":
                    g.add_edge(Edge(r.target, tid, "tested_by"))


def _function_refs(
    res: Resolver, f: Path, root: Path
) -> tuple[dict[str, list[Ref]], dict[str, set[str]], list[tuple[str, list[str]]]]:
    """Per top-level function (and Test class method) of a test file: refs, local calls.

    Also returns `(test name, argument names)` for each test function.
    """
    try:
        tree = ast.parse(f.read_text())
    except SyntaxError:
        return {}, {}, []
    module = _test_module_name(f, root)
    scope, _ = module_scope(tree, module, is_pkg=False)
    refs: dict[str, list[Ref]] = {}
    calls: dict[str, set[str]] = {}
    tests: list[tuple[str, list[str]]] = []

    def handle(name: str, d: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        v = BodyVisitor(res, scope)
        v.bind_args(d.args)
        for st in d.body:
            v.visit(st)
        for dec in d.decorator_list:
            v.visit(dec)
        refs[name] = v.refs
        calls[name] = v.local_calls
        if d.name.startswith("test"):
            tests.append((name, [a.arg for a in d.args.args]))

    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            handle(st.name, st)
        elif isinstance(st, ast.ClassDef) and st.name.startswith("Test"):
            for sub in st.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    handle(f"{st.name}::{sub.name}", sub)
    return refs, calls, tests


def _notebook_source(path: Path) -> str:
    nb = json.loads(path.read_text())
    lines: list[str] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        for line in src.splitlines():
            s = line.lstrip()
            lines.append("" if s.startswith(("%", "!", "?")) else line)
        lines.append("")
    return "\n".join(lines)


def _notebooks(g: Graph, res: Resolver, root: Path) -> None:
    for f in sorted((root / "docs").glob("*.ipynb")):
        src = _notebook_source(f)
        try:
            tree = ast.parse(src)
        except SyntaxError:
            _LOGGER.warning("cannot parse notebook %s", f)
            continue
        scope, _ = module_scope(tree, "__notebook__", is_pkg=False)
        v = BodyVisitor(res, scope)
        for st in tree.body:
            v.visit(st)
        targets = {r.target for r in v.refs if r.confidence == "high"}
        if not targets:
            continue
        rel = str(f.relative_to(root))
        nid = f"nb:{rel}"
        g.add_node(Node(id=nid, kind="notebook", name=f.stem, file=rel))
        for t in sorted(targets):
            g.add_edge(Edge(t, nid, "documented_in"))


def extract_code(root: Path) -> tuple[Graph, CodeIndex]:
    """Build the code-derived graph of the repository at `root`."""
    g = Graph()
    idx = CodeIndex.load(root / "src")
    _symbols(g, idx, root)
    res = Resolver(g, idx)
    _calls_and_imports(g, res, root / "src")
    _tests(g, res, root)
    _notebooks(g, res, root)
    g.prune_dangling()
    return g, idx
