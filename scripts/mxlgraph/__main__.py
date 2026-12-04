# Copyright 2026 Marvin van Aalst, Anna Matuszyńska
# ruff: noqa: T201  (a command line tool reports with print)

"""Command line interface: `uv run python scripts/graph.py <command> ...`.

    build                      rebuild graph/build/graph.json
    check                      validate stubs + capabilities (exit 1 on problems)
    lint [--all] [--update-baseline]
    query node X | deps X | rdeps X | path A B | impact X | missing X | planned #N
                               | untested [PREFIX]
    issues [--mermaid] [--gh OWNER/REPO]
    serve [--out FILE] [--no-open]

Node arguments accept ids, public paths (`identify.fisher_information`), unique
dotted suffixes, capabilities (`cap:fim` or `fim`) and issues (`#260`).
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import issues as issues_mod
from . import queries as q
from .build import ROOT, build, ensure
from .lint import new_findings, read_baseline, write_baseline
from .viewer import write_standalone

__all__ = [
    "BASELINE",
    "cmd_build",
    "cmd_check",
    "cmd_issues",
    "cmd_lint",
    "cmd_query",
    "cmd_serve",
    "main",
]

if TYPE_CHECKING:
    from .model import Graph

BASELINE = ROOT / "graph" / "lint-baseline.json"
_SHOWN_OWNERS = 3


def _one(g: Graph, query: str) -> str:
    hits = q.resolve(g, query)
    if len(hits) == 1:
        return hits[0]
    if not hits:
        print(f"no node matches `{query}`", file=sys.stderr)
    else:
        print(f"`{query}` is ambiguous:", file=sys.stderr)
        for h in hits[:30]:
            print(f"  {h}", file=sys.stderr)
    sys.exit(2)


def _label(g: Graph, nid: str) -> str:
    n = g.nodes[nid]
    return f"{n.kind:<10} {n.status:<11} {n.name or n.id}"


def _print_result(g: Graph, res: dict[str, Any]) -> None:
    via: dict[str, set[str]] = {}
    for e in res["edges"]:
        for end in (e["source"], e["target"]):
            if end != res["root"]:
                via.setdefault(end, set()).add(e["type"])
    print(_label(g, res["root"]))
    for row in res["nodes"]:
        types = ",".join(sorted(via.get(row["id"], ())))
        print(f"  {row['depth']:>2}  {_label(g, row['id'])}  [{types}]")
    for key in ("tests", "notebooks"):
        if key in res:
            print(f"{key}: {len(res[key])}")
            for t in res[key]:
                print(f"    {t}")


def _depth(s: str) -> int | None:
    return None if s == "all" else int(s)


def cmd_query(args: argparse.Namespace) -> int:
    """Run a named query."""
    g, _ = ensure()
    idx = q.Index.build(g)
    name = args.name
    out: Any
    if name == "node":
        out = q.node_info(idx, _one(g, args.args[0]))
    elif name in ("deps", "rdeps"):
        fn = q.deps if name == "deps" else q.rdeps
        out = fn(
            idx,
            _one(g, args.args[0]),
            q.parse_edges(args.edge),
            _depth(args.depth),
            args.status,
        )
    elif name == "impact":
        out = q.impact(idx, _one(g, args.args[0]), args.status)
    elif name == "path":
        out = q.path(
            idx, _one(g, args.args[0]), _one(g, args.args[1]), q.parse_edges(args.edge)
        )
    elif name == "missing":
        out = q.missing(idx, _one(g, args.args[0]))
    elif name == "planned":
        out = q.planned(idx, _one(g, args.args[0]))
    elif name == "untested":
        out = q.untested(
            idx, args.args[0] if args.args else "", include_private=args.private
        )
    else:
        print(f"unknown query `{name}`", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=1))
    elif name == "node":
        for k, v in out.items():
            if v not in (None, [], {}):
                print(f"{k:>10}: {v}")
    elif name == "missing":
        if not out["missing"]:
            print("nothing missing")
        for row in out["missing"]:
            print(f"{row['capability']}  ({row['status']})")
            print(
                f"    required by: {', '.join(g.nodes[r].name for r in row['required_by'])}"
            )
            prov = ", ".join(g.nodes[p].name for p in row["providers"]) or "-"
            print(f"    providers:   {prov}")
            if row["issues"]:
                print(f"    issues:      {', '.join(f'#{i}' for i in row['issues'])}")
    elif name == "planned":
        for row in out:
            loc = f"{row['file']}:{row['line']}" if row["line"] else row["file"] or ""
            tag = " (partial)" if row["partial"] else ""
            print(f"{row['kind']:>9} {row['id']}{tag}  {loc}")
        print(f"{len(out)} planned")
    elif name == "untested":
        for nid in out:
            print(_label(g, nid))
        print(f"{len(out)} untested")
    else:
        _print_result(g, out)
    return 0


def cmd_check(_args: argparse.Namespace) -> int:
    """Validate stubs and capabilities."""
    _, report = build()
    for e in report.errors:
        print(f"error: {e}")
    for d in report.implemented:
        print(d)
    if report.ok:
        print("graph check: ok")
        return 0
    return 1


def _print_findings(findings: list[dict[str, Any]]) -> None:
    for f in findings:
        new = set(f.get("new_variants", ()))
        print(f"{f['rule']}: {f['key']}")
        for v, owners in f["variants"].items():
            mark = "+" if v in new else " "
            hidden = len(owners) - _SHOWN_OWNERS
            more = f" (+{hidden})" if hidden > 0 else ""
            print(f"   {mark} {v:<30} {', '.join(owners[:_SHOWN_OWNERS])}{more}")


def cmd_lint(args: argparse.Namespace) -> int:
    """Report new convention findings (or all / update the baseline)."""
    g, _ = ensure()
    findings = g.meta["lint"]
    if args.update_baseline:
        write_baseline(BASELINE, findings)
        print(f"baseline updated: {len(findings)} findings")
        return 0
    if args.all:
        _print_findings(findings)
        print(f"{len(findings)} findings")
        return 0
    new = new_findings(findings, read_baseline(BASELINE))
    _print_findings(new)
    print(f"{len(new)} new lint findings ({len(findings)} total, rest in baseline)")
    return 1 if new else 0


def cmd_issues(args: argparse.Namespace) -> int:
    """Derived issue links, compared with declared (and GitHub) ones."""
    g, _ = ensure()
    if args.mermaid:
        print(issues_mod.mermaid(g))
        return 0
    derived = issues_mod.issue_pairs(g, "derived")
    declared = issues_mod.issue_pairs(g, "declared")
    print("derived (blocker -> blocked):")
    for a, b in sorted(issues_mod.transitive_reduction(derived)):
        print(f"  #{a} -> #{b}")
    open_issues = {
        n.issue for n in g.nodes.values() if n.kind == "issue" and n.file
    } | {n.issue for n in g.nodes.values() if n.kind == "issue" and _provides(g, n.id)}
    for title, pairs in (
        ("declared in stubs but not derived", declared - derived),
        ("derived but not declared in stubs", derived - declared),
    ):
        if pairs:
            print(f"{title}:")
            for a, b in sorted(pairs):
                note = (
                    ""
                    if a in open_issues
                    else "  (blocker has no stub: done or external)"
                )
                print(f"  #{a} -> #{b}{note}")
    if args.gh:
        stub_issues = sorted(
            {
                n.issue
                for n in g.nodes.values()
                if n.kind == "issue" and n.file and n.issue
            }
        )
        gh = issues_mod.gh_blocked_by(args.gh, stub_issues)
        closure = _closure(derived)
        for title, pairs in (
            (
                "GitHub blocked-by not implied by the plan",
                {p for p in gh if p not in closure},
            ),
            (
                "derived but missing on GitHub",
                issues_mod.transitive_reduction(derived) - gh,
            ),
        ):
            print(f"{title}:")
            for a, b in sorted(pairs):
                print(f"  #{a} -> #{b}")
    return 0


def _provides(g: Graph, nid: str) -> bool:
    return any(e.source == nid and e.type == "provides" for e in g.edges)


def _closure(pairs: set[tuple[int, int]]) -> set[tuple[int, int]]:
    out = set(pairs)
    changed = True
    while changed:
        new = {(a, d) for a, b in out for c, d in out if b == c} - out
        changed = bool(new)
        out |= new
    return out


def cmd_build(_args: argparse.Namespace) -> int:
    """Rebuild the graph JSON."""
    g, report = build()
    out = ROOT / "graph" / "build" / "graph.json"
    g.write(out)
    print(f"{len(g.nodes)} nodes, {len(g.edges)} edges -> {out.relative_to(ROOT)}")
    if not report.ok:
        print("problems found; run `check`")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Write and open the standalone viewer."""
    g, _ = ensure()
    out = write_standalone(g, args.out)
    print(f"viewer: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    p = argparse.ArgumentParser(
        prog="graph",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    pl = sub.add_parser("lint")
    pl.add_argument("--all", action="store_true", help="show baseline findings too")
    pl.add_argument("--update-baseline", action="store_true")
    pl.set_defaults(fn=cmd_lint)
    pq = sub.add_parser("query")
    pq.add_argument(
        "name",
        choices=[
            "node",
            "deps",
            "rdeps",
            "path",
            "impact",
            "missing",
            "planned",
            "untested",
        ],
    )
    pq.add_argument("args", nargs="*")
    pq.add_argument("--edge", help="comma-separated edge types or `all`")
    pq.add_argument("--depth", default="1", help="integer or `all`")
    pq.add_argument("--status", default="all", choices=["all", "code", "planned"])
    pq.add_argument("--private", action="store_true", help="untested: include private")
    pq.add_argument("--json", action="store_true")
    pq.set_defaults(fn=cmd_query)
    pi = sub.add_parser("issues")
    pi.add_argument("--mermaid", action="store_true")
    pi.add_argument("--gh", metavar="OWNER/REPO")
    pi.set_defaults(fn=cmd_issues)
    ps = sub.add_parser("serve")
    ps.add_argument("--out", type=Path, default=None)
    ps.add_argument("--no-open", action="store_true")
    ps.set_defaults(fn=cmd_serve)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
