# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Tests of the dependency-graph tool in `scripts/mxlgraph` on a tiny fixture repo."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from mxlgraph import queries as q  # noqa: E402
from mxlgraph.build import BuildReport, build  # noqa: E402
from mxlgraph.issues import issue_pairs, mermaid  # noqa: E402
from mxlgraph.lint import lint, new_findings, normalise  # noqa: E402

if TYPE_CHECKING:
    from mxlgraph.model import Graph

FILES = {
    "src/mxlpy/__init__.py": """
        from mxlpy.core import Model, Result, simulate
        from mxlpy import util

        __all__ = ["Model", "Result", "simulate", "util"]
    """,
    "src/mxlpy/util.py": """
        def helper(x: float) -> float:
            return x


        def unused(scale: float) -> float:
            return scale
    """,
    "src/mxlpy/core.py": """
        from __future__ import annotations

        from typing import Protocol

        from mxlpy import util


        class Runner(Protocol):
            def run(self, model: Model) -> Result: ...


        class Result:
            values: list[float]


        class Model:
            name: str

            def run_once(self) -> Result:
                return Result()


        class FastRunner:
            def run(self, model: Model) -> Result:
                return model.run_once()


        class SlowRunner(FastRunner):
            pass


        def simulate(model: Model, runner: Runner | None = None) -> Result:
            res = model.run_once()
            util.helper(1.0)
            return res
    """,
    "tests/test_core.py": """
        from mxlpy import Model, simulate


        def _model():
            return Model()


        def test_simulate():
            simulate(_model())
    """,
    "graph/capabilities.yaml": """
        simulation:
          description: Simulate a model
          providers: [simulate]
        analysis:
          description: Analyse results
        gap:
          description: Nobody provides this
    """,
    "graph/planned/1_analysis.pyi": '''
        """Analysis feature.

        Module: mxlpy.extra
        Issue: 1
        Title: analysis
        """

        from mxlpy import Model, Result

        class Report:
            """A report.

            Provides: analysis
            """

            text: str

        class Model:
            """Extension of the code class."""

            def summary(self) -> Report:
                """New method.

                Calls: simulate
                """

        def analyse(model: Model, result: Result) -> Report:
            """Analyse a result.

            Calls: simulate, util.helper
            Requires: simulation
            Provides: analysis
            """
    ''',
    "graph/planned/2_follow_up.pyi": '''
        """Uses issue 1.

        Module: mxlpy.extra
        Issue: 2
        Title: follow up
        Blocked-by: 1
        """

        from mxlpy import extra

        type Reports = list[extra.Report]
        """Several reports.

        Module: mxlpy.core
        """

        def compare(report: extra.Report, other: extra.Report, model: str) -> float:
            """Compare reports.

            Requires: gap
            """

        def plot_reports(reports: Reports) -> None:
            """Plot reports.

            Module: mxlpy.viz
            Name: reports
            """
    ''',
}


def _write_repo(root: Path, files: dict[str, str] = FILES) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip())
    (root / "docs").mkdir(exist_ok=True)
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "source": [
                    "from mxlpy import simulate, Model\n",
                    "%matplotlib inline\n",
                    "simulate(Model())",
                ],
            }
        ]
    }
    (root / "docs" / "demo.ipynb").write_text(json.dumps(nb))
    return root


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_repo(tmp_path_factory.mktemp("repo"))


@pytest.fixture(scope="module")
def built(repo: Path) -> tuple[Graph, BuildReport]:
    return build(repo)


def _edges(g: Graph, etype: str) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in g.edges if e.type == etype}


def test_code_nodes_and_aliases(built: tuple[Graph, BuildReport]) -> None:
    g, report = built
    assert report.ok, report
    sim = g.nodes["mxlpy.core.simulate"]
    assert sim.kind == "function"
    assert sim.name == "simulate"
    assert "mxlpy.simulate" in sim.aliases
    assert sim.signature() == "(model: Model, runner: Runner | None = None) -> Result"
    assert g.nodes["mxlpy.core.Model.run_once"].kind == "method"


def test_code_edges(built: tuple[Graph, BuildReport]) -> None:
    g, _ = built
    assert ("mxlpy.core.simulate", "mxlpy.core.Model.run_once") in _edges(g, "calls")
    assert ("mxlpy.core.simulate", "mxlpy.util.helper") in _edges(g, "calls")
    assert ("mxlpy.core.FastRunner.run", "mxlpy.core.Model.run_once") in _edges(
        g, "calls"
    )
    uses = {(e.source, e.target, e.role) for e in g.edges if e.type == "uses_type"}
    assert ("mxlpy.core.simulate", "mxlpy.core.Model", "param") in uses
    assert ("mxlpy.core.simulate", "mxlpy.core.Result", "return") in uses
    assert ("mxlpy.core.Result", "mxlpy.core.Model", "field") not in uses
    assert ("mxlpy.core.SlowRunner", "mxlpy.core.FastRunner") in _edges(g, "inherits")
    structural = {
        (e.source, e.target)
        for e in g.edges
        if e.type == "implements" and e.role == "structural"
    }
    assert ("mxlpy.core.FastRunner", "mxlpy.core.Runner") in structural
    assert ("mxlpy.core", "mxlpy.util") in _edges(g, "imports")
    assert ("mxlpy.core", "mxlpy.core.Model") in _edges(g, "contains")


def test_tests_and_notebooks(built: tuple[Graph, BuildReport]) -> None:
    g, _ = built
    test = "test:tests/test_core.py::test_simulate"
    tested = _edges(g, "tested_by")
    assert ("mxlpy.core.simulate", test) in tested
    assert ("mxlpy.core.Model", test) in tested  # through the `_model` helper
    assert ("mxlpy.core.simulate", "nb:docs/demo.ipynb") in _edges(g, "documented_in")


def test_planned_and_capabilities(built: tuple[Graph, BuildReport]) -> None:
    g, _ = built
    analyse = g.nodes["mxlpy.extra.analyse"]
    assert analyse.status == "planned"
    assert analyse.issue == 1
    assert g.nodes["mxlpy.extra"].status == "planned"
    # extension: the code class stays, its new method is planned
    assert g.nodes["mxlpy.core.Model"].status == "code"
    assert g.nodes["mxlpy.core.Model.summary"].status == "planned"
    assert ("mxlpy.core.Model", "mxlpy.core.Model.summary") in _edges(g, "contains")
    assert ("mxlpy.extra.analyse", "mxlpy.core.simulate") in _edges(g, "calls")
    assert ("mxlpy.extra.analyse", "mxlpy.extra.Report") in _edges(g, "uses_type")
    assert ("mxlpy.extra.analyse", "cap:simulation") in _edges(g, "requires_capability")
    assert ("mxlpy.extra.analyse", "issue:1") in _edges(g, "part_of")
    assert g.nodes["cap:simulation"].status == "implemented"
    assert g.nodes["cap:analysis"].status == "planned"
    assert g.nodes["cap:gap"].status == "none"


def test_planned_type_alias_and_name(built: tuple[Graph, BuildReport]) -> None:
    g, _ = built
    alias = g.nodes["mxlpy.core.Reports"]
    assert (alias.kind, alias.status, alias.doc) == (
        "type_alias",
        "planned",
        "Several reports.",
    )
    assert ("mxlpy.core.Reports", "mxlpy.extra.Report") in _edges(g, "uses_type")
    # `Name:` renames the symbol (here: `plot_reports` -> `viz.reports`)
    assert g.nodes["mxlpy.viz.reports"].status == "planned"
    assert ("mxlpy.viz.reports", "mxlpy.core.Reports") in _edges(g, "uses_type")


def test_issue_links(built: tuple[Graph, BuildReport]) -> None:
    g, _ = built
    assert issue_pairs(g, "derived") == {(1, 2)}
    assert issue_pairs(g, "declared") == {(1, 2)}
    assert "I1 --> I2" in mermaid(g)


def test_queries(built: tuple[Graph, BuildReport]) -> None:
    g, _ = built
    idx = q.Index.build(g)
    assert q.resolve(g, "simulate") == ["mxlpy.core.simulate"]
    assert q.resolve(g, "#1") == ["issue:1"]
    assert q.resolve(g, "gap") == ["cap:gap"]
    deps = q.deps(idx, "mxlpy.extra.analyse")
    ids = {n["id"] for n in deps["nodes"]}
    assert {"mxlpy.core.simulate", "cap:simulation", "mxlpy.extra.Report"} <= ids
    # capabilities pass on to their providers
    deps2 = q.deps(idx, "mxlpy.extra.analyse", depth=2)
    assert any(
        n["id"] == "mxlpy.core.simulate" and n["depth"] == 1 for n in deps2["nodes"]
    )
    impact = q.impact(idx, "mxlpy.core.Model.run_once")
    affected = {n["id"] for n in impact["nodes"]}
    assert "mxlpy.core.simulate" in affected
    assert "mxlpy.extra.analyse" in affected  # planned code calling simulate
    assert "test:tests/test_core.py::test_simulate" in impact["tests"]
    p = q.path(idx, "mxlpy.extra.analyse", "mxlpy.core.Model.run_once")
    assert [n["id"] for n in p["nodes"]] == [
        "mxlpy.core.simulate",
        "mxlpy.core.Model.run_once",
    ]
    missing = q.missing(idx, "issue:2")
    assert [r["capability"] for r in missing["missing"]] == ["cap:gap"]
    assert "mxlpy.util.unused" in q.untested(idx)


def test_check_detects_problems(tmp_path: Path) -> None:
    files = dict(FILES)
    files["graph/capabilities.yaml"] = (
        textwrap.dedent(FILES["graph/capabilities.yaml"])
        + "broken:\n  providers: [does.not.exist]\n"
    )
    files["graph/planned/3_bad.pyi"] = '''
        """Bad stub.

        Module: mxlpy.extra
        Issue: 3
        """

        from mxlpy import Model

        def simulate(model: Model) -> float:
            """Already implemented (name collides with code).

            Module: mxlpy.core
            """

        def other(model: Model) -> Missing:
            """Unknown names.

            Requires: unknown_capability
            """
    '''
    _, report = build(_write_repo(tmp_path, files))
    text = "\n".join(report.errors)
    assert "does.not.exist" in text
    assert "unknown_capability" in text
    assert "Missing" in text
    assert any(
        "is implemented as `mxlpy.core.simulate`" in d for d in report.implemented
    )
    assert any("param `runner` added" in d for d in report.implemented)


SKELETON = {
    "src/mxlpy/_planned.py": """
        def todo(issue, *uses):
            raise NotImplementedError


        def planned(issue):
            return lambda cls: cls
    """,
    "src/mxlpy/skel.py": """
        from mxlpy._planned import planned, todo
        from mxlpy.core import Model, Result, simulate


        @planned(7)
        class Plan:
            name: str

            def describe(self) -> str:
                return self.name

            def later(self) -> str:
                todo(8)


        def make_plan(model: Model) -> Plan:
            res = simulate(model)
            todo(7, res)


        def extended(model: Model, new: float | None = None) -> Result:
            if new is not None:
                todo(7)
            return simulate(model)
    """,
    "graph/planned/7_skeleton.pyi": '''
        """Skeleton feature (header only).

        Issue: 7
        Title: skeleton
        Blocked-by: 1
        """
    ''',
}


def test_skeleton_code(tmp_path: Path) -> None:
    files = {**FILES, **SKELETON}
    files["graph/capabilities.yaml"] = (
        textwrap.dedent(FILES["graph/capabilities.yaml"])
        + "planning:\n  providers: [skel.make_plan]\n"
    )
    g, report = build(_write_repo(tmp_path, files))
    assert report.ok, report
    make = g.nodes["mxlpy.skel.make_plan"]
    assert (make.status, make.issue) == ("planned", 7)
    assert ("mxlpy.skel.make_plan", "mxlpy.core.simulate") in _edges(g, "calls")
    assert g.nodes["mxlpy.skel.Plan"].status == "planned"
    assert g.nodes["mxlpy.skel.Plan.describe"].issue == 7  # member of a planned class
    assert g.nodes["mxlpy.skel.Plan.later"].issue == 8  # own todo wins
    # a guard plans only a part: the function stays code
    assert g.nodes["mxlpy.skel.extended"].status == "code"
    assert ("mxlpy.skel.extended", "issue:7") in _edges(g, "part_of")
    # capabilities provided only by skeleton code are planned, not implemented
    assert g.nodes["cap:planning"].status == "planned"
    assert g.nodes["issue:7"].file is not None  # header stub
    idx = q.Index.build(g)
    rows = {r["id"]: r for r in q.planned(idx, "issue:7")}
    assert rows["mxlpy.skel.extended"]["partial"]
    assert not rows["mxlpy.skel.make_plan"]["partial"]
    assert "mxlpy.skel.Plan.later" not in rows


def test_skeleton_marker_needs_literal_issue(tmp_path: Path) -> None:
    files = {**FILES, **SKELETON}
    files["src/mxlpy/bad.py"] = """
        from mxlpy._planned import todo

        N = 3


        def f() -> None:
            todo(N)
    """
    _, report = build(_write_repo(tmp_path, files))
    assert any("literal issue number" in e for e in report.errors)


def test_lint_rules(built: tuple[Graph, BuildReport]) -> None:
    g, _ = built
    findings = lint(g)
    by_key = {(f["rule"], f["key"]): f for f in findings}
    # `model` is a Model in code but a str in the planned `compare`
    assert set(by_key["name-types", "model"]["variants"]) == {"Model", "str"}
    baseline = {"name-types": {"model": ["Model"]}}
    new = new_findings(findings, baseline)
    assert any(f["key"] == "model" and f["new_variants"] == ["str"] for f in new)
    assert normalise("Optional['mxlpy.core.Model']") == "Model"
    assert normalise("B | A | None") == "A|B"
    assert normalise("dict[str, A | B] | C") == "C|dict[str,A|B]"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_core_matches_python(
    built: tuple[Graph, BuildReport], tmp_path: Path
) -> None:
    g, _ = built
    idx = q.Index.build(g)
    cases = [
        ["resolve", "simulate"],
        ["resolve", "Model"],
        ["deps", "mxlpy.extra.analyse", 1],
        ["deps", "mxlpy.extra.analyse", None],
        ["rdeps", "mxlpy.core.Model", 2],
        ["impact", "mxlpy.core.Model.run_once"],
        ["path", "mxlpy.extra.analyse", "mxlpy.core.Model.run_once"],
        ["missing", "issue:2"],
        ["missing", "issue:1"],
        ["untested"],
    ]
    expected = []
    for case in cases:
        name, *args = case
        if name == "resolve":
            expected.append(q.resolve(g, args[0]))
        elif name in ("deps", "rdeps"):
            expected.append(getattr(q, name)(idx, args[0], depth=args[1]))
        elif name == "impact":
            expected.append(q.impact(idx, args[0]))
        elif name == "path":
            expected.append(q.path(idx, args[0], args[1]))
        elif name == "missing":
            expected.append(q.missing(idx, args[0]))
        else:
            expected.append(q.untested(idx))
    graph_file = tmp_path / "graph.json"
    g.write(graph_file, compact=True)  # the viewer reads the compact encoding
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps(cases))
    script = """
        require(process.argv[1]);
        const fs = require("fs");
        const C = globalThis.MxlGraphCore;
        const idx = C.buildIndex(JSON.parse(fs.readFileSync(process.argv[2])));
        const out = JSON.parse(fs.readFileSync(process.argv[3])).map(([name, ...a]) => {
          if (name === "resolve") return C.resolve(idx, a[0]);
          if (name === "deps" || name === "rdeps") return C[name](idx, a[0], undefined, a[1]);
          if (name === "impact") return C.impact(idx, a[0]);
          if (name === "path") return C.path(idx, a[0], a[1]);
          if (name === "missing") return C.missing(idx, a[0]);
          return C.untested(idx);
        });
        process.stdout.write(JSON.stringify(out));
    """
    res = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "node",
            "-e",
            textwrap.dedent(script),
            str(ROOT / "docs/assets/graph/core.js"),
            str(graph_file),
            str(cases_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(res.stdout) == json.loads(json.dumps(expected))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_layers() -> None:
    # d -> c -> b -> a plus the implied d -> b; e <-> f is a cycle on top of d
    pairs = [
        ["d", "c"],
        ["c", "b"],
        ["d", "b"],
        ["b", "a"],
        ["e", "f"],
        ["f", "e"],
        ["e", "d"],
    ]
    script = """
        require(process.argv[1]);
        const pairs = JSON.parse(process.argv[2]);
        const r = globalThis.MxlGraphCore.layers(["f", "e", "d", "c", "b", "a", "x"], pairs);
        process.stdout.write(JSON.stringify(r));
    """
    res = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "node",
            "-e",
            textwrap.dedent(script),
            str(ROOT / "docs/assets/graph/core.js"),
            json.dumps(pairs),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(res.stdout) == {
        "rank": {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 4, "x": 0},
        "cycles": [["e", "f"]],
        "reduced": [
            ["b", "a"],
            ["c", "b"],
            ["d", "c"],
            ["e", "d"],
            ["e", "f"],
            ["f", "e"],
        ],
    }
