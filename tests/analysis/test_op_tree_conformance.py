# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""mxl-solvers' op-tree conformance vectors through MxlPy's C executor path (#296).

The vectors (`vendor/conformance`, vendored from mxl-solvers by its
scripts/vendor.sh) hold op trees in the wire semantics of mxl-solvers'
executor with their expected rows. Here they run through MxlPy's own layer:
the test models built with `Model` and compiled by Native, every SET
function compiled by `_native_tree.compile_values` from the vector's
expressions, and the call marshalling of `_native_tree.call_tree`, on each
available backend (llvm, wasm). Values, sensitivities (S, dp/dθ), statuses
and checkpoints are compared. The
Python executor's agreement with the C one runs in
`test_c_executor_equals_python`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy

from mxlpy import Model, analysis
from mxlpy.analysis import _native_tree as nt
from mxlpy.analysis import _ops
from mxlpy.analysis._integrator import Fallbacks, default_integrator
from mxlpy.analysis._model import Ids
from mxlpy.analysis._ops import Checkpoint
from mxlpy.analysis._switch_times import bind_durations
from mxlpy.integrators._native.backends import problem
from mxlpy.integrators._native.compiled import (
    lower_checked,
    shared_augmented,
    shared_plain,
)
from mxlpy.integrators.int_native import Native

VENDOR = Path(__file__).parent / "vendor"
VECTORS = sorted((VENDOR / "conformance").glob("*.json"))
BACKENDS = [b for b in ("llvm", "wasm") if problem(b) is None]
OPS = {"set": 0, "restart": 1, "integrate": 2, "steady": 3, "push": 4, "pop": 5,
       "emit": 6, "emit_state": 7, "discard": 8}  # fmt: skip


def _decay() -> Model:
    m = Model()
    m.add_parameters({"k": 0.5, "x0": 2.0, "a": 0.0})
    m.add_variables({"x": 4.0})
    m.add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    return m


def _conserved() -> Model:
    m = Model()
    m.add_parameters({"kf": 1.0, "kr": 0.5, "A0": 1.0, "B0": 0.5})
    m.add_variables({"A": 1.0, "B": 0.0})
    m.add_reaction(
        "v",
        lambda kf, kr, a, b: kf * a - kr * b,
        args=["kf", "kr", "A", "B"],
        stoichiometry={"A": -1, "B": 1},
    )
    return m


def _growth() -> Model:
    m = Model()
    m.add_parameters({"r": 1.0})
    m.add_variables({"x": 0.0})
    m.add_reaction("v", lambda r: r, args=["r"], stoichiometry={"x": 1})
    return m


MODELS = {"decay": _decay, "conserved": _conserved, "growth": _growth}


def test_vectors_are_vendored_unmodified() -> None:
    lines = (VENDOR / "VENDORED").read_text().splitlines()
    manifest = {
        name: digest
        for digest, name in (
            line.split() for line in lines if line and not line.startswith("#")
        )
    }
    actual = {
        p.relative_to(VENDOR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in VENDOR.rglob("*.json")
    }
    assert actual == manifest
    assert len(VECTORS) >= 11


def _compiled(vec: dict[str, Any], backend: str) -> tuple[nt._Model, nt.Sens | None]:
    m = MODELS[str(vec["model"])]()
    low, _ = lower_checked(m, [])
    entry = shared_plain(m, backend=backend, par_names=low.par_names)
    wrt, directions = vec.get("wrt", []), vec.get("directions", [])
    model = nt._Model(
        m=m,
        structure=(),
        low=low,
        var_names=list(m.get_variable_names()),
        ids=Ids.of(m),
        rhs=entry.compiled,
    )
    # SET's functions from the vector's expressions, in its order
    symbols = {v: sympy.Symbol(f"y{i}") for i, v in enumerate(model.var_names)}
    symbols |= {p: sympy.Symbol(f"p{i}") for i, p in enumerate(low.par_names)}
    for outputs in vec["definition"]["fns"].values():
        exprs = [sympy.parse_expr(str(e), local_dict=symbols) for e in outputs.values()]
        model.fns.append(nt.compile_values(low, exprs, backend, gradient=bool(wrt)))
    if not wrt:
        return model, None
    n_y, n_p = len(model.var_names), len(low.par_names)
    root_p = np.zeros((len(vec["roots"]), len(wrt), n_p))
    for q, name in enumerate(wrt):
        # dp/dθ = I on the fitted parameters, S = 0 (test_op_tree.c)
        root_p[:, q, low.par_names.index(name)] = 1.0
    sens = nt.Sens(
        n_wrt=len(wrt),
        dir_par=[low.par_names.index(k) for k in directions],
        aug_direct=shared_augmented(m, directions, 0, backend=backend, plain=entry)
        if len(directions) == len(wrt)
        else None,
        aug_general=shared_augmented(
            m, directions, len(wrt), backend=backend, plain=entry
        ),
        link=np.asarray(vec["definition"].get("link", []), dtype=float).reshape(
            -1, n_y
        ),
        root_s=np.zeros((len(vec["roots"]), len(wrt), n_y)),
        root_p=root_p,
    )
    return model, sens


def _wire(vec: dict[str, Any], model: nt._Model) -> nt.Wire:
    var = {n: i for i, n in enumerate(model.var_names)}
    par = {n: i for i, n in enumerate(model.low.par_names)}
    fn = {n: i for i, n in enumerate(vec["definition"]["fns"])}
    w = nt.Wire()
    for node in vec["nodes"]:
        w.parent.append(node["parent"])
        w.node_model.append(0)
        w.flags.append(
            (nt.OT_NODE_RECORD if node.get("record", True) else 0)
            | (nt.OT_NODE_CHECKPOINT if node.get("checkpoint", False) else 0)
        )
        w.op_start.append(len(w.op_code))
        w.op_count.append(len(node["ops"]))
        for op in node["ops"]:
            kind = op["op"]
            iargs: list[int] = []
            dargs: list[float] = []
            if kind == "set":
                iargs = [fn.get(op["pre"], -1), fn.get(op["post"], -1)]
                for key, table in (
                    ("pre_params", par), ("pre_variables", var), ("params", par),
                    ("variables", var), ("post_params", par), ("post_variables", var),
                ):  # fmt: skip
                    iargs += [len(op[key]), *(table[n] for n in op[key])]
                dargs = [*op["params"].values(), *op["variables"].values()]
            elif kind == "integrate":
                iargs, dargs = [len(op["grid"])], [op["t_end"], *op["grid"]]
            elif kind == "steady":
                iargs = [
                    0 if op["criterion"] == "windows" else 1,
                    int(op.get("rel_norm", 0)),
                    0 if op["sens"] == "ift" else 1,
                    int(op.get("rows", 1)),
                    int(op.get("at_end", 0)),
                ]
                dargs = [op.get("tol", 1e-6), op.get("t_max", 0.0)]
            elif kind == "emit":
                dargs = [np.nan if op.get("shift") is None else op["shift"]]
            w.op(OPS[kind], iargs, dargs)
    return w


def _close(got: float, want: float, rtol: float, atol: float) -> bool:
    return abs(got - want) <= rtol * abs(want) + atol


CASES = [
    pytest.param(path, solver, backend, id=f"{path.stem}-{solver}-{backend}")
    for path in VECTORS
    for solver in json.loads(path.read_text())["solvers"]
    # Native's methods (DOP853 / DOPRI5 aren't among them)
    if solver in nt.SOLVERS.values()
    for backend in BACKENDS
]


@pytest.mark.parametrize(("path", "solver", "backend"), CASES)
def test_conformance(path: Path, solver: int, backend: str) -> None:
    vec = json.loads(path.read_text())
    model, sens = _compiled(vec, backend)
    wire = _wire(vec, model)
    roots = [
        Checkpoint(offset=r.get("offset", 0.0), variables=r["x"], parameters=r["p"])
        for r in vec["roots"]
    ]
    rows = nt.call_tree(
        backend,
        model,
        wire,
        roots,
        solver=solver,
        rtol=vec["solver_rtol"],
        atol=vec["solver_atol"],
        nmax=0,
        sens=sens,
    )
    exp = vec["expected"]
    wrt = {n: q for q, n in enumerate(vec.get("wrt", []))}
    rtol, atol = vec["rtol"], vec["atol"]
    for k, s in enumerate(exp["status"]):
        got = int(rows.status[k])
        ok = {"ok": got == nt.OT_OK, "skipped": got == nt.OT_SKIPPED}.get(s, got < 0)
        assert ok, f"node {k}: status {got}, expected {s}"
    assert len(rows.node) == len(exp["rows"])
    var = {n: i for i, n in enumerate(model.var_names)}
    par = {n: i for i, n in enumerate(model.low.par_names)}
    for r, row in enumerate(exp["rows"]):
        assert int(rows.node[r]) == row["node"]
        for name, v in row["x"].items():
            assert _close(float(rows.x[r, var[name]]), v, rtol, atol), f"row {r} {name}"
        for w, by_var in row.get("S", {}).items():
            assert rows.s is not None
            for name, v in by_var.items():
                got = float(rows.s[r, wrt[w], var[name]])
                assert _close(got, v, rtol, atol), f"row {r} d{name}/d{w}"
    for cp in exp["checkpoints"]:
        x, p, offset = rows.checkpoints[cp["node"]]
        for name, v in cp["x"].items():
            assert _close(float(x[var[name]]), v, rtol, atol)
        for name, v in (cp.get("p") or {}).items():
            assert _close(float(p[par[name]]), v, rtol, atol)
        if "S" in cp or "P" in cp:
            s_cp, p_cp, _ = rows.sens_checkpoints[cp["node"]]
            for w, by_var in cp.get("S", {}).items():
                for name, v in by_var.items():
                    assert _close(float(s_cp[wrt[w], var[name]]), v, rtol, atol)
            for w, by_par in cp.get("P", {}).items():
                for name, v in by_par.items():
                    assert _close(float(p_cp[wrt[w], par[name]]), v, rtol, atol)
        assert _close(offset, cp["offset"], 1e-12, 1e-12)


def _constant(integrator: Any, _: Any) -> Any:
    return integrator


@pytest.mark.parametrize("integrator", [*BACKENDS, "default"])
def test_c_executor_equals_python(
    integrator: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`analysis.execute`'s scenarios in C (one call per structure) equal Python's.

    Same solver (Native's RADAU5) and the same output grids: equal to the last bit.
    "default" is `analysis.execute`'s own `NativeOrScipy`.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    import test_golden_executor as golden  # noqa: PLC0415

    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": golden.SCENARIOS}]}
    )
    calls: list[int] = []
    original = nt.call_tree

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(nt, "call_tree", counted)
    for assigned in (False, True):
        m = golden._model(assigned=assigned)
        out = {}
        for native in (True, False):
            if integrator == "default":
                choose = partial(default_integrator, fallbacks=Fallbacks())
            else:
                choose = partial(_constant, partial(Native, backend=integrator))  # type: ignore[arg-type]
            ex = _ops.Executor(m, choose, native=native)
            calls.clear()
            with np.errstate(all="ignore"):
                out[native] = ex.execute(
                    _ops.lower(bind_durations(a.scenarios, m)), set(a.scenarios)
                )
            # one call per structure: the base, then `staged`'s edited one
            assert len(calls) == (2 if native else 0)
        assert set(out[True]) == set(out[False])
        for name, want in out[False].items():
            got = out[True][name]
            assert want is not None
            assert got is not None
            assert list(got.columns) == list(want.columns)
            np.testing.assert_array_equal(got.index, want.index)
            np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())


def test_zero_length_step_fails_as_in_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Simulator` refuses a zero-length `IntegrateTo`; the tree runs in Python, and fails."""
    from mxlpy.analysis._spec import Scenario  # noqa: PLC0415

    calls: list[int] = []
    original = nt.call_tree
    monkeypatch.setattr(
        nt, "call_tree", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    s = Scenario(name="z")
    node = _ops.TreeNode(
        s,
        [
            _ops.Edit(()),
            _ops.SetValues(initialise=True),
            _ops.Restart(),
            _ops.IntegrateTo(1.0, steps=2),
            _ops.IntegrateTo(1.0, steps=2),
            _ops.Emit("z"),
        ],
    )
    ex = _ops.Executor(_decay(), partial(_constant, Native))
    with pytest.raises(_ops.ScenarioFailed):
        ex.execute([node], {"z"})
    assert calls == []
