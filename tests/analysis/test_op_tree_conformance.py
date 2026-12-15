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
    NativeUnsupported,
    lower_checked,
    shared_augmented,
    shared_plain,
)
from mxlpy.integrators.int_native import Native

VENDOR = Path(__file__).parent / "vendor"
VECTORS = sorted((VENDOR / "conformance").glob("*.json"))
FITS = sorted((VENDOR / "conformance" / "fit").glob("*.json"))
BACKENDS = [b for b in ("llvm", "wasm") if problem(b) is None]
OPS = {"set": 0, "restart": 1, "integrate": 2, "steady": 3, "push": 4, "pop": 5,
       "emit": 6, "emit_state": 7, "discard": 8, "switch": 9}  # fmt: skip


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


def _isomer() -> Model:
    """decay's x with a second pool y (variables in another order than decay's)."""
    m = Model()
    m.add_parameters({"r": 0.25, "k": 0.5, "x0": 2.0})
    m.add_variables({"y": 0.0, "x": 4.0})
    m.add_reaction(
        "v",
        lambda k, x, r, y: k * x - r * y,
        args=["k", "x", "r", "y"],
        stoichiometry={"x": -1, "y": 1},
    )
    return m


def _forced() -> Model:
    """A non-autonomous model: its INTEGRATEs start on the run's clock (t0 != 0)."""
    m = Model()
    m.add_parameters({"k": 0.5, "a": 2.0})
    m.add_variables({"x": 1.0})
    m.add_reaction(
        "v",
        lambda a, t, k, x: a * t - k * x,
        args=["a", "time", "k", "x"],
        stoichiometry={"x": 1},
    )
    return m


def _kx(k: float, x: float) -> float:
    return k * x


# The fit vectors' derived targets: expression -> function, its arguments
DERIVED = {"k * x": (_kx, ["k", "x"])}

MODELS = {
    "decay": _decay,
    "conserved": _conserved,
    "growth": _growth,
    "isomer": _isomer,
    "forced": _forced,
}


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
    assert FITS


def _definitions(vec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The vector's models by name: its `models`, else its one `model`."""
    if "models" in vec:
        return dict(vec["models"])
    return {
        vec["model"]: {
            "definition": vec["definition"],
            "directions": vec.get("directions", []),
        }
    }


def _compiled(
    vec: dict[str, Any], backend: str
) -> tuple[list[nt._Model], list[nt.Sens] | None, dict[str, int]]:
    """Every model of the vector compiled, its sensitivities, its index by name."""
    wrt = vec.get("wrt", [])
    models: list[nt._Model] = []
    sens: list[nt.Sens] = []
    index: dict[str, int] = {}
    for name, spec in _definitions(vec).items():
        m = MODELS[name]()
        for d, expr in spec.get("derived", {}).items():
            fn, args = DERIVED[expr]
            m.add_derived(d, fn, args=args)
        low, _ = lower_checked(m, [])
        entry = shared_plain(m, backend=backend, par_names=low.par_names)
        directions = spec.get("directions", [])
        model = nt._Model(
            m=m,
            structure=(name,),
            low=low,
            var_names=list(m.get_variable_names()),
            ids=Ids.of(m),
            rhs=entry.compiled,
            entry=entry,
        )
        # SET's functions from the vector's expressions, in its order
        symbols = {v: sympy.Symbol(f"y{i}") for i, v in enumerate(model.var_names)}
        symbols |= {p: sympy.Symbol(f"p{i}") for i, p in enumerate(low.par_names)}
        for outputs in spec["definition"]["fns"].values():
            exprs = [
                sympy.parse_expr(str(e), local_dict=symbols) for e in outputs.values()
            ]
            model.fns.append(nt.compile_values(low, exprs, backend, gradient=bool(wrt)))
        index[name] = len(models)
        models.append(model)
        n_y = len(model.var_names)
        sens.append(
            nt.Sens(
                n_wrt=len(wrt),
                dir_par=[low.par_names.index(k) for k in directions],
                aug_direct=shared_augmented(
                    m, directions, 0, backend=backend, plain=entry
                )
                if len(directions) == len(wrt)
                else None,
                aug_general=shared_augmented(
                    m, directions, len(wrt), backend=backend, plain=entry
                ),
                link=np.asarray(
                    spec["definition"].get("link", []), dtype=float
                ).reshape(-1, n_y),
            )
        )
    return models, (sens if wrt else None), index


def _switch(
    op: dict[str, Any],
    vec: dict[str, Any],
    source: nt._Model,
    target: nt._Model,
    index: dict[str, int],
) -> tuple[list[int], list[float]]:
    """A vector's SWITCH on MxlPy's models: its gather by name, in their orders."""
    defs = _definitions(vec)
    src_def = defs[source.structure[0]]["definition"]
    dst_def = defs[op["model"]]["definition"]
    sx, sp = list(src_def["variables"]), list(src_def["parameters"])
    dx, dp = list(dst_def["variables"]), list(dst_def["parameters"])
    # target name -> source name (None: added), and the added names' values / rows
    from_x = {
        k: sx[i] if i >= 0 else None for k, i in zip(dx, op["src_x"], strict=True)
    }
    from_p = {
        k: sp[i] if i >= 0 else None for k, i in zip(dp, op["src_p"], strict=True)
    }
    added = [k for k, v in from_x.items() if v is None]
    added += [k for k, v in from_p.items() if v is None]
    values = dict(zip(added, op["defaults"], strict=True))
    rows = dict(zip(added, op["default_rows"], strict=False))
    src_x = [
        -1 if (n := from_x[k]) is None else source.var_names.index(n)
        for k in target.var_names
    ]
    src_p = [
        -1 if (n := from_p[k]) is None else source.low.par_names.index(n)
        for k in target.low.par_names
    ]
    order = [k for k, i in zip(target.var_names, src_x, strict=True) if i < 0]
    order += [k for k, i in zip(target.low.par_names, src_p, strict=True) if i < 0]
    dargs = [values[k] for k in order]
    if vec.get("wrt"):
        dargs += [v for k in order for v in rows[k]]
    return [index[op["model"]], *src_x, *src_p], dargs


def _wire(
    vec: dict[str, Any], models: list[nt._Model], index: dict[str, int]
) -> nt.Wire:
    defs = _definitions(vec)
    w = nt.Wire()
    for node in vec["nodes"]:
        current = index[node["model"] if "model" in node else vec["model"]]
        w.parent.append(node["parent"])
        w.node_model.append(current)
        w.flags.append(
            (nt.OT_NODE_RECORD if node.get("record", True) else 0)
            | (nt.OT_NODE_CHECKPOINT if node.get("checkpoint", False) else 0)
        )
        w.op_start.append(len(w.op_code))
        w.op_count.append(len(node["ops"]))
        for op in node["ops"]:
            model = models[current]
            var = {n: i for i, n in enumerate(model.var_names)}
            par = {n: i for i, n in enumerate(model.low.par_names)}
            fn = {
                n: i
                for i, n in enumerate(defs[model.structure[0]]["definition"]["fns"])
            }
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
            elif kind == "switch":
                target = index[op["model"]]
                iargs, dargs = _switch(op, vec, model, models[target], index)
                current = target
            o = w.op(OPS[kind], iargs, dargs)
            if "tau" in op:
                # a moving step boundary: dτ_start / dθ, dτ_end / dθ by wrt name
                w.set_tau(
                    o,
                    np.array([op["tau"]["start"].get(k, 0.0) for k in vec["wrt"]]),
                    np.array([op["tau"]["end"].get(k, 0.0) for k in vec["wrt"]]),
                )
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
    models, sens, index = _compiled(vec, backend)
    wire = _wire(vec, models, index)
    wrt = {n: q for q, n in enumerate(vec.get("wrt", []))}
    starts = [
        models[index[node.get("model", vec["model"])]]
        for node in vec["nodes"]
        if node["parent"] < 0
    ]
    roots = [
        Checkpoint(offset=r.get("offset", 0.0), variables=r["x"], parameters=r["p"])
        for r in vec["roots"]
    ]
    root_sens = None
    if sens is not None:
        root_sens = []
        for mo in starts:
            p = np.zeros((len(wrt), len(mo.low.par_names)))
            for name, q in wrt.items():
                # dp/dθ = I on the fitted parameters, S = 0 (test_op_tree.c)
                if name in mo.low.par_names:
                    p[q, mo.low.par_names.index(name)] = 1.0
            root_sens.append((np.zeros((len(wrt), len(mo.var_names))), p))
    exp = vec["expected"]
    call = partial(
        nt.call_tree,
        backend,
        models,
        wire,
        roots,
        solver=solver,
        rtol=vec["solver_rtol"],
        atol=vec["solver_atol"],
        nmax=0,
        sens=sens,
        root_sens=root_sens,
    )
    if exp.get("rc") == "bad_tree":
        # the host runs such a tree in Python
        with pytest.raises(NativeUnsupported, match="a bad op tree"):
            call()
        return
    rows = call()
    rtol, atol = vec["rtol"], vec["atol"]
    for k, s in enumerate(exp["status"]):
        got = int(rows.status[k])
        ok = {"ok": got == nt.OT_OK, "skipped": got == nt.OT_SKIPPED}.get(s, got < 0)
        assert ok, f"node {k}: status {got}, expected {s}"
    assert len(rows.node) == len(exp["rows"])
    for r, row in enumerate(exp["rows"]):
        assert int(rows.node[r]) == row["node"]
        # x / S by name in the model of the op that recorded the row
        mo = models[int(rows.model[r])]
        var = {n: i for i, n in enumerate(mo.var_names)}
        assert set(row["x"]) == set(var), f"row {r}"
        for name, v in row["x"].items():
            assert _close(float(rows.x[r][var[name]]), v, rtol, atol), f"row {r} {name}"
        for w, by_var in row.get("S", {}).items():
            assert rows.s is not None
            for name, v in by_var.items():
                got = float(rows.s[r][wrt[w], var[name]])
                assert _close(got, v, rtol, atol), f"row {r} d{name}/d{w}"
    _, end_model = wire.models_of()
    for cp in exp["checkpoints"]:
        x, p, offset = rows.checkpoints[cp["node"]]
        mo = models[end_model[cp["node"]]]
        var = {n: i for i, n in enumerate(mo.var_names)}
        par = {n: i for i, n in enumerate(mo.low.par_names)}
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
    """`analysis.execute`'s scenarios in C (one call, edits as SWITCHes) equal Python's.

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
            # one call for every tree, `staged`'s edit a SWITCH in it
            assert len(calls) == (1 if native else 0)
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


LOWERING = sorted((VENDOR / "conformance" / "lowering").glob("*.json"))


@pytest.mark.parametrize("path", LOWERING, ids=[p.stem for p in LOWERING])
def test_lowering_vectors(path: Path) -> None:
    """Scenario-level SWITCHes: MxlPy's lowering matches names as every host must.

    Per switch (from one structure, mxl-schemas model edits, to another): the
    target's variables / parameters with the source name each comes from, the
    added names' defaults and, for `wrt`, their rows d default / dθ.
    """
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    vec = json.loads(path.read_text())
    m = MODELS[vec["model"]]()
    wrt = list(vec["wrt"])
    backend = BACKENDS[0]
    setup = _setup(m, wrt, [], y0_from_model=True, displacement=1e-3)
    carrier = _ops.ForwardCarrier(setup=setup, wrt=wrt)
    executor = _ops.Executor(m, partial(_constant, Native), carrier=carrier)
    table = nt._Table(executor, backend)
    base = table.get(())
    directions = {base: list(setup.compiled_wrt)}
    lowering = nt.Lowering(
        table.models,
        backend,
        resolve=table,
        tolerance=1e-6,
        rel_norm=False,
        gradient=True,
        mode="forward",
        switch_rows=nt.forward_switch_rows(carrier, table, directions, {}),
    )
    for switch in vec["switches"]:
        source = table.get(_ops._structure(switch["from"]))
        if source not in directions:
            lowering._switch(base, source)
        target = table.get(_ops._structure(switch["to"]))
        lowering._switch(source, target)
        w = lowering.wire
        assert w.op_code[-1] == nt.OT_SWITCH
        a, b = table.models[source], table.models[target]
        iargs = w.iargs[w.op_iarg[-1] :]
        dargs = w.dargs[w.op_darg[-1] :]
        assert iargs[0] == target
        src_x = iargs[1 : 1 + len(b.var_names)]
        src_p = iargs[
            1 + len(b.var_names) : 1 + len(b.var_names) + len(b.low.par_names)
        ]
        exp = switch["expected"]
        assert {
            k: a.var_names[i] if i >= 0 else None
            for k, i in zip(b.var_names, src_x, strict=True)
        } == exp["variables"]
        assert {
            k: a.low.par_names[i] if i >= 0 else None
            for k, i in zip(b.low.par_names, src_p, strict=True)
        } == exp["parameters"]
        added = [k for k, i in zip(b.var_names, src_x, strict=True) if i < 0]
        added += [k for k, i in zip(b.low.par_names, src_p, strict=True) if i < 0]
        n = len(added)
        assert dict(zip(added, dargs[:n], strict=True)) == exp["defaults"]
        rows = np.asarray(dargs[n:]).reshape(n, len(wrt))
        for k, row in zip(added, rows, strict=True):
            np.testing.assert_allclose(row, exp["default_rows"][k], atol=1e-12)


def test_node_models_only_count_rows_handed_on() -> None:
    """A discarded run's model isn't among the node's row models (fit targets, C's init)."""
    m = MODELS["isomer"]()
    executor = _ops.Executor(m, partial(_constant, Native))
    table = nt._Table(executor, BACKENDS[0])
    base = table.get(())
    clamp = _ops._structure([{"clampVariable": "y", "to": 0.5}])
    lowering = nt.Lowering(
        table.models, BACKENDS[0], resolve=table, tolerance=1e-6, rel_norm=False
    )
    ops: list[_ops.Op] = [
        _ops.Restart(),
        _ops.IntegrateTo(1.0),
        _ops.Discard(),
        _ops.Edit(clamp),
        _ops.Restart(),
        _ops.IntegrateTo(1.0),
        _ops.Emit("a"),
    ]
    node = _ops.TreeNode(analysis.Scenario(name="a"), ops)
    info = lowering.node(node, ops, -1, base, record=True)
    assert info.models == {table.get(clamp)}
    assert info.end == table.get(clamp)


FIT_CASES = [
    pytest.param(path, solver, backend, id=f"{path.stem}-{solver}-{backend}")
    for path in FITS
    for solver in json.loads(path.read_text())["solvers"]
    if solver in nt.SOLVERS.values()
    for backend in BACKENDS
]


def _fit_args(
    vec: dict[str, Any],
    models: list[nt._Model],
    index: dict[str, int],
    wire: nt.Wire,
    handles: list[int],
    *,
    solver: int,
) -> list[Any]:
    """`mxn_fit_init_tree`'s arguments for a fit vector (`fit._native_tree.init_args`)."""
    defs = _definitions(vec)
    names = list(defs)
    root_x: list[float] = []
    root_p: list[float] = []
    starts = [index[n["model"]] for n in vec["nodes"] if n["parent"] < 0]
    for r, i in zip(vec["roots"], starts, strict=True):
        root_x += [r["x"][k] for k in models[i].var_names]
        root_p += [r["p"][k] for k in models[i].low.par_names]
    n_theta = len(vec["theta"])
    theta_idx = [
        -1 if q is None else models[index[n]].low.par_names.index(q)
        for n in names
        for q in defs[n]["theta"]
    ]
    targets = vec["targets"]
    kinds = [0 if t["kind"] == "state" else 1 for t in targets]
    tindex = []
    for n in names:
        mo = models[index[n]]
        for t in targets:
            table = mo.var_names if t["kind"] == "state" else list(defs[n]["derived"])
            tindex.append(table.index(t["name"]) if t["name"] in table else -1)
    obs_n = [n["obs_n"] for n in vec["nodes"]]
    obs_off = list(np.cumsum([0, *obs_n[:-1]]).astype(int))
    data = np.array([np.nan if d is None else d for d in vec["data"]], dtype=float)
    return [
        ("i", len(handles)), ("ints", [handles[index[n]] for n in names]),
        ("i", len(wire.parent)), ("ints", wire.parent), ("ints", wire.node_model),
        ("ints", wire.op_start), ("ints", wire.op_count),
        ("i", len(wire.op_code)), ("ints", wire.op_code), ("null", None), ("null", None),
        ("ints", wire.op_iarg), ("ints", wire.op_darg),
        ("i", len(wire.iargs)), ("ints", wire.iargs),
        ("i", len(wire.dargs)), ("doubles", np.asarray(wire.dargs, dtype=float)),
        ("doubles", np.asarray(root_x, dtype=float)),
        ("doubles", np.asarray(root_p, dtype=float)),
        ("i", n_theta), ("doubles", np.asarray(vec["theta0"], dtype=float)),
        ("ints", theta_idx), ("ints", [int(f) for f in vec["log"]]),
        ("i", len(targets)), ("ints", kinds), ("ints", tindex),
        ("doubles", np.asarray(vec["scale"], dtype=float)),
        ("ints", obs_off), ("ints", obs_n),
        ("i", int(sum(obs_n))), ("doubles", data),
        ("i", solver), ("d", vec["solver_rtol"]), ("d", vec["solver_atol"]),
    ]  # fmt: skip


@pytest.mark.parametrize(("path", "solver", "backend"), FIT_CASES)
def test_fit_conformance(path: Path, solver: int, backend: str) -> None:
    """A fit vector through `mxn_fit_init_tree` with MxlPy's compiled models.

    Predictions, residuals and the Jacobian at θ0, then the fitted θ.
    """
    from mxlpy.fit._native import _adapter  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import shared_derived  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    vec = json.loads(path.read_text())
    # the nodes are the vector's wire; θ are its sensitivity directions
    fvec = {**vec, "wrt": vec["theta"]}
    models, sens, index = _compiled(fvec, backend)
    assert sens is not None
    wire = _wire(fvec, models, index)
    defs = _definitions(vec)
    exp = vec["expected"]
    m_rows, n_theta = len(vec["data"]), len(vec["theta"])
    adapter = _adapter(backend)
    with _LOCK:
        handles: list[int] = []
        try:
            for name, i in index.items():
                derived = list(defs[name]["derived"])
                mo = models[i]
                fns = (
                    shared_derived(mo.m, mo.low.par_names, derived, backend=backend,
                                   plain=mo.entry)
                    if derived
                    else None
                )  # fmt: skip
                handles.append(
                    nt._register(adapter.call, mo, sens[i], derived=fns,
                                 n_derived=len(derived))
                )  # fmt: skip
            assert adapter.set_priors([("i", 0), *[("ints", [])] * 2,
                                       *[("doubles", [])] * 4]) == 0  # fmt: skip
            args = _fit_args(vec, models, index, wire, handles, solver=solver)
            assert int(adapter.call("mxn_fit_init_tree", args)) == 0
            pred = np.zeros(m_rows)
            jac = np.zeros(m_rows * n_theta)
            adapter.call("mxn_fit_predictions", [("out", pred)])
            adapter.call("mxn_fit_jacobian", [("out", jac)])
            info = 5
            for _ in range(200):
                info = adapter.chunk(20)
                if info != 5:
                    break
            theta = adapter.params(n_theta)
        finally:
            adapter.free()
            for h in handles:
                adapter.call("mxn_model_remove", [("i", h)])
    rtol, atol = vec["rtol"], vec["atol"]
    data = [np.nan if d is None else d for d in vec["data"]]
    scale = np.repeat(
        np.tile(vec["scale"], len(vec["nodes"])),
        [n["obs_n"] for n in vec["nodes"] for _ in vec["targets"]],
    )
    jac = jac.reshape(n_theta, m_rows).T
    for i in range(m_rows):
        if (want := exp["model"][i]) is not None:
            assert _close(float(pred[i]), want, rtol, atol), f"model {i}"
        res = 0.0 if np.isnan(data[i]) else (pred[i] - data[i]) / scale[i]
        assert _close(float(res), exp["residuals"][i], rtol, atol), f"residual {i}"
        for r in range(n_theta):
            want = exp["jacobian"][i][r]
            assert _close(float(jac[i, r]), want, rtol, atol), f"jacobian {i}, {r}"
    assert 1 <= info <= 4, f"info {info}"
    for got, want in zip(theta, exp["theta"], strict=True):
        assert _close(float(got), want, vec["fit_rtol"], 0.0)


###############################################################################
# Adjoints (mxn_run_tree_taped / mxn_tree_backward)
###############################################################################

ADJOINTS = sorted((VENDOR / "conformance" / "adjoint").glob("*.json"))
ADJOINT_CASES = [
    pytest.param(path, solver, backend, id=f"{path.stem}-{solver}-{backend}")
    for path in ADJOINTS
    for solver in json.loads(path.read_text())["solvers"]
    if solver in nt.SOLVERS.values()
    for backend in BACKENDS
]


def _taped_wire(
    vec: dict[str, Any], models: list[nt._Model], index: dict[str, int]
) -> tuple[nt.Wire, list[int], list[int]]:
    """The vector's wire, OT_FLAG_TAPE on every INTEGRATE / STEADY, and its op_tau."""
    w = _wire(vec, models, index)
    flags = [1 if c in (OPS["integrate"], OPS["steady"]) else 0 for c in w.op_code]
    return w, flags, list(w.op_tau)


@pytest.mark.parametrize(("path", "solver", "backend"), ADJOINT_CASES)
def test_adjoint_conformance(path: Path, solver: int, backend: str) -> None:
    """The adjoint vectors through MxlPy's compiled models: rows, dθ, λ per root."""
    from mxlpy.adjoint_sensitivities import _discrete  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    vec = json.loads(path.read_text())
    models, _, index = _compiled(vec, backend)
    defs = _definitions(vec)
    derived = [list(defs[mo.structure[0]].get("derived", {})) for mo in models]
    fns = [
        _discrete._compile(mo.m, list(mo.low.par_names), d, backend)
        for mo, d in zip(models, derived, strict=True)
    ]
    wire, flags, tau = _taped_wire(vec, models, index)
    wrt = vec["wrt"]
    roots = [
        (models[index[node.get("model", vec.get("model"))]], r)
        for node, r in zip(
            [n for n in vec["nodes"] if n["parent"] < 0], vec["roots"], strict=True
        )
    ]
    seeds = []
    for mo, _ in roots:
        p = np.zeros((len(wrt), len(mo.low.par_names)))
        for q, name in enumerate(wrt):
            if name in mo.low.par_names:
                p[q, mo.low.par_names.index(name)] = 1.0
        seeds.append(p.ravel())
    exp = vec["expected"]
    call = nt._library(backend)
    with _LOCK:
        handles = [
            nt._register(
                call, mo, None,
                derived=f.adjoint.functions[2:4] if d else None,
                n_derived=len(d),
                taped=(f.jacobian, f.adjoint.functions[1]),
            )
            for mo, d, f in zip(models, derived, fns, strict=True)
        ]  # fmt: skip
        try:
            args = nt._tree_args(wire, handles)
            args[10], args[11] = ("ints", flags), ("ints", tau)
            rc = int(
                call(
                    "mxn_run_tree_taped",
                    [
                        *args,
                        ("doubles", np.array([r["x"][k] for mo, r in roots
                                              for k in mo.var_names])),
                        ("doubles", np.array([r["p"][k] for mo, r in roots
                                              for k in mo.low.par_names])),
                        ("doubles", np.concatenate(seeds)),
                        ("doubles", np.array([r.get("offset", 0.0) for _, r in roots])),
                        ("i", solver), ("d", vec["solver_rtol"]),
                        ("d", vec["solver_atol"]), ("i", 0), ("i", len(wrt)),
                        ("d", 0.0),
                    ],
                )
            )  # fmt: skip
            assert rc == 0
            rows = nt.read_rows(call, models, wire, 0)
            sizes = [
                len(models[int(m)].var_names) + len(derived[int(m)]) for m in rows.model
            ]
            assert int(call("mxn_tape_cot_len", [])) == sum(sizes)
            cot = np.zeros(max(sum(sizes), 1))
            at = 0
            for r, given in enumerate(vec.get("cotangents", [])):
                m = int(rows.model[r])
                slots = [*models[m].var_names, *derived[m]]
                for name, v in given.items():
                    cot[at + slots.index(name)] = v
                at += sizes[r]
            grad = np.zeros(max(len(wrt), 1))
            lam = np.zeros(max(sum(len(mo.var_names) for mo, _ in roots), 1))
            back = int(
                call(
                    "mxn_tree_backward", [("doubles", cot), ("out", grad), ("out", lam)]
                )
            )
            node = int(call("mxn_tape_failed_node", []))
            again = grad.copy()
            back2 = int(
                call(
                    "mxn_tree_backward",
                    [("doubles", cot), ("out", again), ("out", lam)],
                )
            )
        finally:
            call("mxn_tape_free", [])
            call("mxn_tree_free", [])
            for h in handles:
                call("mxn_model_remove", [("i", h)])
    rtol, atol = vec["rtol"], vec["atol"]
    for k, s in enumerate(exp["status"]):
        got = int(rows.status[k])
        ok = {"ok": got == nt.OT_OK, "skipped": got == nt.OT_SKIPPED}.get(s, got < 0)
        assert ok, f"node {k}: status {got}, expected {s}"
    assert len(rows.node) == len(exp["rows"])
    for r, row in enumerate(exp["rows"]):
        mo = models[int(rows.model[r])]
        for name, v in row["x"].items():
            got = float(rows.x[r][mo.var_names.index(name)])
            assert _close(got, v, rtol, atol), f"row {r} {name}"
    if "backward" in exp:
        want = {"unsupported": -103}.get(exp["backward"]["rc"])
        assert back != 0
        if want is not None:
            assert back == want
        if (k := exp["backward"].get("node")) is not None:
            assert node == k
        return
    assert back == 0
    assert back2 == 0
    np.testing.assert_array_equal(again, grad)
    for q, name in enumerate(wrt):
        assert _close(float(grad[q]), exp["gradient"][name], rtol, atol), name
    at = 0
    for (mo, _), want in zip(roots, exp["root_lambda"], strict=True):
        for i, name in enumerate(mo.var_names):
            got = float(lam[at + i])
            assert _close(got, want[name], rtol, atol), f"λ {name}"
        at += len(mo.var_names)
