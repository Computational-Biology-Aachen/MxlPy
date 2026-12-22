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
import importlib.util
import json
import math
import re
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import sympy

from mxlpy import Model, analysis, fit
from mxlpy.analysis import _native_tree as nt
from mxlpy.analysis import _ops
from mxlpy.analysis._integrator import Fallbacks, default_integrator
from mxlpy.analysis._model import Ids
from mxlpy.analysis._ops import Checkpoint
from mxlpy.analysis._switch_times import bind_durations
from mxlpy.integrators._native.backends import problem
from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    library,
    lower_checked,
    shared_augmented,
    shared_plain,
)
from mxlpy.integrators._native.events import event_gradients
from mxlpy.integrators.int_native import Native
from mxlpy.integrators.int_scipy import Scipy
from mxlpy.types import Derived, Event

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pandas as pd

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


def _cos_drive(b: float, w: float, t: float) -> float:
    return b * math.cos(w * t)


def _driven_rate(b: float, w: float, t: float, k: float, x: float) -> float:
    return b * math.cos(w * t) - k * x


def _separable_rate(b: float, w: float, t: float, k: float, x: float) -> float:
    return -k * x**2 * (1 + b * math.sin(w * t))


def _time_reading(rate: Any, b: float) -> Model:
    """x' = rate(b, w, time, k, x): f at a row's own (x, time) (the moving_time_* vectors)."""
    m = Model()
    m.add_parameters({"k": 0.5, "b": b, "w": 3.0})
    m.add_variables({"x": 1.0})
    m.add_reaction("v", rate, args=["b", "w", "time", "k", "x"], stoichiometry={"x": 1})
    return m


def _kx(k: float, x: float) -> float:
    return k * x


# The vectors' derived values: expression -> function, its arguments
DERIVED = {
    "k * x": (_kx, ["k", "x"]),
    "b * cos(w * time)": (_cos_drive, ["b", "w", "time"]),
    "drive * x": (_kx, ["drive", "x"]),
}

MODELS = {
    "decay": _decay,
    "conserved": _conserved,
    "growth": _growth,
    "isomer": _isomer,
    "forced": _forced,
    "driven": partial(_time_reading, _driven_rate, 2.0),
    "separable": partial(_time_reading, _separable_rate, 0.5),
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
        m = MODELS[name]() if "model" not in spec else spec["model"]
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
        if m.get_raw_events():
            start = Checkpoint(0.0, m.get_initial_conditions(), {})
            model.events = nt._compiled_events(m, backend, start)
            if wrt:
                event_gradients(m, backend, model.events)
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
                # dτ_start / dθ, dτ_end / dθ, dO / dθ by wrt name
                w.set_tau(
                    o,
                    *(
                        np.array([op["tau"][row].get(k, 0.0) for k in vec["wrt"]])
                        for row in ("start", "end", "offset")
                    ),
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


###############################################################################
# Events
###############################################################################

EVENTS = sorted((VENDOR / "conformance" / "events").glob("*.json"))
EVENT_CODES = {
    "cascade": -110,
    "limit": -111,
    "value": -112,
    "unsupported": -103,
    "not_converged": -100,
    "grazing": -113,
    "tied": -114,
}
_STEP = re.compile(r"2 \* \((.*)\) - 1")


def _event_model(definition: dict[str, Any], module: Path) -> Model:
    """The vector's model; its functions are written to a module, as Native reads their source."""
    source = []
    args: list[list[str]] = []
    names = {*definition["variables"], *definition["parameters"], "time"}

    def function(expr: str) -> int:
        # Python's source has no arithmetic on conditions
        expr = _STEP.sub(r"1.0 if \1 else -1.0", expr)
        args.append(
            sorted(names & set(re.findall(r"[a-zA-Z_]\w*", expr.replace("-", " "))))
        )
        i = len(args) - 1
        source.append(f"def f{i}({', '.join(args[i])}):\n    return {expr}\n")
        return i

    def optional(expr: str | None) -> int | None:
        return None if expr is None else function(expr)

    rates = {k: function(v["rhs"]) for k, v in definition["variables"].items()}
    events = [
        {
            **{k: optional(ev[k]) for k in ("trigger", "condition", "delay", "priority")},
            "assign": {k: function(v) for k, v in ev["assign"].items()},
        }
        for ev in definition["events"]
    ]  # fmt: skip
    module.write_text("\n\n".join(source))
    spec = importlib.util.spec_from_file_location(module.stem, module)
    assert spec is not None
    assert spec.loader is not None
    functions = importlib.util.module_from_spec(spec)
    sys.modules[module.stem] = functions
    spec.loader.exec_module(functions)

    def derived(i: int) -> Derived:
        return Derived(fn=getattr(functions, f"f{i}"), args=args[i])

    m = Model()
    m.add_parameters(definition["parameters"])
    m.add_variables({k: v["initial"] for k, v in definition["variables"].items()})
    for k, i in rates.items():
        m.add_reaction(
            f"rate_{k}",
            getattr(functions, f"f{i}"),
            args=args[i],
            stoichiometry={k: 1.0},
        )
    events_of = {}
    for n, (ev, fns) in enumerate(zip(definition["events"], events, strict=True)):
        events_of[f"e{n}"] = Event(
            trigger_fn=getattr(functions, f"f{fns['trigger']}"),
            trigger_args=args[fns["trigger"]],
            assignments={k: derived(i) for k, i in fns["assign"].items()},
            condition=derived(fns["condition"]),
            delay=0.0 if fns["delay"] is None else derived(fns["delay"]),
            priority=None if fns["priority"] is None else derived(fns["priority"]),
            direction=ev["direction"],
            once=ev["once"],
            fire_at_initial_time=ev["initial"],
            values_at=ev["values_at"],
            persistent_trigger=ev["persistent"],
        )
    m.add_events(events_of)
    return m


@pytest.mark.parametrize(
    ("path", "solver", "backend"),
    [
        pytest.param(path, solver, backend, id=f"{path.stem}-{solver}-{backend}")
        for path in EVENTS
        for solver in json.loads(path.read_text())["solvers"]
        if solver in nt.SOLVERS.values()
        for backend in BACKENDS
    ],
)
def test_event_conformance(
    path: Path, solver: int, backend: str, tmp_path: Path
) -> None:
    """The models are lowered from Python functions, so this also tests the events' lowering."""
    vec = json.loads(path.read_text())
    name = vec["name"]
    definition = {"fns": {}, **vec["definition"]}
    m = _event_model(definition, tmp_path / f"{name}_{solver}_{backend}.py")
    vec["model"] = name
    wrt = vec.get("wrt", [])
    directions = list(definition["parameters"])
    vec["models"] = {
        name: {"definition": definition, "model": m, "directions": directions}
    }
    for node in vec["nodes"]:
        for op in node["ops"]:
            if op["op"] == "set":
                op.setdefault("pre", None)
                op.setdefault("post", None)
                for key in (
                    "pre_params",
                    "pre_variables",
                    "post_params",
                    "post_variables",
                ):
                    op.setdefault(key, [])
            elif op["op"] == "steady":
                op.setdefault("sens", "ift")
    models, sens, index = _compiled(vec, backend)
    root = Checkpoint(
        0.0,
        {k: v["initial"] for k, v in definition["variables"].items()},
        definition["parameters"],
    )
    var = {n: i for i, n in enumerate(models[0].var_names)}
    par = {n: i for i, n in enumerate(models[0].low.par_names)}
    # every θ is its own value: a parameter's or an initial one's
    seeds = np.zeros((len(wrt), len(var))), np.zeros((len(wrt), len(par)))
    for q, k in enumerate(wrt):
        seeds[k in par][q, (par if k in par else var)[k]] = 1.0
    n_roots = sum(node["parent"] < 0 for node in vec["nodes"])
    rows = nt.call_tree(
        backend,
        models,
        _wire(vec, models, index),
        [root] * n_roots,
        solver=solver,
        rtol=vec["solver_rtol"],
        atol=vec["solver_atol"],
        nmax=0,
        sens=sens,
        root_sens=[seeds] * n_roots if wrt else None,
    )
    rtol, atol = vec["rtol"], vec["atol"]
    exp = vec["expected"]
    for k, s in enumerate(exp["status"]):
        got = int(rows.status[k])
        if (code := exp["codes"].get(str(k))) is not None:
            assert got == EVENT_CODES[code]
        else:
            assert got == {"ok": nt.OT_OK, "skipped": nt.OT_SKIPPED}[s]
    assert [int(n) for n in rows.node] == [row["node"] for row in exp["rows"]]
    # the vectors' t counts on over the runs, rows.t_local doesn't
    one_run = sum(op["op"] == "emit" for n in vec["nodes"] for op in n["ops"]) == 1
    for r, row in enumerate(exp["rows"]):
        if one_run:
            assert _close(float(rows.t_local[r]), row["t"], rtol, atol)
        for k, v in row["x"].items():
            assert _close(float(rows.x[r][var[k]]), v, rtol, atol), f"row {r} {k}"
        for k, v in row.get("p", {}).items():
            assert _close(float(rows.p[r][par[k]]), v, rtol, atol), f"row {r} {k}"
        for q, w in enumerate(wrt):
            assert rows.s is not None
            assert rows.dp is not None
            for k, v in row["S"][w].items():
                got = float(rows.s[r][q, var[k]])
                assert _close(got, v, rtol, atol), f"row {r} d{k}/d{w}"
            for k, v in row["P"][w].items():
                got = float(rows.dp[r][q, par[k]])
                assert _close(got, v, rtol, atol), f"row {r} d{k}/d{w}"
    for cp in exp["checkpoints"]:
        x, p, _ = rows.checkpoints[cp["node"]]
        for k, v in cp["x"].items():
            assert _close(float(x[var[k]]), v, rtol, atol)
        for k, v in cp["p"].items():
            assert _close(float(p[par[k]]), v, rtol, atol)
    if wrt:
        _check_event_adjoints(vec, models, index, solver=solver, backend=backend)


def _check_event_adjoints(
    vec: dict[str, Any],
    models: list[nt._Model],
    index: dict[str, int],
    *,
    solver: int,
    backend: str,
) -> None:
    """Every variable of every row pulled back equals its forward sensitivities."""
    definition, exp, wrt = vec["definition"], vec["expected"], vec["wrt"]
    [mo] = models
    n, names = len(mo.var_names), mo.low.par_names
    root = {
        "x": {k: v["initial"] for k, v in definition["variables"].items()},
        "p": definition["parameters"],
    }
    seed = np.array([[float(p == q) for p in names] for q in wrt])
    code = {int(k): EVENT_CODES[c] for k, c in exp["codes"].items()}
    steady = any(op["op"] == "steady" for node in vec["nodes"] for op in node["ops"])
    if steady and not vec["name"].startswith("event_forward_steady_start"):
        # an event fires on the way in all but these
        code = {0: -115}
    with _taped(
        vec, models, index, [[]], [(mo, root)], [seed.ravel()],
        solver=solver, backend=backend,
    ) as (call, tape, rows):  # fmt: skip
        assert [int(s) for s in rows.status] == [
            code.get(k, nt.OT_OK) for k in range(len(rows.status))
        ]
        if code:
            return
        for r, row in enumerate(exp["rows"]):
            for i, name in enumerate(mo.var_names):
                cot = np.zeros(len(exp["rows"]) * n)
                cot[r * n + i] = 1.0
                grad, lam = np.zeros(len(wrt)), np.zeros(n)
                args = [("doubles", cot), ("out", grad), ("out", lam)]
                assert int(call("mxn_tree_backward", [("i", tape), *args])) == 0
                for q, w in enumerate(wrt):
                    got = grad[q]
                    if w in mo.var_names:
                        got += lam[mo.var_names.index(w)]
                    want = row["S"][w][name]
                    assert _close(float(got), want, vec["rtol"], vec["atol"]), (
                        f"row {r} d{name}/d{w}"
                    )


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


def _dose(x: float, amount: float) -> float:
    return x + amount


def _over(x: float, limit: float) -> float:
    return x - limit


def _halved(k: float) -> float:
    return 0.5 * k


def _due(time: float, at: float) -> float:
    return time - at


def _next(at: float) -> float:
    return at + 1.5


def _event_analysis_model() -> Model:
    """Periodic doses, and a threshold that changes a rate constant once."""
    m = _decay()
    m.add_parameters({"at": 1.0, "amount": 1.0, "limit": 2.2})
    m.add_event(
        "dose",
        _due,
        trigger_args=["time", "at"],
        assignments={
            "x": Derived(fn=_dose, args=["x", "amount"]),
            "at": Derived(fn=_next, args=["at"]),
        },
    )
    m.add_event(
        "slow",
        _over,
        trigger_args=["x", "limit"],
        assignments={"k": Derived(fn=_halved, args=["k"])},
        once=True,
        delay=0.25,
    )
    return m


def _influx(a: float, k: float, x: float) -> float:
    return a - k * x


def _filling_model() -> Model:
    """x fills up to a / k; on its way the influx rises once."""
    m = Model()
    m.add_parameters({"a": 2.0, "k": 1.0, "limit": 1.0})
    m.add_variables({"x": 0.0})
    m.add_reaction("v", _influx, args=["a", "k", "x"], stoichiometry={"x": 1})
    m.add_event(
        "open",
        _over,
        trigger_args=["x", "limit"],
        assignments={"a": Derived(fn=_next, args=["a"])},
        once=True,
    )
    return m


@pytest.mark.parametrize("steady", [False, True], ids=["runs", "steady"])
@pytest.mark.parametrize("integrator", [*BACKENDS, "scipy"])
def test_events_in_c_equal_python(
    integrator: str, *, steady: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs of an event model: output times on events, protocols, `pre`, stages, `from`.

    The C op tree, against `Simulator` with Native (same steps) and with Scipy.
    """
    times = [0.0, 0.5, 1.0, 2.5, 3.0, 5.0]
    runs = {
        "grid": {"simulate": {"kind": "timeCourse", "tEval": times}},
        "child": {
            "from": "grid",
            "parameters": {"amount": 2.0},
            "simulate": {"kind": "timeCourse", "tEval": times},
        },
        "steps": {
            "simulate": {
                "kind": "protocol",
                "tEval": times,
                "steps": [
                    {"duration": 1, "set": {"amount": 2.0}},
                    # x is over the lower limit when the step starts
                    {"duration": 4, "set": {"limit": 1.0}},
                ],
            },
        },
        "prepared": {
            "pre": [{"kind": "timeCourse", "tEval": [0.0, 2.0]}],
            "simulate": {"kind": "timeCourse", "tEval": times},
        },
        "staged": {
            "stages": [
                {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0]}},
                {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0]}},
            ]
        },
    }
    settled = {
        "settled": {
            "pre": [{"kind": "steadyState"}],
            "simulate": {"kind": "timeCourse", "tEval": times},
        },
        "steady": {"simulate": {"kind": "steadyState"}},
    }
    calls: list[int] = []
    original = nt.call_tree
    monkeypatch.setattr(
        nt, "call_tree", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    m = _filling_model() if steady else _event_analysis_model()
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [{"id": "a", "scenarios": settled if steady else runs}],
        }
    )
    before = m.get_parameter_values()
    out = {}
    for native in (True, False):
        backend = BACKENDS[0] if integrator == "scipy" else integrator
        choice: Any = partial(Native, backend=backend, rtol=1e-9, atol=1e-10)
        if integrator == "scipy" and not native:
            choice = partial(Scipy, rtol=1e-9, atol=1e-10)
        calls.clear()
        ex = _ops.Executor(m, partial(_constant, choice), native=native)
        out[native] = ex.execute(_ops.lower(a.scenarios), set(a.scenarios))
        assert len(calls) == int(native)
    assert m.get_parameter_values() == before
    rtol = 1e-6 if integrator == "scipy" else 1e-12
    for name, want in out[False].items():
        got = out[True][name]
        assert want is not None
        assert got is not None
        assert got.index.is_unique
        assert list(got.columns) == list(want.columns)
        np.testing.assert_allclose(got.index, want.index, rtol=1e-14)
        np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=rtol)
    if not steady:
        grid = out[True]["grid"]
        assert grid is not None
        # the state after the dose at its time, and `slow` acting on later rates only
        assert grid["x"].loc[1.0] == pytest.approx(4 * np.exp(-0.5) + 1, rel=1e-7)
        rate = grid["v"] / grid["x"]
        assert rate.iloc[0] == pytest.approx(0.5)
        assert rate.iloc[-1] == pytest.approx(0.25)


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


@contextmanager
def _taped(  # noqa: PLR0917
    vec: dict[str, Any],
    models: list[nt._Model],
    index: dict[str, int],
    derived: list[list[str]],
    roots: list[tuple[nt._Model, dict[str, Any]]],
    seeds: list[np.ndarray],
    *,
    solver: int,
    backend: str,
    max_tape_bytes: float = 0.0,
) -> Iterator[tuple[Any, int, nt.Rows]]:
    """A taped run of the vector: the library's call, the tape's id, the rows."""
    from mxlpy.adjoint_sensitivities import _discrete  # noqa: PLC0415
    from mxlpy.adjoint_sensitivities import _native_tree as _adjoint_tree  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    fns = [
        _discrete._compile(mo.m, list(mo.low.par_names), d, backend, with_events=True)
        for mo, d in zip(models, derived, strict=True)
    ]
    wire, flags, tau = _taped_wire(vec, models, index)
    call = library(backend)
    tape = np.full(1, -1, dtype=np.int32)
    with _LOCK:
        handles = [
            nt._register(
                call, mo, None,
                derived=f.adjoint.functions[2:4] if d else None,
                n_derived=len(d),
                derived_dt=_adjoint_tree._derived_dt(mo, d, backend),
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
                        ("d", vec["solver_atol"]), ("i", 0), ("i", len(vec["wrt"])),
                        ("d", max_tape_bytes), ("iout", tape),
                    ],
                )
            )  # fmt: skip
            assert rc == 0
            yield call, int(tape[0]), nt.read_rows(call, models, wire, 0)
        finally:
            call("mxn_tape_free", [("i", int(tape[0]))])
            call("mxn_tree_free", [])
            for h in handles:
                call("mxn_model_remove", [("i", h)])


@pytest.mark.parametrize(("path", "solver", "backend"), ADJOINT_CASES)
def test_adjoint_conformance(path: Path, solver: int, backend: str) -> None:
    """The adjoint vectors through MxlPy's compiled models: rows, dθ, λ per root."""
    vec = json.loads(path.read_text())
    models, _, index = _compiled(vec, backend)
    defs = _definitions(vec)
    derived = [list(defs[mo.structure[0]].get("derived", {})) for mo in models]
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
    with _taped(
        vec, models, index, derived, roots, seeds, solver=solver, backend=backend
    ) as (call, tape, rows):
        sizes = [
            len(models[int(m)].var_names) + len(derived[int(m)]) for m in rows.model
        ]
        assert int(call("mxn_tape_cot_len", [("i", tape)])) == sum(sizes)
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
                "mxn_tree_backward",
                [
                    ("i", tape),
                    ("doubles", cot),
                    ("out", grad),
                    ("out", lam),
                ],
            )
        )
        node = int(call("mxn_tape_failed_node", [("i", tape)]))
        again = grad.copy()
        back2 = int(
            call(
                "mxn_tree_backward",
                [
                    ("i", tape),
                    ("doubles", cot),
                    ("out", again),
                    ("out", lam),
                ],
            )
        )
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


# Scenario lowering (MxlPy #303) ###########################################


def _sl_flux(k: float, x: float, r: float, y: float) -> float:
    return k * x - r * y


def _sl_forcing(a: float, t: float) -> float:
    return a * t


def _sl_inflow(u: float, k: float, x: float) -> float:
    return u - k * x


def _forced_isomer() -> Model:
    """The isomer pair with a time-dependent input on x (a stage's clock is its own)."""
    m = Model()
    m.add_parameters({"r": 0.25, "k": 0.5, "a": 0.4})
    m.add_variables({"y": 0.0, "x": 4.0})
    m.add_reaction(
        "v", _sl_flux, args=["k", "x", "r", "y"], stoichiometry={"x": -1, "y": 1}
    )
    m.add_reaction("u", _sl_forcing, args=["a", "time"], stoichiometry={"x": 1})
    return m


def _inflow() -> Model:
    m = Model()
    m.add_parameters({"k": 0.5, "u": 0.0})
    m.add_variables({"x": 4.0})
    m.add_reaction("v", _sl_inflow, args=["u", "k", "x"], stoichiometry={"x": 1})
    return m


# each base model with the `definition` a vector carries for it
SCENARIO_MODELS = {
    "forced_isomer": (
        _forced_isomer,
        {
            "variables": {
                "y": {"rhs": "k * x - r * y", "initial": 0.0},
                "x": {"rhs": "a * time - (k * x - r * y)", "initial": 4.0},
            },
            "parameters": {"r": 0.25, "k": 0.5, "a": 0.4},
        },
    ),
    "inflow": (
        _inflow,
        {
            "variables": {"x": {"rhs": "u - k * x", "initial": 4.0}},
            "parameters": {"k": 0.5, "u": 0.0},
        },
    ),
}
SCENARIO_LOWERING = sorted(
    (VENDOR / "conformance" / "scenario_lowering").glob("*.json")
)


class _Captured:
    """Every `Lowering` made and `call_tree` call while patched in (they still run)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.lowerings: list[nt.Lowering] = []
        self.calls: list[dict[str, Any]] = []
        lowerings, calls = self.lowerings, self.calls
        call_tree = nt.call_tree

        class Recording(nt.Lowering):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                lowerings.append(self)

        def call(backend: str, models: Any, wire: Any, roots: Any, **kw: Any) -> Any:
            calls.append({"wire": wire, "roots": list(roots), **kw})
            return call_tree(backend, models, wire, roots, **kw)

        monkeypatch.setattr(nt, "Lowering", Recording)
        monkeypatch.setattr(nt, "call_tree", call)

    def lowering_of(self, wire: nt.Wire) -> nt.Lowering:
        [low] = [x for x in self.lowerings if x.wire is wire]
        return low


def _sl_scenarios(raw: dict[str, Any]) -> dict[str, analysis.Scenario]:
    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "vector", "scenarios": raw}]}
    )
    return a.scenarios


def _sl_base(vec: dict[str, Any]) -> Model:
    """The base model, with the vector's parameter values (durations read them)."""
    root = vec["definitions"][0]["definition"]
    assert vec["definitions"][0]["edits"] == []
    [make] = [
        f
        for f, d in SCENARIO_MODELS.values()
        if d["variables"] == root["variables"]
        and d["parameters"].keys() == root["parameters"].keys()
    ]
    m = make()
    m.update_parameters(root["parameters"])
    return m


def _sl_rows(a: Any) -> list[list[float]]:
    return np.atleast_2d(np.asarray(a, dtype=float)).tolist()


def _sl_outputs(
    low: nt.Lowering, k: int, offset: float, seen: set[str]
) -> tuple[list[dict[str, Any]], float]:
    """Node k's kept rows per EMIT / EMIT_STATE on the output clock, and its end offset.

    An EMIT keeps its run's grid (at the `Emit`'s `keep`, if given) shifted by
    the node's offset, without its first row when the scenario was already
    output (a later stage); the offset moves on by the EMIT's shift.
    """
    w = low.wire
    [info] = [n for n in low.nodes if n.k == k]
    record = bool(w.flags[k] & nt.OT_NODE_RECORD)
    outputs: list[dict[str, Any]] = []
    pending: list[float] = []
    for o in range(w.op_start[k], w.op_start[k] + w.op_count[k]):
        code = w.op_code[o]
        ia, da = w.iargs[w.op_iarg[o] :], w.dargs[w.op_darg[o] :]
        if code == nt.OT_INTEGRATE:
            # an op recording its start (forward / adjoint grids) repeats the
            # previous op's end: hosts keep that row once
            for t in da[1 : 1 + ia[0]]:
                if not pending or float(t) != pending[-1]:
                    pending.append(float(t))
        elif code in {nt.OT_RESTART, nt.OT_DISCARD}:
            pending = []
        elif code == nt.OT_STEADY:
            # its row: the steady state, at the run's start (local 0)
            pending = [0.0]
        elif code == nt.OT_EMIT_STATE and record:
            name = info.states[o].scenario
            outputs.append({"op": o, "scenario": name, "times": [offset]})
            seen.add(name)
        elif code == nt.OT_EMIT:
            emit = info.emits[o]
            times = [
                float(t) + offset
                for t in (emit.keep if emit.keep is not None else pending)
            ]
            if not emit.first and emit.scenario in seen:
                times = times[1:]
            if record:
                outputs.append({"op": o, "scenario": emit.scenario, "times": times})
                seen.add(emit.scenario)
            offset += float(da[0])
            pending = []
    return outputs, offset


def _sl_close(got: Any, want: Any, *, rtol: float, atol: float = 0.0) -> None:
    if want is None:
        assert got is None
        return
    np.testing.assert_allclose(np.asarray(got, dtype=float), want, rtol=rtol, atol=atol)


def _sl_check_call(
    vec: dict[str, Any],
    want: dict[str, Any],
    low: nt.Lowering,
    *,
    roots: list[Checkpoint],
    n_wrt: int,
    theta: list[str],
    root_p: list[Any] | None,
    root_sens: list[tuple[Any, Any]] | None,
    directions: list[list[str]] | None,
    taped: bool,
    seen: set[str],
) -> None:
    """One C call's wire, roots and kept rows against the vector's `want`."""
    rtol = vec["rtol"]
    defs = vec["definitions"]
    by_edits = {json.dumps(d["edits"], sort_keys=True): i for i, d in enumerate(defs)}
    # models by the edit list that produced them, with the definition's names
    index = [
        by_edits[json.dumps([json.loads(e) for e in mo.structure], sort_keys=True)]
        for mo in low.models
    ]
    assert index == want["models"]
    for mo, i in zip(low.models, index, strict=True):
        d = defs[i]["definition"]
        assert {k: mo.defaults_x[k] for k in mo.var_names} == {
            k: v["initial"] for k, v in d["variables"].items()
        }
        assert list(mo.var_names) == list(d["variables"])
        assert {k: mo.defaults_p[k] for k in mo.low.par_names} == d["parameters"]
        assert list(mo.low.par_names) == list(d["parameters"])
    assert n_wrt == want["n_wrt"]
    assert theta == want["theta"]
    assert directions == want.get("directions")

    w = low.wire
    starts = [k for k, p in enumerate(w.parent) if p < 0]
    assert len(roots) == len(starts) == len(want["roots"])
    for b, (cp, k, r) in enumerate(zip(roots, starts, want["roots"], strict=True)):
        mo = low.models[w.node_model[k]]
        assert index[w.node_model[k]] == r["model"]
        # a later call's roots are an integration's end: solver tolerance
        tol = {"rtol": rtol} if r["from_call"] is None else {"rtol": 1e-7, "atol": 1e-9}
        assert cp.offset == pytest.approx(r["offset"], rel=tol["rtol"])
        _sl_close([cp.variables[n] for n in mo.var_names], r["x"], **tol)
        p = (
            [cp.parameters[n] for n in mo.low.par_names]
            if root_p is None
            else root_p[b]
        )
        _sl_close(p, r["p"], **tol)
        if root_sens is not None:
            s, dp = root_sens[b]
            _sl_close(None if s is None else _sl_rows(s), r["x_sens"], **tol)
            _sl_close(_sl_rows(dp), r["p_sens"], **tol)

    op_model, _ = w.models_of()
    taus = [t for t in w.op_tau if t >= 0]
    offsets: dict[int, float] = {}
    root_at = 0
    assert len(w.parent) == len(want["nodes"])
    for k, node in enumerate(want["nodes"]):
        [info] = [n for n in low.nodes if n.k == k]
        assert info.tree.scenario.name == node["scenario"]
        assert w.parent[k] == node["parent"]
        assert index[w.node_model[k]] == node["model"]
        assert w.flags[k] == node["flags"]
        assert w.op_count[k] == len(node["ops"])
        for j, op in enumerate(node["ops"]):
            o = w.op_start[k] + j
            last = o + 1 == len(w.op_code)
            code = w.op_code[o]
            assert code == OPS[op["kind"]], f"node {k} op {j}"
            assert index[op_model[o]] == op["model"], f"node {k} op {j}"
            flags = int(taped and code in {nt.OT_INTEGRATE, nt.OT_STEADY})
            assert flags == op["flags"]
            ia = w.iargs[w.op_iarg[o] : len(w.iargs) if last else w.op_iarg[o + 1]]
            assert list(ia) == op["iargs"], f"node {k} op {j}"
            end = min([*taus, len(w.dargs)]) if last else w.op_darg[o + 1]
            _sl_close(w.dargs[w.op_darg[o] : end], op["dargs"], rtol=rtol)
            if (t := w.op_tau[o]) >= 0:
                for i, row in enumerate(("start", "end", "offset")):
                    at = t + i * n_wrt
                    _sl_close(w.dargs[at : at + n_wrt], op["tau"][row], rtol=rtol)
            else:
                assert "tau" not in op
        if w.parent[k] < 0:
            offset = float(roots[root_at].offset)
            root_at += 1
        else:
            offset = offsets[w.parent[k]]
        outputs, offsets[k] = _sl_outputs(low, k, offset, seen)
        assert [(x["op"], x["scenario"]) for x in outputs] == [
            (x["op"], x["scenario"]) for x in node["outputs"]
        ]
        for got, x in zip(outputs, node["outputs"], strict=True):
            _sl_close(got["times"], x["times"], rtol=rtol)


def _sl_times(want: dict[str, Any]) -> dict[str, list[float]]:
    """Every scenario's output times: its recorded nodes' kept rows, in order."""
    times: dict[str, list[float]] = {}
    for node in want["nodes"]:
        for x in node["outputs"]:
            times.setdefault(x["scenario"], []).extend(x["times"])
    return times


@pytest.mark.parametrize(
    "path", SCENARIO_LOWERING, ids=[p.stem for p in SCENARIO_LOWERING]
)
def test_scenario_lowering_vectors(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """mxl-schemas scenarios lower to the vector's wires, with its rows kept per stage.

    The scenarios run as the vector's `mode` does in MxlPy (`analysis.execute`'s
    one C call, `_conditions.sensitivities`' call per node of `run`'s chain,
    `scenario_pullback`'s taped call); each C call's models (mapped to
    `definitions` by the edit list that produced them), ops, roots and the rows
    each node keeps per EMIT must equal the vector's, and the concatenated kept
    rows the output times MxlPy returns.
    """
    from types import SimpleNamespace  # noqa: PLC0415

    from mxlpy.adjoint_sensitivities import scenario_pullback  # noqa: PLC0415
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    vec = json.loads(path.read_text())
    m = _sl_base(vec)
    scenarios = _sl_scenarios(vec["scenarios"])
    wrt = list(vec["wrt"])
    calls = vec["expected"]["calls"]
    settings = nt.solver_settings(Native)
    assert vec["solver"] == {
        "solver": settings.solver,
        "rtol": settings.rtol,
        "atol": settings.atol,
    }
    seen: set[str] = set()
    match vec["mode"]:
        case "values":
            cap = _Captured(monkeypatch)
            executor = _ops.Executor(m, lambda _: Native)
            out = executor.execute(
                _ops.lower(bind_durations(scenarios, m)), set(scenarios)
            )
            [c] = cap.calls
            assert len(calls) == 1
            _sl_check_call(
                vec,
                calls[0],
                cap.lowering_of(c["wire"]),
                roots=c["roots"],
                n_wrt=0,
                theta=[],
                root_p=None,
                root_sens=None,
                directions=None,
                taped=False,
                seen=seen,
            )
            frames = {name: df.index for name, df in out.items() if df is not None}
            for name, index in frames.items():
                sim = _conditions.simulate(
                    m, scenarios[name], None, SimpleNamespace(integrator=Native)
                ).unwrap_or_err()
                np.testing.assert_array_equal(
                    sim.get_combined().index, index, err_msg=name
                )
        case "forward":
            cap = _Captured(monkeypatch)
            run = vec["run"]
            res = _conditions.sensitivities(
                m, scenarios[run], None, wrt, SimpleNamespace(integrator=Native)
            ).unwrap_or_err()
            assert len(cap.calls) == len(calls) == len(scenarios[run].chain())
            for c, want in zip(cap.calls, calls, strict=True):
                low = cap.lowering_of(c["wire"])
                sens = c["sens"]
                _sl_check_call(
                    vec,
                    want,
                    low,
                    roots=c["roots"],
                    n_wrt=sens[0].n_wrt,
                    theta=wrt,
                    root_p=c["root_p"],
                    root_sens=c["root_sens"],
                    directions=[
                        [mo.low.par_names[i] for i in s.dir_par]
                        for mo, s in zip(low.models, sens, strict=True)
                    ],
                    taped=False,
                    seen=seen,
                )
            frames = {run: res.simulated.index}
        case "adjoint":
            pb = scenario_pullback(
                m,
                scenarios,
                dict.fromkeys(scenarios),
                wrt,
                integrator=Native,
                method="discrete_adjoint",
            ).unwrap_or_err()
            tree = pb._native
            assert tree is not None
            n_wrt = len(tree.roots) * len(tree.names)
            seeds = np.asarray(tree._root_seeds()).reshape(-1)
            root_sens: list[tuple[Any, Any]] = []
            at = 0
            for r in tree.roots:
                n_p = len(tree.models[r.model].low.par_names)
                root_sens.append(
                    (None, seeds[at : at + n_wrt * n_p].reshape(n_wrt, n_p))
                )
                at += n_wrt * n_p
            assert len(calls) == 1
            _sl_check_call(
                vec,
                calls[0],
                tree.lowering,
                roots=[r.start for r in tree.roots],
                n_wrt=n_wrt,
                theta=[f"{b}:{k}" for b in range(len(tree.roots)) for k in tree.names],
                root_p=tree._root_p(),
                root_sens=root_sens,
                directions=None,
                taped=True,
                seen=seen,
            )
            frames = {name: df.index for name, df in pb.simulated.items()}
        case mode:
            pytest.fail(f"unknown mode {mode!r}")
    # the rows MxlPy returns are the kept rows, all stages concatenated
    for name, times in _sl_times(
        calls[-1] if vec["mode"] == "forward" else calls[0]
    ).items():
        if name in frames:
            np.testing.assert_allclose(
                frames[name].to_numpy(dtype=float), times, rtol=1e-12
            )


def _stage_runner() -> Any:
    from types import SimpleNamespace  # noqa: PLC0415

    return SimpleNamespace(integrator=partial(Native, rtol=1e-10, atol=1e-10))


def _stage_vector() -> dict[str, Any]:
    path = VENDOR / "conformance" / "scenario_lowering" / "scenario_stages_values.json"
    return json.loads(path.read_text())["scenarios"]


def test_condition_of_stages_returns_every_stage() -> None:
    """`_conditions.simulate` / `sensitivities` of a stage chain: all its rows (#303).

    As `analysis.execute`: each stage on its own clock from 0 (the model reads
    time), its rows shifted by the previous stages' ends, the earlier stage's
    end row kept and the later stage's first dropped; a variable the middle
    stage clamps is NaN there.
    """
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    raw = _stage_vector()
    scenarios = _sl_scenarios(raw)
    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": raw}]}
    )
    m = _forced_isomer()
    want = analysis.execute(
        m, a, integrator=partial(Native, rtol=1e-10, atol=1e-10)
    ).scenarios["chain"]
    assert want is not None
    np.testing.assert_array_equal(want.index, [0.0, 0.5, 1.0, 2.0, 2.5, 4.0])
    sim = _conditions.simulate(m, scenarios["chain"], None, _stage_runner())
    got = sim.unwrap_or_err().get_combined()
    assert list(got.columns) == list(want.columns)
    np.testing.assert_array_equal(got.index, want.index)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got.fillna(0), want.fillna(0), rtol=1e-6, atol=1e-9)
    # the boundary row is the first stage's end (y free), the forcing a * t on
    # each stage's own clock: 0.4 * 1 at the end of the second stage (t = 2)
    assert got.loc[1.0, "y"] != 0.5
    assert got.loc[2.0, "u"] == pytest.approx(0.4)
    assert m.get_parameter_values() == {"r": 0.25, "k": 0.5, "a": 0.4}

    sens = _conditions.sensitivities(
        m, scenarios["chain"], None, ["r", "a"], _stage_runner()
    ).unwrap_or_err()
    np.testing.assert_array_equal(sens.simulated.index, want.index)
    np.testing.assert_allclose(sens.simulated["x"], want["x"], rtol=1e-6, atol=1e-9)
    for k, d in sens.derivatives.items():
        assert list(d.index) == list(want.index), k
        # the clamped variable has no derivative in the middle stage
        assert np.isnan(d.loc[2.0, "y"]), k
        assert np.isfinite(d.loc[2.5, "y"]), k
    # fits don't take stage chains (their residuals would need these rows)
    with pytest.raises(ValueError, match="a chain of `stages` can't be"):
        fit.Condition(got.loc[:, ["x"]], scenario=scenarios["chain"])


def _timed_chains() -> dict[str, dict[str, Any]]:
    """Chains of stages of 1, 1 (an unaligned step end) and 2 time units, after a prefix."""
    stages = [
        {"simulate": _tc(0.0, 0.5, 1.0)},
        {
            "simulate": {
                "kind": "protocol",
                "steps": [
                    {"duration": 0.3, "set": {"a": 0.8}},
                    {"duration": 0.7, "set": {"a": 0.1}},
                ],
            }
        },
        {
            "edits": [{"clampVariable": "y", "to": 0.5}],
            "simulate": _tc(0.0, 2.0),
        },
    ]
    return {
        "chain": {"stages": stages},
        "parent": {"simulate": _tc(0.0, 1.5)},
        "child": {"from": "parent", "stages": stages},
    }


@pytest.mark.parametrize(("name", "start"), [("chain", 0.0), ("child", 1.5)])
def test_condition_of_stages_at_times(name: str, start: float) -> None:
    """`times` of a stage chain are output times over all its stages (#306)."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    scenario = _sl_scenarios(_timed_chains())[name]
    m = _forced_isomer()
    # within stages, on the boundaries (1 and 2) and at the ends (0 and 4)
    local = np.array([0.0, 0.25, 1.0, 1.3, 1.9, 2.0, 3.1, 4.0])

    # every stage recording densely, at all of them
    dense = _timed_chains()
    for s, t in zip(
        dense[name]["stages"],
        ([0.0, 0.25, 1.0], [0.3, 0.9, 1.0], [0.0, 1.1, 2.0]),
        strict=True,
    ):
        s["simulate"]["tEval"] = t
    dense[name]["stages"][1]["simulate"]["tEval"] = [0.0, 0.3, 0.9, 1.0]
    full = _conditions.simulate(
        m, _sl_scenarios(dense)[name], None, _stage_runner()
    ).unwrap_or_err()
    want = full.get_combined()
    np.testing.assert_allclose(want.index, local + start, rtol=1e-12)

    got = (
        _conditions.simulate(m, scenario, local + start, _stage_runner())
        .unwrap_or_err()
        .get_combined()
    )
    np.testing.assert_allclose(got.index, local + start, rtol=1e-12)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got.fillna(0), want.fillna(0), rtol=1e-6, atol=1e-9)
    # a boundary is the earlier stage's end: y isn't clamped yet, and the
    # forcing a * t reads that stage's clock
    i = list(local).index(2.0)
    assert np.isfinite(got["y"].iloc[i])
    assert got["u"].iloc[i] == pytest.approx(0.1)

    sens = _conditions.sensitivities(
        m, scenario, local + start, ["r"], _stage_runner()
    ).unwrap_or_err()
    np.testing.assert_allclose(sens.simulated.index, local + start, rtol=1e-12)
    np.testing.assert_allclose(sens.simulated["x"], want["x"], rtol=1e-6, atol=1e-9)
    h = 1e-4
    sides = []
    for sign in (1, -1):
        m.update_parameter("r", 0.25 + sign * h)
        res = _conditions.simulate(m, scenario, local + start, _stage_runner())
        sides.append(res.unwrap_or_err().get_combined()["x"].to_numpy())
    np.testing.assert_allclose(
        sens.derivatives["r"]["x"],
        (sides[0] - sides[1]) / (2 * h),
        rtol=1e-5,
        atol=1e-7,
    )


def test_condition_of_stages_at_few_times() -> None:
    """A stage without requested times still runs, and the order doesn't matter."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    scenario = _sl_scenarios(_timed_chains())["chain"]
    runner = _stage_runner()
    m = _forced_isomer()
    every = _conditions.simulate(m, scenario, None, runner).unwrap_or_err()
    for times in ([4.0], [4.0, 1.0]):
        at = np.array(times)
        got = _conditions.simulate(m, scenario, at, runner).unwrap_or_err()
        x = got.get_combined()["x"]
        np.testing.assert_array_equal(x.index, sorted(times))
        np.testing.assert_allclose(
            x, every.get_combined()["x"].loc[sorted(times)], rtol=1e-6
        )
        sens = _conditions.sensitivities(m, scenario, at, ["r"], runner)
        np.testing.assert_array_equal(
            sens.unwrap_or_err().derivatives["r"].index, sorted(times)
        )


@pytest.mark.parametrize("bad", [-0.1, 4.1, float("nan")])
def test_condition_of_stages_rejects_times_outside(bad: float) -> None:
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    scenario = _sl_scenarios(_timed_chains())["chain"]
    m = _forced_isomer()
    times = np.array([0.5, bad])
    with pytest.raises(ValueError, match="outside its stages"):
        _conditions.simulate(m, scenario, times, _stage_runner())
    with pytest.raises(ValueError, match="outside its stages"):
        _conditions.sensitivities(m, scenario, times, ["r"], _stage_runner())
    assert m.get_parameter_values() == {"r": 0.25, "k": 0.5, "a": 0.4}


def test_condition_of_stages_at_times_with_a_moving_boundary() -> None:
    """A stage end that moves with a parameter, at fixed output times after it."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    two_k = {
        "type": "Mul",
        "children": [
            {"type": "Num", "value": 2},
            {"type": "Name", "value": "param.k"},
        ],
    }
    raw = {
        "chain": {
            "stages": [
                {
                    "simulate": {
                        "kind": "protocol",
                        "steps": [{"duration": two_k, "set": {"r": 0.3}}],
                    }
                },
                {"simulate": _tc(0.0, 2.0)},
            ]
        }
    }
    scenario = _sl_scenarios(raw)["chain"]
    m = _forced_isomer()
    # its forcing a * time reads each stage's own clock
    times = np.array([0.6, 1.7, 2.4])
    sens = _conditions.sensitivities(
        m, scenario, times, ["k"], _stage_runner()
    ).unwrap_or_err()
    h = 1e-4
    sides = []
    for sign in (1, -1):
        m.update_parameter("k", 0.5 + sign * h)
        res = _conditions.simulate(m, scenario, times, _stage_runner())
        sides.append(res.unwrap_or_err().get_combined()["x"].to_numpy())
    np.testing.assert_allclose(
        sens.derivatives["k"]["x"],
        (sides[0] - sides[1]) / (2 * h),
        rtol=1e-5,
        atol=1e-7,
    )


def test_condition_from_child_reads_its_own_clock() -> None:
    """A `from` child's derived values read time on its own clock (ADR 0016), shifted."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    raw = {
        "parent": {"simulate": _tc(0.0, 1.5)},
        "child": {"from": "parent", "simulate": _tc(0.0, 1.0)},
    }
    sim = _conditions.simulate(
        _forced_isomer(), _sl_scenarios(raw)["child"], None, _stage_runner()
    )
    got = sim.unwrap_or_err().get_combined()
    np.testing.assert_array_equal(got.index, [1.5, 2.5])
    np.testing.assert_allclose(got["u"], [0.0, 0.4])


def _tc(*t: float) -> dict[str, Any]:
    return {"kind": "timeCourse", "tEval": list(t)}


def _execute_and_simulate(
    raw: dict[str, Any], name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`analysis.execute`'s frame of scenario `name` and `_conditions.simulate`'s."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": raw}]}
    )
    want = analysis.execute(
        _forced_isomer(), a, integrator=partial(Native, rtol=1e-10, atol=1e-10)
    ).scenarios[name]
    assert want is not None
    sim = _conditions.simulate(
        _forced_isomer(), a.scenarios[name], None, _stage_runner()
    )
    return want, sim.unwrap_or_err().get_combined()


def test_condition_of_stages_has_a_later_stage_s_columns() -> None:
    """A column only a later stage computes is in `simulate`'s frame, as in `analysis.execute`."""
    raw = {
        "chain": {
            "stages": [
                {
                    "edits": [{"clampVariable": "y", "to": 0.5}],
                    "simulate": _tc(0.0, 1.0),
                },
                {"simulate": _tc(0.0, 0.5, 1.0)},
            ]
        }
    }
    want, got = _execute_and_simulate(raw, "chain")
    assert "y" in want.columns
    assert list(got.columns) == list(want.columns)
    np.testing.assert_array_equal(got.index, [0.0, 1.0, 1.5, 2.0])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got.fillna(0), want.fillna(0), rtol=1e-6, atol=1e-9)
    assert np.isnan(got.loc[1.0, "y"])
    assert np.isfinite(got.loc[2.0, "y"])


def test_condition_of_a_protocol_keeps_only_its_output_times() -> None:
    """A protocol with `tEval` returns its rows only, not its steps' ends (`Emit.keep`)."""
    protocol = {
        "kind": "protocol",
        "tEval": [0.0, 0.3, 1.0],
        "steps": [
            {"duration": 0.5, "set": {"a": 0.4}},
            {"duration": 0.5, "set": {"a": 0.8}},
        ],
    }
    for raw in (
        {"run": {"simulate": protocol}},
        {"run": {"stages": [{"simulate": _tc(0.0, 1.0)}, {"simulate": protocol}]}},
    ):
        want, got = _execute_and_simulate(raw, "run")
        assert 0.5 not in got.index
        assert list(got.columns) == list(want.columns)
        np.testing.assert_array_equal(got.index, want.index)
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)
