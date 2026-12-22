# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Generate the op-tree conformance vectors (MxlPy #296).

Writes JSON files into mxl-solvers `tests/conformance/` (default: the sibling checkout in
the 0-admin meta-repo). Each vector names a C-defined test model
(`tests/conformance/models.c`), carries its `definition` so every host can build the same
model, an op tree in readable ops, the root states and the expected rows / checkpoints /
node statuses with its own tolerance `|a - b| <= rtol * |b| + atol`.

Expected values are closed forms here. The C executor (mxl-solvers, mxlpy-native), the
Python executor (MxlPy) and mxlweb-core (wasm and per-op) all run them.

`scenario_lowering/` is the exception: its expected values are the wires MxlPy's `Lowering`
makes of mxl-schemas scenarios (MxlPy #303), which mxlweb-core's lowering must equal.

    uv run python scripts/op_tree_vectors.py [OUT_DIR]
"""

from __future__ import annotations

import cmath
import json
import math
import sys
from pathlib import Path
from typing import Any, Self

from op_tree_event_vectors import event_vectors

ALL_SOLVERS = [
    0,
    1,
    2,
    3,
    4,
    5,
]  # RADAU5, DOP853, DOPRI5, LSODA, CVODE BDF, CVODE Adams

DEFINITIONS: dict[str, dict[str, Any]] = {
    "decay": {
        "variables": {"x": {"rhs": "-k * x", "initial": 4.0}},
        "parameters": {"k": 0.5, "x0": 2.0, "a": 0.0},
        "fns": {
            "init": {"x": "x0"},
            "double_k": {"k": "2 * k"},
            "double_x": {"x": "2 * x"},
            "a_from_k": {"a": "3 * k"},
            "k_from_x": {"k": "x / 4"},
        },
    },
    "conserved": {
        "variables": {
            "A": {"rhs": "-(kf * A - kr * B)", "initial": 1.0},
            "B": {"rhs": "kf * A - kr * B", "initial": 0.0},
        },
        "parameters": {"kf": 1.0, "kr": 0.5, "A0": 1.0, "B0": 0.5},
        "fns": {"init": {"A": "A0", "B": "B0"}},
        "link": [[1.0, 1.0]],
    },
    # decay's x with a second pool (an `Edit` adds y and r, drops a); variables in
    # another order than decay's, so a switch's gather moves indices
    "isomer": {
        "variables": {
            "y": {"rhs": "k * x - r * y", "initial": 0.0},
            "x": {"rhs": "-(k * x - r * y)", "initial": 4.0},
        },
        "parameters": {"r": 0.25, "k": 0.5, "x0": 2.0},
        "fns": {"r_from_k": {"r": "k / 2"}},
        "link": [[1.0, 1.0]],
    },
    "growth": {
        "variables": {"x": {"rhs": "r", "initial": 0.0}},
        "parameters": {"r": 1.0},
        "fns": {},
    },
    # non-autonomous: an op's fresh IVP starts at its clock (t0 != 0)
    "forced": {
        "variables": {"x": {"rhs": "a * time - k * x", "initial": 1.0}},
        "parameters": {"k": 0.5, "a": 2.0},
        "fns": {},
    },
    # a drive in the run's time: the output offset's row needs f at the row's time
    "driven": {
        "variables": {"x": {"rhs": "b * cos(w * time) - k * x", "initial": 1.0}},
        "parameters": {"k": 0.5, "b": 2.0, "w": 3.0},
        "fns": {},
    },
    # the same with f nonlinear in x: f's x has to be the row's
    "separable": {
        "variables": {
            "x": {"rhs": "-k * x**2 * (1 + b * sin(w * time))", "initial": 1.0}
        },
        "parameters": {"k": 0.5, "b": 0.5, "w": 3.0},
        "fns": {},
    },
}


def _set(
    *,
    pre: str | None = None,
    pre_params: list[str] | None = None,
    pre_variables: list[str] | None = None,
    params: dict[str, float] | None = None,
    variables: dict[str, float] | None = None,
    post: str | None = None,
    post_params: list[str] | None = None,
    post_variables: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "op": "set",
        "pre": pre,
        "pre_params": pre_params or [],
        "pre_variables": pre_variables or [],
        "params": params or {},
        "variables": variables or {},
        "post": post,
        "post_params": post_params or [],
        "post_variables": post_variables or [],
    }


def _integrate(t_end: float, grid: list[float]) -> dict[str, Any]:
    return {"op": "integrate", "t_end": t_end, "grid": grid}


def _tau(
    op: dict[str, Any],
    start: dict[str, float],
    end: dict[str, float],
    offset: dict[str, float] | None = None,
) -> dict[str, Any]:
    return op | {"tau": {"start": start, "end": end, "offset": offset or {}}}


def _steady(
    *, criterion: str = "windows", sens: str = "ift", tol: float = 1e-10, rows: int = 1
) -> dict[str, Any]:
    return {
        "op": "steady",
        "criterion": criterion,
        "rel_norm": False,
        "sens": sens,
        "rows": rows,
        "tol": tol,
        "t_max": 100.0,
    }


RESTART = {"op": "restart"}
PUSH = {"op": "push"}
POP = {"op": "pop"}
DISCARD = {"op": "discard"}
EMIT_STATE = {"op": "emit_state"}


def _switch(
    source: str, target: str, wrt: list[str], rows: dict[str, list[float]] | None = None
) -> dict[str, Any]:
    """SWITCH from `source` to `target`: the gather by name (MxlPy `Executor._edit`).

    src_x / src_p: per target variable / parameter its index in the source's x / p, -1
    for a name the target adds. Those take the target's defaults (`defaults`, x slots
    then p slots) and, with sensitivities, the defaults' own rows d default / dθ
    (`default_rows`, one n_wrt row per -1 slot in the same order; `rows` by name, else 0).
    """
    src, dst = DEFINITIONS[source], DEFINITIONS[target]
    sx, sp = list(src["variables"]), list(src["parameters"])
    src_x = [sx.index(k) if k in sx else -1 for k in dst["variables"]]
    src_p = [sp.index(k) if k in sp else -1 for k in dst["parameters"]]
    added = [k for k, i in zip(dst["variables"], src_x, strict=True) if i < 0]
    added_p = [k for k, i in zip(dst["parameters"], src_p, strict=True) if i < 0]
    rows = rows or {}
    return {
        "op": "switch",
        "model": target,
        "src_x": src_x,
        "src_p": src_p,
        "defaults": [dst["variables"][k]["initial"] for k in added]
        + [dst["parameters"][k] for k in added_p],
        "default_rows": [rows.get(k, [0.0] * len(wrt)) for k in added + added_p]
        if wrt
        else [],
    }


def _emit(shift: float | None = None) -> dict[str, Any]:
    return {"op": "emit", "shift": shift}


INIT_DECAY = _set(post="init", post_variables=["x"])


def _row(
    node: int,
    t: float,
    x: dict[str, float],
    s: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    return {"node": node, "t": t, "x": x, **({"S": s} if s is not None else {})}


def _vector(
    name: str,
    description: str,
    model: str,
    nodes: list[dict[str, Any]],
    expected: dict[str, Any],
    *,
    wrt: list[str] | None = None,
    directions: list[str] | None = None,
    roots: list[dict[str, Any]] | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    solvers: list[int] | None = None,
    models: dict[str, list[str]] | None = None,
    rc: str | None = None,
) -> dict[str, Any]:
    d = DEFINITIONS[model]
    default_root = {
        "x": {k: v["initial"] for k, v in d["variables"].items()},
        "p": dict(d["parameters"]),
        "offset": 0.0,
        "clock": 0.0,
    }
    n_roots = sum(n["parent"] < 0 for n in nodes)
    return {
        "name": name,
        "description": description,
        "model": model,
        "definition": d,
        "wrt": wrt or [],
        "directions": directions if directions is not None else (wrt or []),
        "solvers": solvers or ALL_SOLVERS,
        "solver_rtol": 1e-10,
        "solver_atol": 1e-12,
        "rtol": rtol,
        "atol": atol,
        "roots": roots or [default_root] * n_roots,
        "nodes": nodes,
        # every model the tree uses (`model` too) with its directions; a node's `model`
        # is the one it starts in, a SWITCH op moves it to another
        **(
            {
                "models": {
                    k: {"definition": DEFINITIONS[k], "directions": v}
                    for k, v in models.items()
                }
            }
            if models is not None
            else {}
        ),
        # `rc`: the run is rejected as a whole (`bad_tree`: ot_check's OT_BAD_TREE)
        "expected": expected | ({"rc": rc} if rc is not None else {}),
    }


def _node(
    parent: int,
    ops: list[dict[str, Any]],
    *,
    record: bool = True,
    checkpoint: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    return {
        "parent": parent,
        "record": record,
        "checkpoint": checkpoint,
        **({"model": model} if model is not None else {}),
        "ops": ops,
    }


def _decay_values() -> dict[str, Any]:
    k, x0 = 0.5, 2.0
    grid = [0.0, 0.5, 1.0, 2.0]
    rows = [_row(0, t, {"x": x0 * math.exp(-k * t)}) for t in grid]
    return _vector(
        "decay_values",
        "Values only: `initialise` from x0, one time course, every solver.",
        "decay",
        [_node(-1, [INIT_DECAY, RESTART, _integrate(2.0, grid), _emit()])],
        {"status": ["ok"], "rows": rows, "checkpoints": []},
    )


def _decay_sensitivities() -> dict[str, Any]:
    k, x0 = 0.5, 2.0
    grid = [0.0, 0.5, 1.0, 2.0]
    rows = []
    for t in grid:
        x = x0 * math.exp(-k * t)
        rows.append(
            _row(0, t, {"x": x}, {"k": {"x": -t * x}, "x0": {"x": math.exp(-k * t)}})
        )
    return _vector(
        "decay_sensitivities",
        "Forward sensitivities in the direct layout (dp/dθ = I): S0 of `initialise` from"
        " x0's value function, then the augmented system.",
        "decay",
        [_node(-1, [INIT_DECAY, RESTART, _integrate(2.0, grid), _emit()])],
        {"status": ["ok"], "rows": rows, "checkpoints": []},
        wrt=["k", "x0"],
    )


def _protocol_left_limit() -> dict[str, Any]:
    k, x0, k2 = 0.5, 2.0, 2.0
    x1 = x0 * math.exp(-k)
    s1 = -1.0 * x1
    rows = []
    for t in [0.0, 0.5, 1.0]:
        x = x0 * math.exp(-k * t)
        rows.append(_row(0, t, {"x": x}, {"k": {"x": -t * x}}))
    # the zero-length step records the state it is handed
    rows.append(_row(0, 1.0, {"x": x1}, {"k": {"x": s1}}))
    for t in [1.5, 2.0]:
        e = math.exp(-k2 * (t - 1.0))
        rows.append(_row(0, t, {"x": x1 * e}, {"k": {"x": s1 * e}}))
    ops = [
        INIT_DECAY,
        RESTART,
        _integrate(1.0, [0.0, 0.5, 1.0]),
        _integrate(1.0, [1.0]),
        _set(params={"k": k2}),
        _integrate(2.0, [1.5, 2.0]),
        _emit(),
    ]
    return _vector(
        "protocol_left_limit",
        "A protocol step: the row on the step's end belongs to the first step (left limit),"
        " a zero-length step records the carried state, and a constant parameter level cuts"
        " dk/dθ (the general layout: S = D_p dp/dθ + D_s).",
        "decay",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": rows, "checkpoints": []},
        wrt=["k"],
    )


def _from_branch() -> dict[str, Any]:
    k, x0 = 0.5, 2.0
    x1 = x0 * math.exp(-k)
    s1 = -x1
    rows = [_row(0, 1.0, {"x": x1}, {"k": {"x": s1}})]
    # child A: k = 2 (constant), continuing at offset 1
    for tau in [0.0, 1.0]:
        e = math.exp(-2.0 * tau)
        rows.append(_row(1, 1.0 + tau, {"x": x1 * e}, {"k": {"x": s1 * e}}))
    # child B: x = 2 x (reads the incoming state), then the same k
    for tau in [0.5, 1.0]:
        e = math.exp(-k * tau)
        x = 2 * x1 * e
        rows.append(_row(2, 1.0 + tau, {"x": x}, {"k": {"x": e * 2 * s1 - tau * x}}))
    nodes = [
        _node(
            -1, [INIT_DECAY, RESTART, _integrate(1.0, [1.0]), _emit()], checkpoint=True
        ),
        _node(
            0, [_set(params={"k": 2.0}), RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]
        ),
        _node(
            0,
            [
                _set(pre="double_x", pre_variables=["x"]),
                RESTART,
                _integrate(1.0, [0.5, 1.0]),
                _emit(),
            ],
        ),
    ]
    cp = {
        "node": 0,
        "x": {"x": x1},
        "S": {"k": {"x": s1}},
        "p": {"k": k, "x0": x0, "a": 0.0},
        "offset": 1.0,
    }
    return _vector(
        "from_branch",
        "Two `from` continuations of one prefix: the output offset moves by the prefix's"
        " end, a constant level and an expression over the incoming state (`x = 2 * x`).",
        "decay",
        nodes,
        {"status": ["ok", "ok", "ok"], "rows": rows, "checkpoints": [cp]},
        wrt=["k"],
    )


def _push_pop_pre() -> dict[str, Any]:
    k, x0 = 0.5, 2.0
    x_pre = x0 * math.exp(-3.0)
    rows = []
    for tau in [0.0, 1.0]:
        e = math.exp(-k * tau)
        x = x_pre * e
        rows.append(
            _row(
                0,
                tau,
                {"x": x},
                {"k": {"x": -tau * x}, "x0": {"x": math.exp(-3.0) * e}},
            )
        )
    ops = [
        INIT_DECAY,
        PUSH,
        _set(params={"k": 3.0}),
        RESTART,
        _integrate(1.0, []),
        DISCARD,
        POP,
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
    ]
    return _vector(
        "push_pop_pre",
        "A `pre` run: PUSH, a constant level, an unrecorded run, DISCARD, POP restores the"
        " parameters and their dp/dθ.",
        "decay",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": rows, "checkpoints": []},
        wrt=["k", "x0"],
    )


def _set_reads_state() -> dict[str, Any]:
    x0 = 2.0
    # root: k = x_in / 4 with the default x = 4 (S = 0), then x = x0
    k1 = 4.0 / 4.0
    rows = [
        _row(0, t, {"x": x0 * math.exp(-k1 * t)}, {"x0": {"x": math.exp(-k1 * t)}})
        for t in [0.0, 1.0]
    ]
    x1, s1 = x0 * math.exp(-k1), math.exp(-k1)
    k2, dk2 = x1 / 4.0, s1 / 4.0
    x2 = x1 * math.exp(-k2)
    s2 = math.exp(-k2) * s1 - 1.0 * x2 * dk2
    rows.append(_row(0, 2.0, {"x": x2}, {"x0": {"x": s2}}))
    ops = [
        _set(pre="k_from_x", pre_params=["k"], post="init", post_variables=["x"]),
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _set(pre="k_from_x", pre_params=["k"]),
        _integrate(2.0, [2.0]),
        _emit(),
    ]
    cp = {
        "node": 0,
        "x": {"x": x2},
        "S": {"x0": {"x": s2}},
        "p": {"k": k2, "x0": x0, "a": 0.0},
        "P": {"x0": {"k": dk2, "x0": 1.0, "a": 0.0}},
        "offset": 2.0,
    }
    nodes = [dict(_node(-1, ops), checkpoint=True)]
    return _vector(
        "set_reads_state",
        "`initialise` whose parameter expression reads the incoming state"
        " (`param.k = init.x / 4`, read before the reset), then mid-run `k = x / 4` with"
        " dk/dθ from the state's sensitivities.",
        "decay",
        nodes,
        {"status": ["ok"], "rows": rows, "checkpoints": [cp]},
        wrt=["x0"],
        directions=["x0", "k"],
    )


def _assigned_parameter() -> dict[str, Any]:
    k0 = 0.5
    k, a = 2 * k0, 6 * k0
    x0 = 2.0
    rows = []
    for t in [0.0, 1.0]:
        x = x0 * math.exp(-k * t)
        # dk/dk0 = 2: S = -2 t x
        rows.append(_row(0, t, {"x": x}, {"k": {"x": -2.0 * t * x}}))
    ops = [
        _set(pre="double_k", pre_params=["k"], post="a_from_k", post_params=["a"]),
        INIT_DECAY,
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
    ]
    cp = {
        "node": 0,
        "x": {"x": x0 * math.exp(-k)},
        "p": {"k": k, "x0": x0, "a": a},
        "P": {"k": {"k": 2.0, "x0": 0.0, "a": 6.0}},
        "offset": 1.0,
    }
    return _vector(
        "assigned_parameter",
        "An expression level `k = 2 k` and an initial assignment of a parameter `a = 3 k`"
        " recomputed after it (post_fn), with their dp/dθ.",
        "decay",
        [dict(_node(-1, ops), checkpoint=True)],
        {"status": ["ok"], "rows": rows, "checkpoints": [cp]},
        wrt=["k"],
        directions=["k", "a"],
    )


def _conserved_steady_state(sens: str) -> dict[str, Any]:
    kf, kr, a0, b0 = 1.0, 0.5, 1.0, 0.5
    tot = a0 + b0
    a = tot * kr / (kf + kr)
    b = tot - a
    da_dkf = -tot * kr / (kf + kr) ** 2
    da_dkr = tot * kf / (kf + kr) ** 2
    da_da0 = kr / (kf + kr)
    s = {
        "kf": {"A": da_dkf, "B": -da_dkf},
        "kr": {"A": da_dkr, "B": -da_dkr},
        "A0": {"A": da_da0, "B": 1.0 - da_da0},
    }
    ops = [
        _set(post="init", post_variables=["A", "B"]),
        RESTART,
        _steady(sens=sens, criterion="windows" if sens == "ift" else "rhs", tol=1e-10),
        _emit(),
    ]
    return _vector(
        f"conserved_steady_state_{sens}",
        "A steady state with a conserved moiety (A + B): the implicit function theorem with"
        " the link matrix and the incoming totals"
        if sens == "ift"
        else "The same steady state, its sensitivities integrated to convergence (the"
        " fit_experiments.h lowering's criterion)",
        "conserved",
        [_node(-1, ops)],
        {
            "status": ["ok"],
            "rows": [_row(0, 0.0, {"A": a, "B": b}, s)],
            "checkpoints": [],
        },
        wrt=["kf", "kr", "A0"],
        rtol=1e-5,
        atol=1e-7,
    )


def _failure_skips_descendants() -> dict[str, Any]:
    nodes = [
        _node(-1, [RESTART, _steady(tol=1e-6), _emit()]),
        _node(0, [RESTART, _integrate(1.0, [1.0]), _emit()]),
        _node(1, [RESTART, _integrate(1.0, [1.0]), _emit()]),
        _node(-1, [RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]),
    ]
    rows = [_row(3, 0.0, {"x": 0.0}), _row(3, 1.0, {"x": 1.0})]
    return _vector(
        "failure_skips_descendants",
        "A steady state that never comes: its node fails, every descendant is skipped, the"
        " next root still runs.",
        "growth",
        nodes,
        {
            "status": ["failed", "skipped", "skipped", "ok"],
            "rows": rows,
            "checkpoints": [],
        },
    )


def _emit_state_and_shift() -> dict[str, Any]:
    k, x0 = 0.5, 2.0
    x2 = x0 * math.exp(-2 * k)
    rows = [_row(0, 0.0, {"x": x0})]
    rows += [_row(0, t, {"x": x0 * math.exp(-k * t)}) for t in [0.0, 1.0, 2.0]]
    rows += [_row(1, 1.0 + tau, {"x": x2 * math.exp(-k * tau)}) for tau in [0.0, 1.0]]
    nodes = [
        _node(
            -1,
            [
                INIT_DECAY,
                EMIT_STATE,
                RESTART,
                _integrate(2.0, [0.0, 1.0, 2.0]),
                _emit(1.0),
            ],
        ),
        _node(0, [RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]),
    ]
    return _vector(
        "emit_state_and_shift",
        "EMIT_STATE records the state at the offset; EMIT with a shift (a kept run's last"
        " output time) moves the offset by it rather than by the clock.",
        "decay",
        nodes,
        {"status": ["ok", "ok"], "rows": rows, "checkpoints": []},
    )


# Structure switches (MxlPy #299) ##############################################
#
# Closed forms as functions of the parameters θ (complex-safe), S = dx/dθ by the complex
# step: exact to rounding, so the expected rows don't depend on a derivative formula.

THETA = {"k": 0.5, "x0": 2.0, "r": 0.25}
H = 1e-30

Rows = list[tuple[int, float, dict[str, Any]]]


def _iso(x1: Any, y1: Any, k: Any, r: Any, tau: float) -> tuple[Any, Any]:
    """Isomer from (x1, y1) after tau: the total is conserved."""
    total = x1 + y1
    xi = total * r / (k + r)
    x = xi + (x1 - xi) * cmath.exp(-(k + r) * tau)
    return x, total - x


def _with_s(
    fn: Any, wrt: list[str], at: dict[str, float] | None = None
) -> list[dict[str, Any]]:
    """`_row`s of `fn(θ)` (node, t, values) with S by the complex step (at `at`, else THETA)."""
    at = at if at is not None else THETA
    base = fn(dict(at))
    steps = []
    for w in wrt:
        theta: dict[str, Any] = dict(at)
        theta[w] = theta[w] + 1j * H
        steps.append(fn(theta))
    out = []
    for i, (node, t, x) in enumerate(base):
        s = {
            w: {k: step[i][2][k].imag / H for k in x}
            for w, step in zip(wrt, steps, strict=True)
        }
        out.append(_row(node, t, {k: v.real for k, v in x.items()}, s if wrt else None))
    return out


def _stages(theta: dict[str, Any], *, readd: bool = True) -> Rows:
    """Decay from x0 on [0, 1], isomer (y added at 0) on [1, 2], decay again on [2, 3]."""
    k, x0, r = theta["k"], theta["x0"], THETA["r"]
    rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.0, 0.5, 1.0)]
    x1 = x0 * cmath.exp(-k)
    for tau in (0.0, 0.5, 1.0):
        x, y = _iso(x1, 0.0, k, r, tau)
        rows.append((0, 1.0 + tau, {"y": y, "x": x}))
    if readd:
        x2, _ = _iso(x1, 0.0, k, r, 1.0)
        rows += [(0, 2.0 + t, {"x": x2 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
    return rows


STAGE = [RESTART, _integrate(1.0, [0.0, 0.5, 1.0]), _emit()]


def _switch_add_drop(layout: str) -> dict[str, Any]:
    wrt = ["k", "x0"]
    # general: isomer's directions include r, so n_dir_p != n_wrt
    iso_dirs = wrt if layout == "direct" else ["r", "k", "x0"]
    ops = [
        INIT_DECAY,
        *STAGE,
        _switch("decay", "isomer", wrt),
        *STAGE,
        _switch("isomer", "decay", wrt),
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
    ]
    return _vector(
        f"switch_add_drop_{layout}",
        "A stage chain `Emit, Switch, Restart, run, Emit` across structures: decay, isomer"
        " (adds y and r at their defaults, drops a; variables reordered), decay again (drops"
        f" y and r, a back at its default). Values and S; the {layout} augmented layout.",
        "decay",
        [_node(-1, ops, model="decay")],
        {
            "status": ["ok"],
            "rows": _with_s(_stages, wrt),
            "checkpoints": [],
        },
        wrt=wrt,
        models={"decay": wrt, "isomer": iso_dirs},
    )


def _switch_default_rows() -> dict[str, Any]:
    wrt = ["k", "r"]

    def fn(theta: dict[str, Any]) -> Rows:
        k, r = theta["k"], theta["r"]
        rows: Rows = []
        x, y = 4.0, 0.0
        for tau in (0.0, 1.0):
            rows.append((0, tau, dict(zip("xy", _iso(x, y, k, r, tau), strict=True))))
        x1, _ = _iso(x, y, k, r, 1.0)
        rows += [(0, 1.0 + t, {"x": x1 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
        x2 = x1 * cmath.exp(-k)
        # r is back at its default, the fitted value: its row is a unit row
        for tau in (0.0, 1.0):
            xx, yy = _iso(x2, 0.0, k, r, tau)
            rows.append((0, 2.0 + tau, {"x": xx, "y": yy}))
        return rows

    run = [RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]
    ops = [
        *run,
        _switch("isomer", "decay", wrt),
        *run,
        _switch("decay", "isomer", wrt, {"r": [0.0, 1.0]}),
        *run,
    ]
    return _vector(
        "switch_default_rows",
        "A fitted parameter (r) dropped by a switch and added back: it takes its default,"
        " the fitted value, so its dp/dθ row is the default's (`default_rows`: a unit"
        " row), not 0. decay has fewer directions than wrt (general layout).",
        "isomer",
        [_node(-1, ops, model="isomer")],
        {"status": ["ok"], "rows": _with_s(fn, wrt), "checkpoints": []},
        wrt=wrt,
        models={"isomer": ["r", "k"], "decay": ["k"]},
    )


def _switch_in_branches() -> dict[str, Any]:
    wrt = ["k", "x0"]

    def fn(theta: dict[str, Any]) -> Rows:
        k, x0, r = theta["k"], theta["x0"], THETA["r"]
        x1 = x0 * cmath.exp(-k)
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
        for tau in (0.0, 1.0):
            x, y = _iso(x1, 0.0, k, r, tau)
            rows.append((1, 1.0 + tau, {"y": y, "x": x}))
        x2, y2 = _iso(x1, 0.0, k, r, 1.0)
        for tau in (0.0, 1.0):
            x, y = _iso(x2, y2, k, r, tau)
            rows.append((2, 2.0 + tau, {"y": y, "x": x}))
        rows += [(3, 1.0 + t, {"x": x1 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
        return rows

    run = [RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]
    nodes = [
        _node(-1, [INIT_DECAY, *run], model="decay"),
        _node(0, [_switch("decay", "isomer", wrt), *run], model="decay"),
        # starts in its parent's end model
        _node(1, run, model="isomer"),
        # a sibling stays on the parent's model
        _node(0, run, model="decay"),
    ]
    return _vector(
        "switch_in_branches",
        "A switch inside a `from` branch: its child starts in the branch's end model"
        " (isomer), its sibling in the parent's (decay).",
        "decay",
        nodes,
        {"status": ["ok"] * 4, "rows": _with_s(fn, wrt), "checkpoints": []},
        wrt=wrt,
        models={"decay": wrt, "isomer": wrt},
    )


def _switch_then_assigned() -> dict[str, Any]:
    wrt = ["k", "x0"]

    def fn(theta: dict[str, Any]) -> Rows:
        k, x0 = theta["k"], theta["x0"]
        x1 = x0 * cmath.exp(-k)
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
        for tau in (0.0, 0.5, 1.0):
            x, y = _iso(x1, 0.0, k, k / 2, tau)
            rows.append((0, 1.0 + tau, {"y": y, "x": x}))
        return rows

    ops = [
        INIT_DECAY,
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
        _switch("decay", "isomer", wrt),
        _set(post="r_from_k", post_params=["r"]),
        *STAGE,
    ]
    return _vector(
        "switch_then_assigned",
        "A SET after a switch, in the new model's value functions: r = k / 2 makes dp/dθ"
        " of r 1/2 on k (general layout).",
        "decay",
        [_node(-1, ops, model="decay")],
        {"status": ["ok"], "rows": _with_s(fn, wrt), "checkpoints": []},
        wrt=wrt,
        models={"decay": wrt, "isomer": ["r", "k", "x0"]},
    )


def _switch_then_steady() -> dict[str, Any]:
    wrt = ["k", "x0"]

    def fn(theta: dict[str, Any]) -> Rows:
        k, x0, r = theta["k"], theta["x0"], THETA["r"]
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
        total = x0 * cmath.exp(-k)
        x = total * r / (k + r)
        rows.append((0, 1.0, {"y": total - x, "x": x}))
        return rows

    ops = [
        INIT_DECAY,
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
        _switch("decay", "isomer", wrt),
        RESTART,
        _steady(),
        _emit(),
    ]
    return _vector(
        "switch_then_steady",
        "A steady state after a switch: the new model's conserved totals (its link"
        " matrix) and the implicit function theorem.",
        "decay",
        [_node(-1, ops, model="decay")],
        {"status": ["ok"], "rows": _with_s(fn, wrt), "checkpoints": []},
        wrt=wrt,
        models={"decay": wrt, "isomer": wrt},
        rtol=1e-6,
        atol=1e-8,
    )


def _switch_failures() -> dict[str, Any]:
    wrt = ["k", "x0"]

    def fn(theta: dict[str, Any]) -> Rows:
        k, x0 = theta["k"], theta["x0"]
        x1 = x0 * cmath.exp(-k)
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
        rows += [(3, 1.0 + t, {"x": x1 * cmath.exp(-k * t)}) for t in (0.0, 1.0)]
        return rows

    run = [RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]
    nodes = [
        _node(-1, [INIT_DECAY, *run], model="decay"),
        # x0 keeps its dp/dθ row, but isomer has no direction for it: OT_CHAIN
        _node(0, [_switch("decay", "isomer", wrt), *run], model="decay"),
        _node(1, run, model="isomer"),
        _node(0, run, model="decay"),
    ]
    return _vector(
        "switch_failures",
        "A switch to a model without a direction for a carried parameter that still"
        " depends on θ (x0): the run fails (OT_CHAIN), its child is skipped, the sibling"
        " runs.",
        "decay",
        nodes,
        {
            "status": ["ok", "failed", "skipped", "ok"],
            "rows": _with_s(fn, wrt),
            "checkpoints": [],
        },
        wrt=wrt,
        models={"decay": wrt, "isomer": ["k"]},
    )


def _switch_bad_tree(case: str) -> dict[str, Any]:
    sw = _switch("decay", "isomer", [])
    ops = {
        "rows_pending": [INIT_DECAY, RESTART, _integrate(1.0, [1.0]), sw, *STAGE],
        "push_open": [INIT_DECAY, PUSH, sw, POP, *STAGE],
    }[case]
    return _vector(
        f"switch_bad_tree_{case}",
        "A switch needs no rows pending (no INTEGRATE / STEADY since the last RESTART,"
        " EMIT or DISCARD; EMIT_STATE doesn't block it) and push depth 0: else the tree"
        " is rejected (OT_BAD_TREE) and the host runs it in Python.",
        "decay",
        [_node(-1, ops, model="decay")],
        {"status": ["failed"], "rows": [], "checkpoints": []},
        models={"decay": [], "isomer": []},
        rc="bad_tree",
    )


# Moving step boundaries (MxlPy #302) ##########################################
#
# An expression duration τ(θ) moves a step's end and every later boundary of the run on
# the output clock. The op keeps its nominal t_end / grid; its `tau` holds three rows:
# `start` and `end`, dτ_start / dθ and dτ_end / dθ on the run's clock, S -= f(x_start)
# dτ_start before the op (its grid rows carry it) and S += f(x_end) dτ_end after its rows (a
# row on the end is the left limit); `offset`, dO / dθ of the run's start on the output
# clock, which only the recorded rows get: S_row = S - f(x_row, t_row) dO. Expected rows
# are the closed forms at fixed output times, each row on the formula of the op that
# records it, with τ(θ) inside, S by the complex step. Here τ = 2 k (= 1 at k = 0.5).

DTAU = {"k": 2.0}


def _moving_end_parameter_step() -> dict[str, Any]:
    k2 = 2.0

    def fn(th: dict[str, Any]) -> Rows:
        k, x0 = th["k"], th["x0"]
        tau = 2 * k
        x1 = x0 * cmath.exp(-k * tau)
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.0, 0.5, 1.0)]
        rows += [(0, t, {"x": x1 * cmath.exp(-k2 * (t - tau))}) for t in (1.5, 2.0)]
        return rows

    ops = [
        INIT_DECAY,
        RESTART,
        _tau(_integrate(1.0, [0.0, 0.5, 1.0]), {}, DTAU),
        _set(params={"k": k2}),
        _tau(_integrate(2.0, [1.5, 2.0]), DTAU, DTAU),
        _emit(),
    ]
    return _vector(
        "moving_end_parameter_step",
        "A step of duration τ = 2 k, then a constant level of k for 1: the first op's end"
        " and the second op's start and end move by dτ/dk (S -= f dτ_start before an op,"
        " S += f dτ_end after its rows), so S jumps by (f⁻ - f⁺) dτ at the step.",
        "decay",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": _with_s(fn, ["k", "x0"]), "checkpoints": []},
        wrt=["k", "x0"],
    )


def _moving_left_limit() -> dict[str, Any]:
    k2 = 2.0

    def fn(th: dict[str, Any]) -> Rows:
        k = th["k"]
        tau = 2 * k
        x1 = 2.0 * cmath.exp(-k * tau)
        return [
            (0, 1.0, {"x": 2.0 * cmath.exp(-k * 1.0)}),
            (0, 1.0, {"x": x1 * cmath.exp(-k2 * (1.0 - tau))}),
            (0, 1.5, {"x": x1 * cmath.exp(-k2 * (1.5 - tau))}),
        ]

    ops = [
        INIT_DECAY,
        RESTART,
        _tau(_integrate(1.0, [1.0]), {}, DTAU),
        _set(params={"k": k2}),
        _tau(_integrate(1.5, [1.0, 1.5]), DTAU, DTAU),
        _emit(),
    ]
    return _vector(
        "moving_left_limit",
        "Rows exactly on a moving step boundary: the ending op's row is the left limit"
        " (recorded before its end shift), the next op's row at the same time the right"
        " limit (after its start shift). A finite difference is one-sided here.",
        "decay",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": _with_s(fn, ["k"]), "checkpoints": []},
        wrt=["k"],
    )


def _moving_across_switch() -> dict[str, Any]:
    wrt = ["k"]

    def fn(th: dict[str, Any]) -> Rows:
        k, x0, r = th["k"], th["x0"], THETA["r"]
        tau = 2 * k
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.5, 1.0)]
        x1 = x0 * cmath.exp(-k * tau)
        for t in (1.0, 1.5, 2.0):
            x, y = _iso(x1, 0.0, k, r, t - tau)
            rows.append((0, t, {"y": y, "x": x}))
        return rows

    ops = [
        INIT_DECAY,
        RESTART,
        _tau(_integrate(1.0, [0.5, 1.0]), {}, DTAU),
        _emit(),
        _switch("decay", "isomer", wrt),
        RESTART,
        _tau(_integrate(1.0, [0.0, 0.5, 1.0]), {}, {}, DTAU),
        _emit(),
    ]
    return _vector(
        "moving_across_switch",
        "A run of duration τ = 2 k, then a SWITCH (isomer adds y; n_y changes) and a run on"
        " its own clock whose output offset moves by τ: its rows get -f dτ with the"
        " post-switch model's f.",
        "decay",
        [_node(-1, ops, model="decay")],
        {"status": ["ok"], "rows": _with_s(fn, wrt), "checkpoints": []},
        wrt=wrt,
        models={"decay": wrt, "isomer": wrt},
    )


def _moving_cumulative() -> dict[str, Any]:
    # τ1 = 2 k (= 1), τ2 = 4 k² (= 1, dτ2/dk = 8 k = 4): every later boundary moves
    def fn(th: dict[str, Any]) -> Rows:
        k, x0 = th["k"], th["x0"]
        t1, t2 = 2 * k, 4 * k * k
        x1 = x0 * cmath.exp(-k * t1)
        x2 = x1 * cmath.exp(-2.0 * t2)
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.5, 1.0)]
        rows += [(0, t, {"x": x1 * cmath.exp(-2.0 * (t - t1))}) for t in (1.5, 2.0)]
        rows += [(0, t, {"x": x2 * cmath.exp(-(t - t1 - t2))}) for t in (2.5, 3.0)]
        return rows

    ops = [
        INIT_DECAY,
        RESTART,
        _tau(_integrate(1.0, [0.5, 1.0]), {}, {"k": 2.0}),
        _set(params={"k": 2.0}),
        _tau(_integrate(2.0, [1.5, 2.0]), {"k": 2.0}, {"k": 6.0}),
        _set(params={"k": 1.0}),
        _tau(_integrate(3.0, [2.5, 3.0]), {"k": 6.0}, {"k": 6.0}),
        _emit(),
    ]
    return _vector(
        "moving_cumulative",
        "Cumulative durations τ1 = 2 k and τ2 = 4 k²: the second boundary moves by"
        " dτ1 + dτ2, the last op of fixed duration by the same at both ends.",
        "decay",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": _with_s(fn, ["k", "x0"]), "checkpoints": []},
        wrt=["k", "x0"],
    )


def _moving_from_branch() -> dict[str, Any]:
    def end(th: dict[str, Any]) -> Any:
        k = th["k"]
        return 2.0 * cmath.exp(-k * 2 * k)

    def fn(th: dict[str, Any]) -> Rows:
        k = th["k"]
        tau, x1 = 2 * k, end(th)
        rows: Rows = [(0, 1.0, {"x": 2.0 * cmath.exp(-k * 1.0)})]
        rows += [
            (1, 1.0 + c, {"x": x1 * cmath.exp(-2.0 * (1.0 + c - tau))})
            for c in (0.0, 0.5, 1.0)
        ]
        return rows

    nodes = [
        _node(
            -1,
            [INIT_DECAY, RESTART, _tau(_integrate(1.0, [1.0]), {}, DTAU), _emit()],
            checkpoint=True,
        ),
        _node(
            0,
            [
                _set(params={"k": 2.0}),
                RESTART,
                _tau(_integrate(1.0, [0.0, 0.5, 1.0]), {}, {}, DTAU),
                _emit(),
            ],
        ),
    ]
    h = 1e-30
    s_end = end({"k": 0.5 + 1j * h}).imag / h
    cp = {
        "node": 0,
        "x": {"x": end({"k": 0.5}).real},
        "S": {"k": {"x": s_end}},
        "p": {"k": 0.5, "x0": 2.0, "a": 0.0},
        "offset": 1.0,
    }
    return _vector(
        "moving_from_branch",
        "A `from` continuation of a prefix that ends at τ = 2 k: the prefix's checkpoint"
        " carries the end shift; the child's output offset moves by τ, so its run (no"
        " expression of its own, fixed boundaries) has only an offset row.",
        "decay",
        nodes,
        {"status": ["ok", "ok"], "rows": _with_s(fn, ["k"]), "checkpoints": [cp]},
        wrt=["k"],
    )


def _moving_pre_run() -> dict[str, Any]:
    def fn(th: dict[str, Any]) -> Rows:
        k, x0 = th["k"], th["x0"]
        x_pre = x0 * cmath.exp(-3.0 * 2 * k)
        return [(0, t, {"x": x_pre * cmath.exp(-k * t)}) for t in (0.0, 1.0)]

    ops = [
        INIT_DECAY,
        PUSH,
        _set(params={"k": 3.0}),
        RESTART,
        _tau(_integrate(1.0, []), {}, DTAU),
        DISCARD,
        POP,
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
    ]
    return _vector(
        "moving_pre_run",
        "A `pre` run of duration τ = 2 k (off the output clock): its end shift (with the"
        " pushed level's f) reaches the main run's S, which has no boundary of its own.",
        "decay",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": _with_s(fn, ["k", "x0"]), "checkpoints": []},
        wrt=["k", "x0"],
    )


def _moving_then_steady() -> dict[str, Any]:
    kr, tot = 0.5, 1.5  # A0 + B0
    at = {"kf": 1.0}

    def fn(th: dict[str, Any]) -> Rows:
        kf = th["kf"]
        a_ss = tot * kr / (kf + kr)

        def a(t: float) -> Any:
            return a_ss + (1.0 - a_ss) * cmath.exp(-(kf + kr) * t)

        rows: Rows = [(0, t, {"A": a(t), "B": tot - a(t)}) for t in (1.0, 2.0)]
        rows.append((0, 2.0, {"A": a_ss, "B": tot - a_ss}))
        return rows

    ops = [
        _set(post="init", post_variables=["A", "B"]),
        RESTART,
        _tau(_integrate(2.0, [1.0, 2.0]), {}, {"kf": 2.0}),
        _steady(),
        _emit(),
    ]
    return _vector(
        "moving_then_steady",
        "A steady state after a run of duration τ = 2 kf: the end shift f dτ keeps the"
        " conserved total (Σ f = 0), so the steady state's S is the fixed-boundary one.",
        "conserved",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": _with_s(fn, ["kf"], at), "checkpoints": []},
        wrt=["kf"],
        rtol=1e-5,
        atol=1e-7,
    )


def _moving_zero_length() -> dict[str, Any]:
    def fn(th: dict[str, Any]) -> Rows:
        k, x0 = th["k"], th["x0"]
        tau = 2 * k
        x1 = x0 * cmath.exp(-k * tau)
        rows: Rows = [(0, t, {"x": x0 * cmath.exp(-k * t)}) for t in (0.5, 1.0, 1.0)]
        rows += [(0, t, {"x": x1 * cmath.exp(-2.0 * (t - tau))}) for t in (1.5, 2.0)]
        return rows

    ops = [
        INIT_DECAY,
        RESTART,
        _tau(_integrate(1.0, [0.5, 1.0]), {}, DTAU),
        _tau(_integrate(1.0, [1.0]), DTAU, DTAU),
        _set(params={"k": 2.0}),
        _tau(_integrate(2.0, [1.5, 2.0]), DTAU, DTAU),
        _emit(),
    ]
    return _vector(
        "moving_zero_length",
        "A zero-length step at a moving time (start = end = τ): its shifts cancel, its row"
        " is the carried state after the start shift, i.e. the previous op's left limit.",
        "decay",
        [_node(-1, ops)],
        {"status": ["ok"], "rows": _with_s(fn, ["k", "x0"]), "checkpoints": []},
        wrt=["k", "x0"],
    )


# Models that read `time` after a moving offset ##################################
#
# Every run restarts the model's `time` at 0, so a run whose start moves on the output
# clock is the same function of its own clock: the carried S has no term of dO, and a row
# at a fixed output time T reads the run at T - O(θ).


def _driven(x0: Any, t0: Any, t: Any, th: dict[str, Any], k: Any = None) -> Any:
    """x(t) of x' = b cos(w t) - k x from x(t0) = x0."""
    k, b, w = th["k"] if k is None else k, th["b"], th["w"]

    def p(s: Any) -> Any:
        return b * (k * cmath.cos(w * s) + w * cmath.sin(w * s)) / (k**2 + w**2)

    return p(t) + (x0 - p(t0)) * cmath.exp(-k * (t - t0))


def _separable(x0: Any, t: Any, th: dict[str, Any], k: Any = None) -> Any:
    """x(t) of x' = -k x² (1 + b sin(w t)) from x(0) = x0."""
    k, b, w = th["k"] if k is None else k, th["b"], th["w"]
    return 1.0 / (1.0 / x0 + k * (t + b / w * (1.0 - cmath.cos(w * t))))


DRIVEN = {"k": 0.5, "b": 2.0, "w": 3.0}
SEPARABLE = {"k": 0.5, "b": 0.5, "w": 3.0}
ROOT_DRIVEN = [RESTART, _tau(_integrate(1.0, [0.4, 0.9]), {}, DTAU), _emit()]


def _moving_time(
    name: str,
    description: str,
    nodes: list[dict[str, Any]],
    fn: Any,
    *,
    model: str = "driven",
    at: dict[str, float] = DRIVEN,
    checkpoints: list[dict[str, Any]] | None = None,
    models: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    wrt = list(at)
    return _vector(
        name,
        description,
        model,
        nodes,
        {
            "status": ["ok"] * len(nodes),
            "rows": _with_s(fn, wrt, at),
            "checkpoints": checkpoints or [],
        },
        wrt=wrt,
        models=models,
    )


def _moving_time_from_branch() -> dict[str, Any]:
    times = (0.0, 0.3, 1.1, 2.0)

    def ends(th: dict[str, Any]) -> tuple[Any, Any]:
        x1 = _driven(1.0, 0.0, 2 * th["k"], th)
        return x1, _driven(x1, 0.0, 2.0, th)

    def fn(th: dict[str, Any]) -> Rows:
        x1, _ = ends(th)
        rows: Rows = [(0, t, {"x": _driven(1.0, 0.0, t, th)}) for t in (0.4, 0.9)]
        rows += [
            (1, 1.0 + t, {"x": _driven(x1, 0.0, 1.0 + t - 2 * th["k"], th)})
            for t in times
        ]
        return rows

    def cp(node: int, offset: float) -> dict[str, Any]:
        s = {
            w: {"x": ends(DRIVEN | {w: DRIVEN[w] + 1j * H})[node].imag / H}
            for w in DRIVEN
        }
        return {
            "node": node,
            "x": {"x": complex(ends(DRIVEN)[node]).real},
            "S": s,
            "p": DRIVEN,
            "offset": offset,
        }

    return _moving_time(
        "moving_time_from_branch",
        "x' = b cos(w time) - k x: a run of fixed duration in a child of a prefix that ends"
        " at τ = 2 k. Its rows get -f(x_row, t_row) dτ; the checkpoints (the state at the"
        " run's end on its own clock) don't.",
        [
            _node(-1, ROOT_DRIVEN, checkpoint=True),
            _node(
                0,
                [RESTART, _tau(_integrate(2.0, list(times)), {}, {}, DTAU), _emit()],
                checkpoint=True,
            ),
        ],
        fn,
        checkpoints=[cp(0, 1.0), cp(1, 3.0)],
    )


def _moving_time_restart() -> dict[str, Any]:
    # runs of duration τ1 = 2 k (= 1), τ2 = k + 1 (= 1.5) and 1
    def fn(th: dict[str, Any]) -> Rows:
        k = th["k"]
        t1, t2 = 2 * k, k + 1
        x1 = _driven(1.0, 0.0, t1, th)
        x2 = _driven(x1, 0.0, t2, th)
        rows: Rows = [(0, t, {"x": _driven(1.0, 0.0, t, th)}) for t in (0.4, 0.9)]
        rows += [
            (0, 1.0 + t, {"x": _driven(x1, 0.0, 1.0 + t - t1, th)}) for t in (0.2, 1.1)
        ]
        rows += [
            (0, 2.5 + t, {"x": _driven(x2, 0.0, 2.5 + t - t1 - t2, th)})
            for t in (0.3, 1.0)
        ]
        return rows

    ops = [
        *ROOT_DRIVEN,
        RESTART,
        _tau(_integrate(1.5, [0.2, 1.1]), {}, {"k": 1.0}, DTAU),
        _emit(),
        RESTART,
        _tau(_integrate(1.0, [0.3, 1.0]), {}, {}, {"k": 3.0}),
        _emit(),
    ]
    return _moving_time(
        "moving_time_restart",
        "Three runs in one node, the first two of durations 2 k and k + 1: dO moves on at"
        " every EMIT by the run's own end row (dτ_end is on the run's clock).",
        [_node(-1, ops)],
        fn,
    )


def _moving_time_nonlinear() -> dict[str, Any]:
    times = (0.0, 0.3, 1.1, 2.0)

    def fn(th: dict[str, Any]) -> Rows:
        tau = 2 * th["k"]
        x1 = _separable(1.0, tau, th)
        rows: Rows = [(0, t, {"x": _separable(1.0, t, th)}) for t in (0.4, 0.9)]
        rows += [(1, 1.0 + t, {"x": _separable(x1, 1.0 + t - tau, th)}) for t in times]
        return rows

    return _moving_time(
        "moving_time_nonlinear",
        "x' = -k x² (1 + b sin(w time)) after a prefix that ends at τ = 2 k: a row's f is"
        " read at the row's own x and time.",
        [
            _node(-1, ROOT_DRIVEN),
            _node(
                0, [RESTART, _tau(_integrate(2.0, list(times)), {}, {}, DTAU), _emit()]
            ),
        ],
        fn,
        model="separable",
        at=SEPARABLE,
    )


def _moving_time_across_switch() -> dict[str, Any]:
    at = {"k": 0.5}
    times = (0.0, 0.5, 1.2)

    def fn(th: dict[str, Any]) -> Rows:
        k = th["k"]
        full = DRIVEN | {"k": k}
        x1 = 4.0 * cmath.exp(-k * 2 * k)
        rows: Rows = [(0, t, {"x": 4.0 * cmath.exp(-k * t)}) for t in (0.4, 0.9)]
        rows += [
            (0, 1.0 + t, {"x": _driven(x1, 0.0, 1.0 + t - 2 * k, full)}) for t in times
        ]
        return rows

    ops = [
        *ROOT_DRIVEN,
        _switch("decay", "driven", ["k"]),
        RESTART,
        _tau(_integrate(1.2, list(times)), {}, {}, DTAU),
        _emit(),
    ]
    return _moving_time(
        "moving_time_across_switch",
        "An autonomous run of duration τ = 2 k, then a SWITCH to a model that reads time"
        " (adds b and w): the rows' f is the new model's.",
        [_node(-1, ops, model="decay")],
        fn,
        model="decay",
        at=at,
        models={"decay": ["k"], "driven": ["k"]},
    )


def _moving_time_within_run() -> dict[str, Any]:
    k2 = 2.0

    def fn(th: dict[str, Any]) -> Rows:
        tau = 2 * th["k"]
        x1 = _driven(1.0, 0.0, tau, th)
        rows: Rows = [(0, t, {"x": _driven(1.0, 0.0, t, th)}) for t in (0.4, 0.9)]
        rows += [(0, t, {"x": _driven(x1, tau, t, th, k2)}) for t in (1.3, 2.0)]
        return rows

    ops = [
        RESTART,
        _tau(_integrate(1.0, [0.4, 0.9]), {}, DTAU),
        _set(params={"k": k2}),
        _tau(_integrate(2.0, [1.3, 2.0]), DTAU, {}),
        _emit(),
    ]
    return _moving_time(
        "moving_time_within_run",
        "A switch time τ = 2 k inside one run of a model that reads time (the run's clock"
        " goes on): boundary rows only, no offset row.",
        [_node(-1, ops)],
        fn,
    )


def _moving_time_left_limit() -> dict[str, Any]:
    def fn(th: dict[str, Any]) -> Rows:
        tau = 2 * th["k"]
        x1 = _driven(1.0, 0.0, tau, th)
        return [
            (0, 1.0, {"x": _driven(1.0, 0.0, 1.0, th)}),
            (1, 1.0, {"x": _driven(x1, 0.0, 1.0 - tau, th)}),
            (1, 1.5, {"x": _driven(x1, 0.0, 1.5 - tau, th)}),
        ]

    return _moving_time(
        "moving_time_left_limit",
        "Rows exactly on a moving run end of a model that reads time: the ending run's row is"
        " the left limit, the next run's first row the right one. f jumps there even"
        " without a change of the model, as time restarts at 0.",
        [
            _node(-1, [RESTART, _tau(_integrate(1.0, [1.0]), {}, DTAU), _emit()]),
            _node(
                0, [RESTART, _tau(_integrate(0.5, [0.0, 0.5]), {}, {}, DTAU), _emit()]
            ),
        ],
        fn,
    )


VECTORS = [
    _decay_values,
    _decay_sensitivities,
    _protocol_left_limit,
    _from_branch,
    _push_pop_pre,
    _set_reads_state,
    _assigned_parameter,
    lambda: _conserved_steady_state("ift"),
    lambda: _conserved_steady_state("integrate"),
    _failure_skips_descendants,
    _emit_state_and_shift,
    lambda: _switch_add_drop("direct"),
    lambda: _switch_add_drop("general"),
    _switch_default_rows,
    _switch_in_branches,
    _switch_then_assigned,
    _switch_then_steady,
    _switch_failures,
    lambda: _switch_bad_tree("rows_pending"),
    lambda: _switch_bad_tree("push_open"),
    _moving_end_parameter_step,
    _moving_left_limit,
    _moving_across_switch,
    _moving_cumulative,
    _moving_from_branch,
    _moving_pre_run,
    _moving_then_steady,
    _moving_zero_length,
    _moving_time_from_branch,
    _moving_time_restart,
    _moving_time_nonlinear,
    _moving_time_across_switch,
    _moving_time_within_run,
    _moving_time_left_limit,
]


# Adjoints (MxlPy #301) ########################################################
#
# The same op trees taped (OT_FLAG_TAPE on every INTEGRATE / STEADY): `cotangents` weight
# each expected row (variables and derived values by name), the expected gradient of
# L = sum(cotangent * row) w.r.t. the `wrt` directions (root P seeds, SWITCH default rows)
# and λ = dL/dx at every root, by the complex step through closed forms (as the switch
# vectors' S). An integrate op's `tau` holds the rows of the moving boundaries above.

ADJ_SOLVERS = [0, 3, 4, 5]  # the solvers with a discrete adjoint
KX = {"kx": "k * x"}
# derived values that read time, the second one only through the first
DRIVE = {"drive": "b * cos(w * time)", "drive_x": "drive * x"}

AdjRows = list[tuple[int, float, dict[str, Any]]]


def _defaults(model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    d = DEFINITIONS[model]
    return dict(d["parameters"]), {k: v["initial"] for k, v in d["variables"].items()}


def _loss(rows: AdjRows, cot: list[dict[str, float]]) -> Any:
    return sum(
        c * row[2][k] for row, w in zip(rows, cot, strict=True) for k, c in w.items()
    )


def _adjoint_vector(  # noqa: PLR0917
    name: str,
    description: str,
    model: str,
    nodes: list[dict[str, Any]],
    fn: Any,
    cot: list[dict[str, float]],
    *,
    wrt: list[str],
    models: dict[str, list[str]] | None = None,
    derived: dict[str, dict[str, str]] | None = None,
    status: list[str] | None = None,
    backward: str | None = None,
    failed_node: int | None = None,
) -> dict[str, Any]:
    """An adjoint vector; fn(θ, root states) gives the rows (node, t, values by name)."""
    theta, x_root = _defaults(model)
    for m in models or {}:
        theta = _defaults(m)[0] | theta
    n_roots = sum(n["parent"] < 0 for n in nodes)
    roots = [dict(x_root) for _ in range(n_roots)]
    rows = fn(dict(theta), [dict(r) for r in roots])
    assert len(rows) == len(cot), (name, len(rows), len(cot))  # noqa: S101
    models = models or {model: wrt}
    variables = {m: list(DEFINITIONS[m]["variables"]) for m in models}
    expected: dict[str, Any] = {
        "status": status or ["ok"] * len(nodes),
        "rows": [
            _row(
                node,
                t,
                {
                    k: complex(v).real
                    for k, v in x.items()
                    if any(k in vs for vs in variables.values())
                },
            )
            for node, t, x in rows
        ],
        "checkpoints": [],
    }
    if backward is not None:
        expected["backward"] = {"rc": backward, "node": failed_node}
    else:
        grad = {}
        for w in wrt:
            th: dict[str, Any] = dict(theta)
            th[w] = th[w] + 1j * H
            grad[w] = _loss(fn(th, [dict(r) for r in roots]), cot).imag / H
        lam = []
        for i, r in enumerate(roots):
            li = {}
            for v in r:
                xs: list[dict[str, Any]] = [dict(q) for q in roots]
                xs[i][v] = xs[i][v] + 1j * H
                li[v] = _loss(fn(dict(theta), xs), cot).imag / H
            lam.append(li)
        expected["gradient"] = grad
        expected["root_lambda"] = lam
    v = _vector(
        name,
        description,
        model,
        nodes,
        expected,
        wrt=wrt,
        solvers=ADJ_SOLVERS,
        rtol=1e-5,
        atol=1e-8,
        models=models,
    )
    v["roots"] = [
        {"x": r, "p": _defaults(model)[0], "offset": 0.0, "clock": 0.0} for r in roots
    ]
    for m, spec in v["models"].items():
        spec["derived"] = (derived or {}).get(m, {})
    v["cotangents"] = cot
    return v


def _adjoint_decay_rows() -> dict[str, Any]:
    grid = [0.0, 0.5, 1.0, 2.0]

    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        k, x0 = th["k"], xs[0]["x"]
        out: AdjRows = []
        for t in grid:
            x = x0 * cmath.exp(-k * t)
            out.append((0, t, {"x": x, "kx": k * x}))
        return out

    cot = [{"x": 1.0}, {"x": -0.5}, {"x": 2.0}, {"x": 1.5, "kx": 1.0}]
    return _adjoint_vector(
        "adjoint_decay_rows",
        "Cotangents on every row of one time course (the last one is the final state),"
        " a derived value's (kx = k x) through derived_grad; λ at the root.",
        "decay",
        [_node(-1, [RESTART, _integrate(2.0, grid), _emit()])],
        fn,
        cot,
        wrt=["k"],
        derived={"decay": KX},
    )


def _adjoint_forced_t0() -> dict[str, Any]:
    def g(k: Any, a: Any, t: float) -> Any:
        return a * (t / k - 1.0 / k**2)

    def at(k: Any, a: Any, x_in: Any, t0: float, t: float) -> Any:
        return (x_in - g(k, a, t0)) * cmath.exp(-k * (t - t0)) + g(k, a, t)

    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        k, a, x0 = th["k"], th["a"], xs[0]["x"]
        x1 = at(k, a, x0, 0.0, 1.0)
        return [
            (0, 0.5, {"x": at(k, a, x0, 0.0, 0.5)}),
            (0, 1.5, {"x": at(k, a, x1, 1.0, 1.5)}),
            (0, 2.0, {"x": at(k, a, x1, 1.0, 2.0)}),
        ]

    ops = [
        RESTART,
        _integrate(1.0, [0.5]),
        _integrate(2.0, [1.5, 2.0]),
        _emit(),
    ]
    return _adjoint_vector(
        "adjoint_forced_t0",
        "A non-autonomous RHS (x' = a time - k x): the second INTEGRATE's fresh IVP starts at"
        " its clock t0 = 1, not 0.",
        "forced",
        [_node(-1, ops)],
        fn,
        [{"x": 1.0}, {"x": -1.0}, {"x": 0.5}],
        wrt=["k", "a"],
    )


def _adjoint_set_initialise() -> dict[str, Any]:
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        del xs  # `initialise` overwrites the root state: λ = 0
        k2, x0 = 2 * th["k"], th["x0"]
        return [
            (0, t, {"x": x0 * cmath.exp(-k2 * t), "kx": k2 * x0 * cmath.exp(-k2 * t)})
            for t in (0.0, 1.0)
        ]

    ops = [
        _set(pre="double_k", pre_params=["k"], post="a_from_k", post_params=["a"]),
        INIT_DECAY,
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
    ]
    return _adjoint_vector(
        "adjoint_set_initialise",
        "SET with an expression level (k = 2 k) and an initial assignment (a = 3 k), then"
        " `initialise` from x0: the VJP through the value functions' gradients; derived"
        " cotangents read the set k.",
        "decay",
        [_node(-1, ops)],
        fn,
        [{"x": 1.0, "kx": 0.5}, {"x": -1.0, "kx": 2.0}],
        wrt=["k", "x0"],
        derived={"decay": KX},
    )


def _adjoint_set_reads_state() -> dict[str, Any]:
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        del th  # k is set from the state: no dependence on the root's k
        x0 = xs[0]["x"]
        k1 = x0 / 4
        out: AdjRows = [(0, t, {"x": x0 * cmath.exp(-k1 * t)}) for t in (0.5, 1.0)]
        x1 = 2 * x0 * cmath.exp(-k1)
        out.append((0, 2.0, {"x": x1 * cmath.exp(-k1)}))
        return out

    ops = [
        _set(pre="k_from_x", pre_params=["k"]),
        RESTART,
        _integrate(1.0, [0.5, 1.0]),
        _set(pre="double_x", pre_variables=["x"]),
        _integrate(2.0, [2.0]),
        _emit(),
    ]
    return _adjoint_vector(
        "adjoint_set_reads_state",
        "SETs reading the incoming state (k = x / 4, x = 2 x): λ flows through their"
        " gradients w.r.t. x; the root's k is cut (gradient 0).",
        "decay",
        [_node(-1, ops)],
        fn,
        [{"x": 1.0}, {"x": 2.0}, {"x": -1.0}],
        wrt=["k"],
    )


def _adjoint_push_pop() -> dict[str, Any]:
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        k, x_pre = th["k"], xs[0]["x"] * cmath.exp(-3.0)
        return [(0, t, {"x": x_pre * cmath.exp(-k * t)}) for t in (0.0, 1.0)]

    ops = [
        PUSH,
        _set(params={"k": 3.0}),
        RESTART,
        _integrate(1.0, []),
        DISCARD,
        POP,
        RESTART,
        _integrate(1.0, [0.0, 1.0]),
        _emit(),
    ]
    return _adjoint_vector(
        "adjoint_push_pop",
        "A `pre` run under a constant level (PUSH .. POP): the restored k's cotangent goes"
        " back past the PUSH, the pre run's level has none.",
        "decay",
        [_node(-1, ops)],
        fn,
        [{"x": 1.0}, {"x": 3.0}],
        wrt=["k"],
    )


def _adjoint_switch() -> dict[str, Any]:
    wrt = ["k", "r"]

    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        k, r = th["k"], th["r"]
        x, y = xs[0]["x"], xs[0]["y"]
        out: AdjRows = []
        for tau in (0.0, 1.0):
            xx, yy = _iso(x, y, k, r, tau)
            out.append((0, tau, {"x": xx, "y": yy, "kx": k * xx}))
        x1, _ = _iso(x, y, k, r, 1.0)
        out += [
            (
                0,
                1.0 + t,
                {"x": x1 * cmath.exp(-k * t), "kx": k * x1 * cmath.exp(-k * t)},
            )
            for t in (0.0, 1.0)
        ]
        x2 = x1 * cmath.exp(-k)
        for tau in (0.0, 1.0):
            xx, yy = _iso(x2, 0.0, k, r, tau)
            out.append((0, 2.0 + tau, {"x": xx, "y": yy, "kx": k * xx}))
        return out

    run = [RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]
    ops = [
        *run,
        _switch("isomer", "decay", wrt),
        *run,
        _switch("decay", "isomer", wrt, {"r": [0.0, 1.0]}),
        *run,
    ]
    cot = [
        {"x": 1.0, "y": 0.5},
        {"x": -1.0, "y": 2.0, "kx": 1.0},
        {"x": 0.5},
        {"x": 1.0, "kx": -2.0},
        {"y": 1.0},
        {"x": 2.0, "y": -1.0, "kx": 0.5},
    ]
    return _adjoint_vector(
        "adjoint_switch",
        "Structure switches isomer -> decay -> isomer: kept slots' cotangents go back to"
        " their source index, y's added back at its default (0, no row), r's back at its"
        " fitted value (a unit default row: its cotangent lands in dr); per-row layouts"
        " change across a SWITCH.",
        "isomer",
        [_node(-1, ops, model="isomer")],
        fn,
        cot,
        wrt=wrt,
        models={"isomer": ["r", "k"], "decay": ["k"]},
        derived={"isomer": KX, "decay": KX},
    )


def _adjoint_steady_conserved() -> dict[str, Any]:
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        kf, kr = th["kf"], th["kr"]
        tot = xs[0]["A"] + xs[0]["B"]
        a = tot * kr / (kf + kr)
        return [(0, 0.0, {"A": a, "B": tot - a})]

    return _adjoint_vector(
        "adjoint_steady_conserved",
        "A steady state with a conserved moiety: the transposed implicit function theorem"
        " with the link matrix; λ at the root is the gradient w.r.t. the total A + B.",
        "conserved",
        [_node(-1, [RESTART, _steady(), _emit()])],
        fn,
        [{"A": 1.0, "B": -2.0}],
        wrt=["kf", "kr"],
    )


def _adjoint_from_branch() -> dict[str, Any]:
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        del xs
        k, x0 = th["k"], th["x0"]
        x1 = x0 * cmath.exp(-k)
        out: AdjRows = [(0, 1.0, {"x": x1})]
        out += [(1, 1.0 + t, {"x": x1 * cmath.exp(-2.0 * t)}) for t in (0.0, 1.0)]
        out += [(2, 1.0 + t, {"x": 2 * x1 * cmath.exp(-k * t)}) for t in (0.5, 1.0)]
        return out

    nodes = [
        _node(
            -1, [INIT_DECAY, RESTART, _integrate(1.0, [1.0]), _emit()], checkpoint=True
        ),
        _node(
            0, [_set(params={"k": 2.0}), RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]
        ),
        _node(
            0,
            [
                _set(pre="double_x", pre_variables=["x"]),
                RESTART,
                _integrate(1.0, [0.5, 1.0]),
                _emit(),
            ],
        ),
    ]
    return _adjoint_vector(
        "adjoint_from_branch",
        "Two `from` continuations of one prefix: their cotangents at its end are summed, the"
        " prefix runs backwards once.",
        "decay",
        nodes,
        fn,
        [{"x": 1.0}, {"x": 2.0}, {"x": -1.0}, {"x": 0.5}, {"x": 1.5}],
        wrt=["k", "x0"],
    )


def _adjoint_emit_state() -> dict[str, Any]:
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        k, x0 = th["k"], xs[0]["x"]
        return [
            (0, 0.0, {"x": x0}),
            (0, 0.5, {"x": x0 * cmath.exp(-0.5 * k)}),
            (0, 1.0, {"x": x0 * cmath.exp(-k)}),
        ]

    ops = [EMIT_STATE, RESTART, _integrate(1.0, [0.5]), _emit(), EMIT_STATE]
    return _adjoint_vector(
        "adjoint_emit_state",
        "EMIT_STATE rows add their cotangent to λ where they stand.",
        "decay",
        [_node(-1, ops)],
        fn,
        [{"x": 1.0}, {"x": 2.0}, {"x": -3.0}],
        wrt=["k"],
    )


def _adjoint_emit_state_derived() -> dict[str, Any]:
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        k, x0 = th["k"], xs[0]["x"]
        x = x0 * cmath.exp(-k)
        return [(0, 1.0, {"x": x}), (0, 1.0, {"x": x, "kx": k * x})]

    ops = [RESTART, _integrate(1.0, [1.0]), _emit(), EMIT_STATE]
    return _adjoint_vector(
        "adjoint_emit_state_derived",
        "A derived value's cotangent on an EMIT_STATE row isn't supported (MxlPy: such"
        " cotangents weight variables only): the backward pass is OT_UNSUPPORTED.",
        "decay",
        [_node(-1, ops)],
        fn,
        [{"x": 1.0}, {"kx": 1.0}],
        wrt=["k"],
        derived={"decay": KX},
        backward="unsupported",
    )


def _adjoint_moving_boundaries() -> dict[str, Any]:
    # τ = 2 k (= 1 at k = 0.5): the first run ends at τ, the second runs from τ to τ + 1
    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        k, x0 = th["k"], xs[0]["x"]
        x1 = x0 * cmath.exp(-k * 2 * k)
        return [(0, 0.0, {"x": x1}), (0, 0.0, {"x": x1 * cmath.exp(-k)})]

    ops = [
        RESTART,
        _tau(_integrate(1.0, []), {}, {"k": 2.0}),
        EMIT_STATE,
        _tau(_integrate(2.0, []), {"k": 2.0}, {"k": 2.0}),
        EMIT_STATE,
    ]
    return _adjoint_vector(
        "adjoint_moving_boundaries",
        "Moving step boundaries (a duration τ = 2 k): an INTEGRATE's tau adds"
        " (λ_after f_end) dτ_end - (λ_start f_start) dτ_start, λ_after without the op's own"
        " rows (here EMIT_STATE rows after it).",
        "decay",
        [_node(-1, ops)],
        fn,
        [{"x": 1.0}, {"x": 2.0}],
        wrt=["k"],
    )


def _adjoint_moving_time() -> dict[str, Any]:
    # runs of duration τ = 2 k (= 1), then k + 1 (= 1.5) in the child
    def values(x: Any, t: Any, th: dict[str, Any]) -> dict[str, Any]:
        drive = th["b"] * cmath.cos(th["w"] * t)
        return {"x": x, "drive": drive, "drive_x": drive * x}

    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        x0, t1, t2 = xs[0]["x"], 2 * th["k"], th["k"] + 1
        x1 = _driven(x0, 0.0, t1, th)
        x2 = _driven(x1, 0.0, t2, th)
        rows: AdjRows = [
            (0, t, values(_driven(x0, 0.0, t, th), t, th)) for t in (0.4, 0.9)
        ]
        for start, local, x, o in (
            (1.0, (0.3, 1.1), x1, t1),
            (2.5, (0.2, 1.0), x2, t1 + t2),
        ):
            for c in local:
                t = start + c - o
                rows.append((1, start + c, values(_driven(x, 0.0, t, th), t, th)))
        return rows

    nodes = [
        _node(-1, ROOT_DRIVEN),
        _node(
            0,
            [
                RESTART,
                _tau(_integrate(1.5, [0.3, 1.1]), {}, {"k": 1.0}, DTAU),
                _emit(),
                RESTART,
                _tau(_integrate(1.0, [0.2, 1.0]), {}, {}, {"k": 3.0}),
                _emit(),
            ],
        ),
    ]
    return _adjoint_vector(
        "adjoint_moving_time",
        "A model that reads time after a moving prefix: -dO Σ cᵀ f at the rows' own x and"
        " time (c the states' cotangents, a derived value's ∂h/∂x part included), and"
        " -dO ∂h/∂t of derived values that read time, drive_x only through drive.",
        "driven",
        nodes,
        fn,
        [
            {"x": 1.0},
            {"drive_x": -0.5},
            {"x": 1.5, "drive": 0.5},
            {"x": -1.0, "drive_x": 2.0},
            {"drive_x": 1.0},
            {"x": 0.7, "drive": -1.0},
        ],
        wrt=["k", "b", "w"],
        derived={"driven": DRIVE},
    )


def _adjoint_failure() -> dict[str, Any]:
    nodes = [
        _node(-1, [RESTART, _steady(tol=1e-6), _emit()]),
        _node(0, [RESTART, _integrate(1.0, [1.0]), _emit()]),
        _node(-1, [RESTART, _integrate(1.0, [0.0, 1.0]), _emit()]),
    ]

    def fn(th: dict[str, Any], xs: list[dict[str, Any]]) -> AdjRows:
        return [(2, 0.0, {"x": xs[1]["x"]}), (2, 1.0, {"x": xs[1]["x"] + th["r"]})]

    return _adjoint_vector(
        "adjoint_failure",
        "A node fails in the taped forward (a steady state that never comes): the backward"
        " pass returns its code and index, no partial gradient of the other root.",
        "growth",
        nodes,
        fn,
        [{"x": 1.0}, {"x": 1.0}],
        wrt=["r"],
        status=["failed", "skipped", "ok"],
        backward="failed",
        failed_node=0,
    )


ADJOINTS = [
    _adjoint_decay_rows,
    _adjoint_forced_t0,
    _adjoint_set_initialise,
    _adjoint_set_reads_state,
    _adjoint_push_pop,
    _adjoint_switch,
    _adjoint_steady_conserved,
    _adjoint_from_branch,
    _adjoint_emit_state,
    _adjoint_emit_state_derived,
    _adjoint_moving_boundaries,
    _adjoint_moving_time,
    _adjoint_failure,
]


# Scenario-level lowering (MxlPy #299) ########################################
#
# A host lowers an `Edit` between two structures of a scenario to a SWITCH by matching
# names. The wire vectors above fix indices; these fix the name matching, which each host
# does on its own model representation: per switch (from one structure, a list of
# mxl-schemas model edits, to another) the target's variables / parameters with the
# source name each comes from (null: added, then its default and, for `wrt`, the
# default's row d default / dθ). Hosts map the names to their own indices.

CLAMP_Y = {"clampVariable": "y", "to": 0.5}
ADD_M = {"addParameter": "m", "value": 3.0}


def _lowering(
    name: str, description: str, model: str, wrt: list[str], switches: list[Any]
) -> dict[str, Any]:
    d = DEFINITIONS[model]
    out = []
    for source, target, expected in switches:
        out.append({"from": source, "to": target, "expected": expected})
    return {
        "name": name,
        "description": description,
        "model": model,
        "definition": d,
        "wrt": wrt,
        "switches": out,
    }


def _same(names: list[str]) -> dict[str, str]:
    return {k: k for k in names}


def _lowering_clamp() -> dict[str, Any]:
    pars = ["r", "k", "x0"]
    return _lowering(
        "lowering_clamp",
        "clampVariable drops a variable and adds a parameter of the same name (a new"
        " name: its default is the clamp's value, row 0); undoing it adds the variable"
        " back at its initial value. A parameter is never fed from a variable.",
        "isomer",
        ["k", "y"],
        [
            (
                [],
                [CLAMP_Y],
                {
                    "variables": {"x": "x"},
                    "parameters": {**_same(pars), "y": None},
                    "defaults": {"y": 0.5},
                    "default_rows": {"y": [0.0, 0.0]},
                },
            ),
            (
                [CLAMP_Y],
                [],
                {
                    "variables": {"y": None, "x": "x"},
                    "parameters": _same(pars),
                    "defaults": {"y": 0.0},
                    # y's initial value is fitted: its default is the fitted value
                    "default_rows": {"y": [0.0, 1.0]},
                },
            ),
        ],
    )


def _lowering_add_parameter() -> dict[str, Any]:
    pars = ["r", "k", "x0"]
    return _lowering(
        "lowering_add_parameter",
        "addParameter adds a parameter at its value; dropping the edit again drops it."
        " Edits compose: the target of a stage with both edits.",
        "isomer",
        ["k"],
        [
            (
                [],
                [ADD_M],
                {
                    "variables": _same(["y", "x"]),
                    "parameters": {**_same(pars), "m": None},
                    "defaults": {"m": 3.0},
                    "default_rows": {"m": [0.0]},
                },
            ),
            (
                [ADD_M],
                [ADD_M, CLAMP_Y],
                {
                    "variables": {"x": "x"},
                    "parameters": {**_same(pars), "m": "m", "y": None},
                    "defaults": {"y": 0.5},
                    "default_rows": {"y": [0.0]},
                },
            ),
            (
                [ADD_M, CLAMP_Y],
                [],
                {
                    "variables": {"y": None, "x": "x"},
                    "parameters": _same(pars),
                    "defaults": {"y": 0.0},
                    "default_rows": {"y": [0.0]},
                },
            ),
        ],
    )


LOWERING = [_lowering_clamp, _lowering_add_parameter]


# Op-tree fits (MxlPy #300) ####################################################
#
# A fit vector is a `jacobian_init_tree` call in readable form: the tree's nodes (the
# readable ops above), every model with its directions, the fitted parameter each θ feeds
# in it (`theta`, None: the model has none) and its derived targets (expressions over its
# names), the targets (state or derived, with their scale), the observations per recorded
# node and the start θ0. The arrays are flat in fit_tree.h's layout: observation (node k,
# target t, point j) is entry n_targets * obs_off[k] + t * obs_n[k] + j (obs_off the
# running sum of obs_n); null is NaN (missing data, or a target the node's models lack).
#
# Expected at θ0: `model` (jacobian_get_predictions; null where no model has the target),
# `residuals` ((model - data) / scale, 0 for missing data) and `jacobian` (one row per
# residual, d residual / d x with x = log θ for a log-fitted θ, else θ; by the complex step),
# |got - want| <= rtol |want| + atol. After the fit (data made at θ_true): `theta` within
# fit_rtol.

THETA_TRUE = {"k": 0.7, "x0": 2.5}
THETA_0 = {"k": 0.5, "x0": 2.0}


def _fit_joint_predictions(theta: dict[str, Any]) -> list[dict[str, list[Any]]]:
    """Per node, per target its model values at the node's points (None: no such target)."""
    k, x0 = theta["k"], theta["x0"]
    tot, kr, kr_pre, r = 1.5, 0.8, 0.2, 0.4
    xs0 = [x0 * cmath.exp(-k * t) for t in (0.5, 1.0)]
    x1 = x0 * cmath.exp(-k)
    iso = [_iso(x1, 0.0, k, r, tau) for tau in (0.5, 1.0)]
    a_pre = tot * kr_pre / (k + kr_pre)
    a_eq = tot * kr / (k + kr)
    a = [a_eq + (a_pre - a_eq) * cmath.exp(-(k + kr) * t) for t in (0.5, 2.0)]
    return [
        {"x": xs0, "y": [None] * 2, "kx": [k * x for x in xs0], "A": [None] * 2},
        {"x": [x0 * cmath.exp(-2 * k)], "y": [None], "kx": [k * x0 * cmath.exp(-2 * k)],
         "A": [None]},
        {"x": [x for x, _ in iso], "y": [y for _, y in iso], "kx": [k * x for x, _ in iso],
         "A": [None] * 2},
        {"x": [None] * 2, "y": [None] * 2, "kx": [None] * 2, "A": a},
    ]  # fmt: skip


def _flat(per_node: list[dict[str, list[Any]]], targets: list[str]) -> list[Any]:
    """Per-node values in fit_tree.h's flat layout."""
    out: list[Any] = []
    for node in per_node:
        for t in targets:
            out += node[t]
    return out


def _fit_joint() -> dict[str, Any]:
    targets = ["x", "y", "kx", "A"]
    scale = [1.0, 1.0, 2.0, 0.5]
    theta, log = ["k", "x0"], [True, False]
    obs_n = [2, 1, 2, 2]
    # observed: node 0 x, kx; node 1 x; node 2 x, y (not at 0.5), kx; node 3 A
    observed = [
        {"x": [1, 1], "kx": [1, 1]},
        {"x": [1]},
        {"x": [1, 1], "y": [0, 1], "kx": [1, 1]},
        {"A": [1, 1]},
    ]
    truth = _fit_joint_predictions(THETA_TRUE)
    data_nodes = [
        {
            t: [
                v.real if obs.get(t, [0] * n)[j] else None
                for j, v in enumerate(node[t])
            ]
            for t in targets
        }
        for node, obs, n in zip(truth, observed, obs_n, strict=True)
    ]
    data = _flat(data_nodes, targets)
    base = _flat(_fit_joint_predictions(THETA_0), targets)
    model = [None if v is None else v.real for v in base]
    n_t = len(targets)
    scales = [
        scale[t] for k, n in enumerate(obs_n) for t in range(n_t) for _ in range(n)
    ]
    residuals = [
        0.0 if d is None else (m - d) / sc
        for m, d, sc in zip(model, data, scales, strict=True)
    ]
    cols = []
    for name, is_log in zip(theta, log, strict=True):
        th: dict[str, Any] = dict(THETA_0)
        th[name] = th[name] + 1j * H
        step = _flat(_fit_joint_predictions(th), targets)
        chain = THETA_0[name] if is_log else 1.0
        cols.append(
            [
                0.0 if d is None else s.imag / H * chain / sc
                for s, d, sc in zip(step, data, scales, strict=True)
            ]
        )
    jacobian = [list(row) for row in zip(*cols, strict=True)]
    kx = {"kx": "k * x"}
    nodes = [
        _node(
            -1,
            [INIT_DECAY, RESTART, _integrate(1.0, [0.5, 1.0]), _emit()],
            model="decay",
        ),
        _node(0, [RESTART, _integrate(1.0, [1.0]), _emit()]),
        _node(
            0,
            [
                _switch("decay", "isomer", theta),
                _set(params={"r": 0.4}),
                RESTART,
                _integrate(1.0, [0.5, 1.0]),
                _emit(),
            ],
        ),
        _node(
            -1,
            [
                _set(params={"kr": 0.8}),
                _set(post="init", post_variables=["A", "B"]),
                PUSH,
                _set(params={"kr": 0.2}),
                RESTART,
                _steady(tol=1e-12),
                DISCARD,
                POP,
                RESTART,
                _integrate(2.0, [0.5, 2.0]),
                _emit(),
            ],
            model="conserved",
        ),
    ]
    for n, k in zip(nodes, obs_n, strict=True):
        n["obs_n"] = k
        if "model" not in n:
            n["model"] = "decay"

    def root(model: str) -> dict[str, Any]:
        d = DEFINITIONS[model]
        return {
            "x": {k: v["initial"] for k, v in d["variables"].items()},
            "p": dict(d["parameters"]),
        }

    return {
        "name": "fit_joint",
        "description": "A joint fit of θ = (log k, x0) over two base models (decay, and"
        " conserved with kf = k: one θ, per-model theta maps) with a `from` prefix (two"
        " conditions continue decay's run), a structure switch to isomer with a SET override"
        " (r = 0.4), a steady-state pre-run under its own kr (PUSH .. POP), derived targets"
        " (kx = k x in decay and isomer), missing data, targets a model lacks and per-target"
        " scales. Expected predictions, residuals and Jacobian at θ0 by the complex step, and"
        " θ̂ = θ_true (noise-free data).",
        "models": {
            "decay": {
                "definition": DEFINITIONS["decay"],
                "directions": ["k", "x0"],
                "theta": ["k", "x0"],
                "derived": kx,
            },
            "isomer": {
                "definition": DEFINITIONS["isomer"],
                "directions": ["k", "x0"],
                "theta": ["k", "x0"],
                "derived": kx,
            },
            "conserved": {
                "definition": DEFINITIONS["conserved"],
                "directions": ["kf"],
                "theta": ["kf", None],
                "derived": {},
            },
        },
        "roots": [root("decay"), root("conserved")],
        "nodes": nodes,
        "theta": theta,
        "theta0": [THETA_0[k] for k in theta],
        "log": log,
        "targets": [
            {"name": t, "kind": "state" if t in {"x", "y", "A"} else "derived"}
            for t in targets
        ],
        "scale": scale,
        "data": data,
        "solvers": ALL_SOLVERS,
        "solver_rtol": 1e-10,
        "solver_atol": 1e-12,
        # RADAU5 and CVODE BDF reach ~2e-8 at solver_rtol 1e-10, the explicit solvers 1e-8
        "rtol": 1e-7,
        "atol": 1e-10,
        "fit_rtol": 1e-4,
        "expected": {
            "model": model,
            "residuals": residuals,
            "jacobian": jacobian,
            "theta": [THETA_TRUE[k] for k in theta],
        },
    }


ADD_BACK_TRUE = {"k": 0.7, "x0": 2.5, "r": 1.2}
# away from the models' defaults (k = 0.5, x0 = 2, r = 1), which the wire's roots and
# SWITCH defaults hold: only θ written into the SWITCHes gives these predictions
ADD_BACK_0 = {"k": 0.6, "x0": 2.2, "r": 0.8}


def _add_back_predictions(theta: dict[str, Any]) -> list[dict[str, list[Any]]]:
    """Per node x and kx: decay, then per child growth (no k) and decay again."""
    k, x0, r = theta["k"], theta["x0"], theta["r"]
    xs0 = [x0 * cmath.exp(-k * t) for t in (0.5, 1.0)]
    grown = x0 * cmath.exp(-k) + r
    back = [grown * cmath.exp(-k * t) for t in (0.5, 1.0)]
    overridden = [grown * cmath.exp(-0.4 * t) for t in (0.5, 1.0)]
    return [
        {"x": xs0, "kx": [k * x for x in xs0]},
        {"x": [grown, *back], "kx": [None, *(k * x for x in back)]},
        {"x": [grown, *overridden], "kx": [None, *(0.4 * x for x in overridden)]},
    ]


def _fit_switch_add_back() -> dict[str, Any]:
    """A fitted parameter dropped by a SWITCH and added back by a later one."""
    theta, targets = ["k", "x0", "r"], ["x", "kx"]
    log, scale = [True, False, False], [1.0, 2.0]
    obs_n = [2, 3, 3]
    data = [
        None if v is None else v.real
        for v in _flat(_add_back_predictions(ADD_BACK_TRUE), targets)
    ]
    base = _flat(_add_back_predictions(ADD_BACK_0), targets)
    model = [None if v is None else v.real for v in base]
    scales = [sc for n in obs_n for sc in scale for _ in range(n)]
    residuals = [
        0.0 if m is None or d is None else (m - d) / sc
        for m, d, sc in zip(model, data, scales, strict=True)
    ]
    cols = []
    for name, is_log in zip(theta, log, strict=True):
        th: dict[str, Any] = dict(ADD_BACK_0)
        th[name] = th[name] + 1j * H
        chain = ADD_BACK_0[name] if is_log else 1.0
        cols.append(
            [
                0.0 if v is None else v.imag / H * chain / sc
                for v, sc in zip(
                    _flat(_add_back_predictions(th), targets), scales, strict=True
                )
            ]
        )
    grow = [
        _switch("decay", "growth", theta),
        RESTART,
        _integrate(1.0, [1.0]),
        _emit(),
        # the rows of the defaults stay 0 here: C sets the unit rows itself
        _switch("growth", "decay", theta),
    ]
    again = [RESTART, _integrate(1.0, [0.5, 1.0]), _emit()]
    nodes = [
        _node(-1, [INIT_DECAY, *again], model="decay"),
        _node(0, [*grow, *again], model="decay"),
        _node(0, [*grow, _set(params={"k": 0.4}), *again], model="decay"),
    ]
    for n, k in zip(nodes, obs_n, strict=True):
        n["obs_n"] = k
    decay = DEFINITIONS["decay"]
    return {
        "name": "fit_switch_add_back",
        "description": "Fitted parameters a SWITCH adds: an edit drops k (and x0) for growth,"
        " whose r is fitted and enters there first, a later one adds them back. θ = (log k,"
        " x0, r) feeds every added name, with a unit row, whatever value and row the wire"
        " gives it (here the models' defaults, not θ0, and zero rows). Two conditions share"
        " decay's run; the second sets k = 0.4 after the re-add, which overrides θ from there"
        " (kx there depends on k through x only). Expected predictions, residuals and"
        " Jacobian at θ0 by the complex step, and θ̂ = θ_true (noise-free data).",
        "models": {
            "decay": {
                "definition": decay,
                "directions": ["k", "x0"],
                "theta": ["k", "x0", None],
                "derived": {"kx": "k * x"},
            },
            "growth": {
                "definition": DEFINITIONS["growth"],
                "directions": ["r"],
                "theta": [None, None, "r"],
                "derived": {},
            },
        },
        "roots": [
            {
                "x": {k: v["initial"] for k, v in decay["variables"].items()},
                "p": dict(decay["parameters"]),
            }
        ],
        "nodes": nodes,
        "theta": theta,
        "theta0": [ADD_BACK_0[k] for k in theta],
        "log": log,
        "targets": [{"name": "x", "kind": "state"}, {"name": "kx", "kind": "derived"}],
        "scale": scale,
        "data": data,
        "solvers": ALL_SOLVERS,
        "solver_rtol": 1e-10,
        "solver_atol": 1e-12,
        "rtol": 1e-7,
        "atol": 1e-10,
        "fit_rtol": 1e-4,
        "expected": {
            "model": model,
            "residuals": residuals,
            "jacobian": [list(row) for row in zip(*cols, strict=True)],
            "theta": [ADD_BACK_TRUE[k] for k in theta],
        },
    }


FITS = [_fit_joint, _fit_switch_add_back]


# Scenario lowering (MxlPy #303) ###############################################
#
# A scenario vector is the wire MxlPy's `Lowering` makes of mxl-schemas scenarios
# (`analysis.execute` for `values`, `_conditions.sensitivities` for `forward`,
# `scenario_pullback` for `adjoint`), captured at its C calls. Input: `definitions` (every
# structure the scenarios reach, in the order MxlPy first compiles them: the base model's
# `edits` are [], the others the mxl-schemas edits that make them from it; variable and
# parameter order is the index space of every iarg), `scenarios` (by name), `run` (the
# scenario whose lowering is captured; all of them for `values` / `adjoint`), `wrt` and
# `mode`. Expected: per C call its models (indices into `definitions`), `n_wrt`, `theta`
# (what the n_wrt directions are), forward `directions` per model, the roots (`model`,
# `offset`, `x`, `p`, `x_sens` / `p_sens` = S / dp/dθ seeds, n_wrt rows) and the nodes:
# parent, start model, flags (1 RECORD, 2 CHECKPOINT), the ops (kind, op flags (1 TAPE),
# model at the op, literal iargs / dargs of the op itself, `tau` = dτ_start, dτ_end / dθ
# of a moving boundary, readable `names` of the indices) and `outputs`: per EMIT /
# EMIT_STATE of a recorded node, the output times a host keeps (stage-chain semantics:
# own clock from 0, times shifted by the previous stages' ends, a later stage's first
# row dropped; children start at their parent's end offset). Floats compare with rel tol
# 1e-12, everything else exactly.

SL_RTOL = 1e-12


def _sl_flux(k: float, x: float, r: float, y: float) -> float:
    return k * x - r * y


def _sl_forcing(a: float, t: float) -> float:
    return a * t


def _sl_inflow(u: float, k: float, x: float) -> float:
    return u - k * x


SL_BASES: dict[str, dict[str, Any]] = {
    # the isomer pair with a time-dependent input on x: a stage's clock is its own
    "forced_isomer": {
        "variables": {
            "y": {"rhs": "k * x - r * y", "initial": 0.0},
            "x": {"rhs": "a * time - (k * x - r * y)", "initial": 4.0},
        },
        "parameters": {"r": 0.25, "k": 0.5, "a": 0.4},
    },
    "inflow": {
        "variables": {"x": {"rhs": "u - k * x", "initial": 4.0}},
        "parameters": {"k": 0.5, "u": 0.0},
    },
}


def _sl_model(base: str, params: dict[str, float] | None = None) -> Any:
    from mxlpy import Model  # noqa: PLC0415

    d = SL_BASES[base]
    m = Model()
    m.add_parameters(dict(d["parameters"]) | (params or {}))
    m.add_variables({k: v["initial"] for k, v in d["variables"].items()})
    if base == "forced_isomer":
        m.add_reaction(
            "v", _sl_flux, args=["k", "x", "r", "y"], stoichiometry={"x": -1, "y": 1}
        )
        m.add_reaction("u", _sl_forcing, args=["a", "time"], stoichiometry={"x": 1})
    else:
        m.add_reaction("v", _sl_inflow, args=["u", "k", "x"], stoichiometry={"x": 1})
    return m


class _SlCapture:
    """Every `Lowering` and `call_tree` call while active (the real calls still run)."""

    def __init__(self) -> None:
        self.lowerings: list[Any] = []
        self.calls: list[dict[str, Any]] = []

    def __enter__(self) -> Self:
        from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415

        self._saved = nt.Lowering, nt.call_tree
        lowerings, calls = self.lowerings, self.calls
        base, call_tree = self._saved

        class Recording(base):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                lowerings.append(self)

        def call(backend: str, models: Any, wire: Any, roots: Any, **kw: Any) -> Any:
            calls.append({"models": list(models), "wire": wire, "roots": list(roots)})
            calls[-1] |= kw
            return call_tree(backend, models, wire, roots, **kw)

        nt.Lowering, nt.call_tree = Recording, call  # type: ignore[misc]
        return self

    def __exit__(self, *exc: object) -> None:
        from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415

        nt.Lowering, nt.call_tree = self._saved  # type: ignore[misc]

    def lowering_of(self, wire: Any) -> Any:
        [low] = [x for x in self.lowerings if x.wire is wire]
        return low


class _SlWriter:
    """Serialises captured calls; `definitions` grow by structure, first use first."""

    def __init__(self, base: str) -> None:
        self.base = base
        self.definitions: list[dict[str, Any]] = []
        self.index: dict[tuple[str, ...], int] = {}

    def model(self, mo: Any) -> int:
        """The index of `mo`'s structure in `definitions`."""
        if (i := self.index.get(mo.structure)) is None:
            rhs = SL_BASES[self.base]["variables"]
            self.definitions.append(
                {
                    "edits": [json.loads(e) for e in mo.structure],
                    "definition": {
                        "variables": {
                            k: {"rhs": rhs[k]["rhs"], "initial": mo.defaults_x[k]}
                            for k in mo.var_names
                        },
                        "parameters": {k: mo.defaults_p[k] for k in mo.low.par_names},
                    },
                }
            )
            i = self.index[mo.structure] = len(self.definitions) - 1
        return i

    def call(
        self,
        lowering: Any,
        *,
        roots: list[Any],
        n_wrt: int,
        theta: list[str],
        root_p: list[Any] | None = None,
        root_sens: list[tuple[Any, Any]] | None = None,
        directions: list[list[str]] | None = None,
        taped: bool = False,
        from_call: int | None = None,
    ) -> dict[str, Any]:
        """One C call: its models, roots and nodes.

        `from_call`: the call whose end state the roots are (their x, p and
        seeds are then integration results, not lowering).
        """
        w = lowering.wire
        models = lowering.models
        defs = [self.model(mo) for mo in models]
        starts = [k for k, p in enumerate(w.parent) if p < 0]
        out_roots = []
        for b, (cp, k) in enumerate(zip(roots, starts, strict=True)):
            mo = models[w.node_model[k]]
            p = (
                [cp.parameters[n] for n in mo.low.par_names]
                if root_p is None
                else root_p[b]
            )
            root: dict[str, Any] = {
                "model": defs[w.node_model[k]],
                "offset": float(cp.offset),
                "from_call": from_call,
                "x": [float(cp.variables[n]) for n in mo.var_names],
                "p": [float(v) for v in p],
            }
            if root_sens is not None:
                s, dp = root_sens[b]
                root["x_sens"] = None if s is None else _sl_rows(s)
                root["p_sens"] = _sl_rows(dp)
            out_roots.append(root)
        call: dict[str, Any] = {
            "models": defs,
            "n_wrt": n_wrt,
            "theta": theta,
        }
        if directions is not None:
            call["directions"] = directions
        call["roots"] = out_roots
        call["nodes"] = self._nodes(lowering, defs, roots, n_wrt, taped=taped)
        return call

    def _nodes(
        self,
        lowering: Any,
        defs: list[int],
        roots: list[Any],
        n_wrt: int,
        *,
        taped: bool,
    ) -> list[dict[str, Any]]:
        from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415

        w = lowering.wire
        op_model, _ = w.models_of()
        taus = [t for t in w.op_tau if t >= 0]
        infos = {info.k: info for info in lowering.nodes}
        offsets: dict[int, float] = {}
        seen: set[str] = set()
        nodes = []
        root_at = 0
        for k, parent in enumerate(w.parent):
            info = infos[k]
            by_op = dict(info.ops)
            if parent < 0:
                offset = float(roots[root_at].offset)
                root_at += 1
            else:
                offset = offsets[parent]
            ops = []
            outputs: list[dict[str, Any]] = []
            pending: list[float] = []
            record = bool(w.flags[k] & nt.OT_NODE_RECORD)
            for o in range(w.op_start[k], w.op_start[k] + w.op_count[k]):
                code = w.op_code[o]
                last = o + 1 == len(w.op_code)
                ia = w.iargs[w.op_iarg[o] : len(w.iargs) if last else w.op_iarg[o + 1]]
                da_end = min([*taus, len(w.dargs)]) if last else w.op_darg[o + 1]
                da = w.dargs[w.op_darg[o] : da_end]
                mo = lowering.models[op_model[o]]
                op: dict[str, Any] = {
                    "kind": SL_KINDS[code],
                    "flags": int(taped and code in (nt.OT_INTEGRATE, nt.OT_STEADY)),
                    "model": defs[op_model[o]],
                    "iargs": [int(i) for i in ia],
                    "dargs": [float(d) for d in da],
                }
                if (t := w.op_tau[o]) >= 0:
                    op["tau"] = {
                        "start": [float(v) for v in w.dargs[t : t + n_wrt]],
                        "end": [float(v) for v in w.dargs[t + n_wrt : t + 2 * n_wrt]],
                        "offset": [
                            float(v) for v in w.dargs[t + 2 * n_wrt : t + 3 * n_wrt]
                        ],
                    }
                if code == nt.OT_SET:
                    op["names"] = _sl_set_names(ia, mo)
                    op["values"] = _sl_set_values(by_op[o], mo)
                elif code == nt.OT_SWITCH:
                    op["names"] = _sl_switch_names(ia, lowering.models, mo)
                ops.append(op)
                match code:
                    case nt.OT_INTEGRATE:
                        # an op recording its start (forward / adjoint grids)
                        # repeats the previous op's end: hosts keep that row once
                        for t in da[1 : 1 + ia[0]]:
                            if not pending or float(t) != pending[-1]:
                                pending.append(float(t))
                    case nt.OT_RESTART | nt.OT_DISCARD:
                        pending = []
                    case nt.OT_STEADY:
                        # its rows: the steady state, at the run's start (local 0)
                        pending = [0.0]
                    case nt.OT_EMIT_STATE if record:
                        name = by_op[o].scenario
                        outputs.append({"op": o, "scenario": name, "times": [offset]})
                        seen.add(name)
                    case nt.OT_EMIT:
                        emit = by_op[o]
                        times = list(emit.keep) if emit.keep is not None else pending
                        times = [float(t) + offset for t in times]
                        if not emit.first and emit.scenario in seen:
                            times = times[1:]
                        if record:
                            outputs.append(
                                {"op": o, "scenario": emit.scenario, "times": times}
                            )
                            seen.add(emit.scenario)
                        offset += float(da[0])
                        pending = []
            offsets[k] = offset
            nodes.append(
                {
                    "scenario": info.tree.scenario.name,
                    "parent": parent,
                    "model": defs[w.node_model[k]],
                    "flags": int(w.flags[k]),
                    "ops": ops,
                    "outputs": outputs,
                }
            )
        return nodes


SL_KINDS = {0: "set", 1: "restart", 2: "integrate", 3: "steady", 4: "push", 5: "pop",
            6: "emit", 7: "emit_state", 8: "discard", 9: "switch"}  # fmt: skip


def _sl_rows(a: Any) -> list[list[float]]:
    import numpy as np  # noqa: PLC0415

    return [
        [float(v) for v in row] for row in np.atleast_2d(np.asarray(a, dtype=float))
    ]


def _sl_set_names(ia: list[int], mo: Any) -> dict[str, list[str]]:
    """op_tree.h's SET iargs by name: pre-function targets, constants, post targets."""
    par, var = mo.low.par_names, mo.var_names
    out: dict[str, list[str]] = {}
    at = 2
    for key, names in (
        ("pre_parameters", par),
        ("pre_variables", var),
        ("parameters", par),
        ("variables", var),
        ("post_parameters", par),
        ("post_variables", var),
    ):
        n = ia[at]
        if n:
            out[key] = [names[i] for i in ia[at + 1 : at + 1 + n]]
        at += 1 + n
    return out


def _sl_set_values(op: Any, mo: Any) -> dict[str, dict[str, Any]]:
    """The `SetValues` a SET lowers (numbers or mxl-schemas expressions), by name."""
    return {
        kind: {mo.ids.name(k): v for k, v in table.items()}
        for kind, table in (("parameters", op.parameters), ("variables", op.variables))
        if table
    }


def _sl_switch_names(ia: list[int], models: list[Any], source: Any) -> dict[str, Any]:
    """A SWITCH's gather: each target name with the source name it comes from (None: added)."""
    target = models[ia[0]]
    n_y = len(target.var_names)
    src_x, src_p = ia[1 : 1 + n_y], ia[1 + n_y :]
    return {
        "variables": {
            k: None if i < 0 else source.var_names[i]
            for k, i in zip(target.var_names, src_x, strict=True)
        },
        "parameters": {
            k: None if i < 0 else source.low.par_names[i]
            for k, i in zip(target.low.par_names, src_p, strict=True)
        },
    }


def _sl_scenarios(raw: dict[str, Any]) -> Any:
    from mxlpy.analysis._spec import from_dict  # noqa: PLC0415

    [a] = from_dict(
        {"kind": "analysis", "analyses": [{"id": "vector", "scenarios": raw}]}
    )
    return a.scenarios


def _sl_values(
    base: str, raw: dict[str, Any], params: dict[str, float] | None = None
) -> dict[str, Any]:
    """`analysis.execute`'s C call of every scenario (values): one wire."""
    from mxlpy.analysis import _ops  # noqa: PLC0415
    from mxlpy.analysis._switch_times import bind_durations  # noqa: PLC0415
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    m = _sl_model(base, params)
    scenarios = _sl_scenarios(raw)
    writer = _SlWriter(base)
    executor = _ops.Executor(m, lambda _: Native)
    with _SlCapture() as cap:
        out = executor.execute(_ops.lower(bind_durations(scenarios, m)), set(scenarios))
    [c] = cap.calls
    call = writer.call(cap.lowering_of(c["wire"]), roots=c["roots"], n_wrt=0, theta=[])
    # the outputs are the frames Executor.execute returns (all rows, shifted times)
    got: dict[str, list[float]] = {}
    for node in call["nodes"]:
        for o in node["outputs"]:
            got.setdefault(o["scenario"], []).extend(o["times"])
    for name, df in out.items():
        assert df is not None  # noqa: S101
        want = [float(t) for t in df.index]
        if got[name] != want:
            msg = f"{name}: outputs {got[name]} != Executor.execute's {want}"
            raise AssertionError(msg)
    return {"definitions": writer.definitions, "calls": [call]}


def _sl_forward(
    base: str,
    raw: dict[str, Any],
    run: str,
    wrt: list[str],
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """`_conditions.sensitivities` of scenario `run`: one C call per node of its chain."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mxlpy.analysis import _conditions  # noqa: PLC0415
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    m = _sl_model(base, params)
    scenarios = _sl_scenarios(raw)
    writer = _SlWriter(base)
    with _SlCapture() as cap:
        res = _conditions.sensitivities(
            m, scenarios[run], None, wrt, SimpleNamespace(integrator=Native)
        )
    res.unwrap_or_err()
    calls = []
    for c in cap.calls:
        low = cap.lowering_of(c["wire"])
        sens = c["sens"]
        calls.append(
            writer.call(
                low,
                roots=c["roots"],
                n_wrt=sens[0].n_wrt,
                theta=list(wrt),
                root_p=c["root_p"],
                root_sens=c["root_sens"],
                directions=[
                    [mo.low.par_names[i] for i in s.dir_par]
                    for mo, s in zip(low.models, sens, strict=True)
                ],
                from_call=len(calls) - 1 if calls else None,
            )
        )
    if len(calls) != len(scenarios[run].chain()):
        msg = (
            f"{run}: {len(calls)} C calls for a chain of {len(scenarios[run].chain())}"
        )
        raise AssertionError(msg)
    return {"definitions": writer.definitions, "calls": calls}


def _sl_adjoint(
    base: str,
    raw: dict[str, Any],
    wrt: list[str],
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """`scenario_pullback`'s taped C call of every scenario (discrete adjoint)."""
    import numpy as np  # noqa: PLC0415

    from mxlpy.adjoint_sensitivities import scenario_pullback  # noqa: PLC0415
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    m = _sl_model(base, params)
    scenarios = _sl_scenarios(raw)
    writer = _SlWriter(base)
    pb = scenario_pullback(
        m,
        scenarios,
        dict.fromkeys(scenarios),
        wrt,
        integrator=Native,
        method="discrete_adjoint",
    ).unwrap_or_err()
    tree = pb._native  # noqa: SLF001
    if tree is None:
        msg = "the adjoint didn't run in C"
        raise AssertionError(msg)
    n_wrt = len(tree.roots) * len(tree.names)
    seeds = np.asarray(tree._root_seeds()).reshape(-1)  # noqa: SLF001
    root_sens = []
    at = 0
    for r in tree.roots:
        n_p = len(tree.models[r.model].low.par_names)
        root_sens.append((None, seeds[at : at + n_wrt * n_p].reshape(n_wrt, n_p)))
        at += n_wrt * n_p
    call = writer.call(
        tree.lowering,
        roots=[r.start for r in tree.roots],
        n_wrt=n_wrt,
        theta=[f"{b}:{k}" for b in range(len(tree.roots)) for k in tree.names],
        root_p=tree._root_p(),  # noqa: SLF001
        root_sens=root_sens,
        taped=True,
    )
    return {"definitions": writer.definitions, "calls": [call]}


def _sl_vector(
    name: str,
    description: str,
    base: str,
    raw: dict[str, Any],
    mode: str,
    *,
    wrt: list[str] = (),  # type: ignore[assignment]
    run: str | None = None,
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """`params`: the model's parameter values (durations read these, not the scenario's)."""
    from mxlpy.analysis._native_tree import solver_settings  # noqa: PLC0415
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    settings = solver_settings(Native)
    match mode:
        case "values":
            got = _sl_values(base, raw, params)
        case "forward":
            assert run is not None  # noqa: S101
            got = _sl_forward(base, raw, run, list(wrt), params)
        case _:
            got = _sl_adjoint(base, raw, list(wrt), params)
    return {
        "name": name,
        "description": description,
        "mode": mode,
        "rtol": SL_RTOL,
        "solver": {
            "solver": settings.solver,
            "rtol": settings.rtol,
            "atol": settings.atol,
        },
        "definitions": got["definitions"],
        "scenarios": raw,
        "run": run,
        "wrt": list(wrt),
        "expected": {"calls": got["calls"]},
    }


def _tc(*t: float) -> dict[str, Any]:
    return {"kind": "timeCourse", "tEval": list(t)}


def _param(k: str) -> dict[str, Any]:
    return {"type": "Name", "value": f"param.{k}"}


def _times(factor: float, k: str) -> dict[str, Any]:
    return {"type": "Mul", "children": [{"type": "Num", "value": factor}, _param(k)]}


SL_STAGES = {
    "chain": {
        "parameters": {"k": 0.6},
        "stages": [
            {"simulate": _tc(0.0, 0.5, 1.0)},
            {"edits": [{"clampVariable": "y", "to": 0.5}], "simulate": _tc(0.0, 1.0)},
            {
                "edits": [{"addParameter": "m", "value": 3.0}],
                "simulate": _tc(0.0, 0.5, 2.0),
            },
        ],
    }
}


def _sl_stages(mode: str) -> dict[str, Any]:
    return _sl_vector(
        f"scenario_stages_{mode}",
        "A stage chain on a model whose right-hand side reads time: each stage a SWITCH,"
        " RESTART (its own clock from 0), its run and EMIT shifting the output times by"
        " its end. The second stage clamps y (drops a variable, adds a parameter), the"
        " third adds the variable back and the parameter m. Every stage is recorded; a"
        " later stage's first row (on the earlier stage's end) is dropped.",
        "forced_isomer",
        SL_STAGES,
        mode,
        wrt=["k", "r"] if mode != "values" else [],
        run="chain" if mode == "forward" else None,
    )


def _sl_parameters() -> dict[str, Any]:
    return _sl_vector(
        "scenario_parameters_forward",
        "Parameter-only edits: the root's `parameters` / `initial` (a number and an"
        " expression) run on the host (the root's start, its S and dp/dθ seeds); a"
        " stage chain without structure edits lowers no SWITCH.",
        "forced_isomer",
        {
            "edited": {
                "parameters": {"k": 0.6, "r": _times(2.0, "k")},
                "initial": {"x": 3.0},
                "stages": [
                    {"simulate": _tc(0.0, 1.0)},
                    {"simulate": _tc(0.0, 0.5, 1.0)},
                ],
            }
        },
        "forward",
        wrt=["k", "a"],
        run="edited",
    )


SL_FROM = {
    "parent": {"parameters": {"k": 0.6}, "simulate": _tc(0.0, 0.5, 1.5)},
    "child": {
        "from": "parent",
        "parameters": {"a": 0.8, "r": _times(2.0, "r")},
        "initial": {"y": 1.0},
        "simulate": _tc(0.0, 1.0, 2.0),
    },
}


def _sl_from(mode: str) -> dict[str, Any]:
    return _sl_vector(
        f"scenario_from_{mode}",
        "A `from` child (a parameter set, an expression, a bolus): its node continues"
        " the parent's (values: one call, the child a child node starting at the parent's"
        " end offset; forward: one call per node of the chain, the parent's unrecorded).",
        "forced_isomer",
        SL_FROM,
        mode,
        wrt=["k", "a"] if mode == "forward" else [],
        run="child" if mode == "forward" else None,
    )


def _sl_pre() -> dict[str, Any]:
    return _sl_vector(
        "scenario_pre_values",
        "A `pre` run: PUSH, its `set`, RESTART, the run, DISCARD, POP before the recorded"
        " run; it doesn't move the output offset.",
        "forced_isomer",
        {
            "acclimated": {
                "parameters": {"k": 0.6},
                "pre": [{"kind": "timeCourse", "tEval": [0.0, 3.0], "set": {"a": 0.0}}],
                "simulate": _tc(0.0, 1.0, 2.0),
            }
        },
        "values",
    )


SL_DURATION = {
    "pulse": {
        "simulate": {
            "kind": "protocol",
            "steps": [
                {"duration": _times(2.0, "k"), "set": {"u": 1.0}},
                {"duration": 1.0, "set": {"u": 0.0}},
            ],
            "tEval": [0.0, 0.5, 1.5, 2.0],
        }
    }
}


def _sl_duration(mode: str) -> dict[str, Any]:
    return _sl_vector(
        f"scenario_duration_{mode}",
        "An expression step duration τ = 2 k (= 1 at k = 0.5): the first INTEGRATE's end"
        " and the second's start and end move, rows dτ / dθ in the op's `tau`.",
        "inflow",
        SL_DURATION,
        mode,
        wrt=["k", "u"],
        run="pulse" if mode == "forward" else None,
    )


SL_STEPS = {
    "pulse": {
        "simulate": {
            "kind": "protocol",
            "pointsPerStep": 4,
            "steps": [
                {"duration": 1.0, "set": {"u": 1.0}},
                {"duration": 0.5, "set": {"u": 0.0}, "points": 2},
            ],
        }
    }
}


def _sl_steps(mode: str) -> dict[str, Any]:
    return _sl_vector(
        f"scenario_steps_{mode}",
        "A protocol without `tEval`: each step records `points` (default `pointsPerStep`)"
        " + 1 evenly spaced times from its start to its end, as the values path does"
        " (`Simulator.simulate(t_end, steps=points)`); a later step skips its start.",
        "inflow",
        SL_STEPS,
        mode,
        wrt=["k", "u"],
        run="pulse" if mode == "forward" else None,
    )


def _sl_steady(mode: str) -> dict[str, Any]:
    return _sl_vector(
        f"scenario_steady_{mode}",
        "A steady-state simulate: one STEADY op (MxlPy's criterion, `rel_norm` and"
        " `at_end` = 1: the row is the steady state, recorded at the op's end) and its"
        " EMIT.",
        "inflow",
        {"ss": {"parameters": {"k": 0.5}, "simulate": {"kind": "steadyState"}}},
        mode,
        wrt=["k", "u"] if mode == "forward" else [],
        run="ss" if mode == "forward" else None,
    )


def _sl_moving(at: str) -> dict[str, Any]:
    k = {"theta0": 0.5, "theta1": 0.8}[at]
    return _sl_vector(
        f"scenario_moving_{at}_forward",
        "One moving condition lowered at two θ (the host of a fit re-lowers it at every"
        f" trial point): τ = 2 k, here k = {k} (τ = {2 * k}). At θ0 the observation at"
        " 1.5 lies in the second step, at θ1 (τ = 1.6) in the first: the rows are"
        " re-partitioned into ops and the shift rows dτ / dθ follow.",
        "inflow",
        SL_DURATION,
        "forward",
        wrt=["k", "u"],
        run="pulse",
        params={"k": k},
    )


SL_FROM_MOVING = {
    "lead": {
        "simulate": {
            "kind": "protocol",
            "steps": [{"duration": _times(2.0, "k"), "set": {"a": 0.8}}],
        }
    },
    "child": {
        "from": "lead",
        "stages": [
            {"simulate": _tc(0.0, 1.0)},
            {"simulate": _tc(0.0, 0.5, 1.0)},
        ],
    },
}


def _sl_from_moving(mode: str) -> dict[str, Any]:
    return _sl_vector(
        f"scenario_from_moving_{mode}",
        "Runs of fixed duration after a prefix that ends at τ = 2 k, on a model whose"
        " right-hand side reads time: their ops have zero dτ rows and a nonzero dO"
        " (`offset`), the same in both stages. The prefix's op has the end row only.",
        "forced_isomer",
        SL_FROM_MOVING,
        mode,
        wrt=["k", "r"],
        run="child" if mode == "forward" else None,
    )


def _sl_from_edited(to: str) -> dict[str, Any]:
    stages = [
        {"simulate": _tc(0.0, 1.0)},
        {"edits": [{"clampVariable": "y", "to": 0.5}], "simulate": _tc(0.0, 1.0)},
    ]
    child: dict[str, Any] = {
        "clamped": {
            "from": "parent",
            "parameters": {"a": _times(2.0, "k")},
            "simulate": {
                "kind": "protocol",
                "steps": [{"duration": _times(2.0, "k"), "set": {"r": 0.4}}],
            },
        },
        "base": {
            "from": "parent",
            "stages": [
                {"simulate": _tc(0.0, 0.5)},
                {
                    "edits": [{"addParameter": "m", "value": 3.0}],
                    "simulate": _tc(0.0, 1.0),
                },
            ],
        },
    }[to]
    scenarios: dict[str, Any] = {"parent": {"stages": stages}, "child": child}
    if to == "clamped":
        # after a moving end in the clamped structure: its output offset moves
        scenarios["grandchild"] = {"from": "child", "simulate": _tc(0.0, 1.0)}
    return _sl_vector(
        f"scenario_from_{to}_forward",
        "A `from` chain over several structures, one call per node: the parent's second"
        " stage clamps y, whose initial value is fitted (a parameter there, without a"
        " unit row). "
        + (
            "The child continues in the clamped structure with a set and a moving step,"
            " the grandchild after its moving end."
            if to == "clamped"
            else "The child's first stage goes back to the unedited structure on the host"
            " (its leading edit): y is added at its fitted initial value (S row 1); its"
            " second stage is a SWITCH."
        ),
        "forced_isomer",
        scenarios,
        "forward",
        wrt=["k", "y"],
        run="grandchild" if to == "clamped" else "child",
    )


SCENARIO_LOWERING = [
    lambda: _sl_stages("values"),
    lambda: _sl_stages("forward"),
    lambda: _sl_stages("adjoint"),
    _sl_parameters,
    lambda: _sl_from("values"),
    lambda: _sl_from("forward"),
    _sl_pre,
    lambda: _sl_duration("forward"),
    lambda: _sl_duration("adjoint"),
    lambda: _sl_steps("forward"),
    lambda: _sl_steps("adjoint"),
    lambda: _sl_steady("values"),
    lambda: _sl_steady("forward"),
    lambda: _sl_moving("theta0"),
    lambda: _sl_moving("theta1"),
    lambda: _sl_from_moving("forward"),
    lambda: _sl_from_moving("adjoint"),
    lambda: _sl_from_edited("clamped"),
    lambda: _sl_from_edited("base"),
]


def main() -> None:
    """Write every vector into OUT_DIR."""
    default = Path(__file__).resolve().parents[3] / "misc/mxl-solvers/tests/conformance"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    out.mkdir(parents=True, exist_ok=True)
    for make in VECTORS:
        v = make()
        (out / f"{v['name']}.json").write_text(json.dumps(v, indent=1) + "\n")
    (out / "lowering").mkdir(exist_ok=True)
    for make in LOWERING:
        v = make()
        (out / "lowering" / f"{v['name']}.json").write_text(
            json.dumps(v, indent=1) + "\n"
        )
    (out / "adjoint").mkdir(exist_ok=True)
    for make in ADJOINTS:
        v = make()
        (out / "adjoint" / f"{v['name']}.json").write_text(
            json.dumps(v, indent=1) + "\n"
        )
    (out / "fit").mkdir(exist_ok=True)
    for make in FITS:
        v = make()
        (out / "fit" / f"{v['name']}.json").write_text(json.dumps(v, indent=1) + "\n")
    (out / "scenario_lowering").mkdir(exist_ok=True)
    for make in SCENARIO_LOWERING:
        v = make()
        (out / "scenario_lowering" / f"{v['name']}.json").write_text(
            json.dumps(v, indent=1) + "\n"
        )
    (out / "events").mkdir(exist_ok=True)
    events = event_vectors()
    for v in events:
        (out / "events" / f"{v['name']}.json").write_text(
            json.dumps(v, indent=1) + "\n"
        )
    print(  # noqa: T201
        f"wrote {len(VECTORS)} + {len(LOWERING)} + {len(ADJOINTS)} + {len(FITS)}"
        f" + {len(SCENARIO_LOWERING)} + {len(events)} vectors to {out}"
    )


if __name__ == "__main__":
    main()
