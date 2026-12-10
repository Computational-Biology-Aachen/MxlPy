# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Generate the op-tree conformance vectors (MxlPy #296).

Writes JSON files into mxl-solvers `tests/conformance/` (default: the sibling checkout in
the 0-admin meta-repo). Each vector names a C-defined test model
(`tests/conformance/models.c`), carries its `definition` so every host can build the same
model, an op tree in readable ops, the root states and the expected rows / checkpoints /
node statuses with its own tolerance `|a - b| <= rtol * |b| + atol`.

Expected values are closed forms here. The C executor (mxl-solvers, mxlpy-native), the
Python executor (MxlPy) and mxlweb-core (wasm and per-op) all run them.

    uv run python scripts/op_tree_vectors.py [OUT_DIR]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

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
    "growth": {
        "variables": {"x": {"rhs": "r", "initial": 0.0}},
        "parameters": {"r": 1.0},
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
        "expected": expected,
    }


def _node(
    parent: int,
    ops: list[dict[str, Any]],
    *,
    record: bool = True,
    checkpoint: bool = False,
) -> dict[str, Any]:
    return {"parent": parent, "record": record, "checkpoint": checkpoint, "ops": ops}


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
]


def main() -> None:
    """Write every vector into OUT_DIR."""
    default = Path(__file__).resolve().parents[3] / "misc/mxl-solvers/tests/conformance"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    out.mkdir(parents=True, exist_ok=True)
    for make in VECTORS:
        v = make()
        (out / f"{v['name']}.json").write_text(json.dumps(v, indent=1) + "\n")
    print(f"wrote {len(VECTORS)} vectors to {out}")  # noqa: T201


if __name__ == "__main__":
    main()
