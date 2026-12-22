# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Event vectors of `op_tree_vectors.py`: op trees over models with events, closed forms.

Written to `tests/conformance/events/`. Unlike the other vectors, the C runner builds the
model from the `definition` alone (it interprets the expressions), so a vector can have any
model. Expressions: numbers, names, `time`, `+ - * /`, comparisons (1 or 0), `and`, `or`,
`min(a, b)`, `max(a, b)`.

An event of `definition.events` is the lowered form a host compiles: `trigger` (its sign
decides), `roots` (`kind`: `state`, `time` = affine in time, `step`), `condition` (boolean),
`direction`, `once`, `initial`, `persistent`, `values_at`, `priority` / `delay` (an
expression or null) and `assign`. `expected.codes` names the failure of a node.
"""

from __future__ import annotations

import math
from typing import Any

ALL_SOLVERS = [0, 1, 2, 3, 4, 5]


def _event(
    trigger: str,
    assign: dict[str, str],
    *,
    kind: str = "state",
    roots: list[tuple[str, str]] | None = None,
    condition: str | None = None,
    direction: str = "rising",
    once: bool = False,
    initial: bool = False,
    persistent: bool = True,
    values_at: str = "trigger",
    priority: str | None = None,
    delay: str | None = None,
) -> dict[str, Any]:
    default = f"({trigger}) < 0" if direction == "falling" else f"({trigger}) > 0"
    return {
        "trigger": trigger,
        "roots": [
            {"expr": e, "kind": k}
            for e, k in ([(trigger, kind)] if roots is None else roots)
        ],
        "condition": condition or default,
        "direction": direction,
        "once": once,
        "initial": initial,
        "persistent": persistent,
        "values_at": values_at,
        "priority": priority,
        "delay": delay,
        "assign": assign,
    }


def _run(t_end: float, grid: list[float]) -> dict[str, Any]:
    return {"op": "integrate", "t_end": t_end, "grid": grid}


def _set(
    params: dict[str, float] | None = None, variables: dict[str, float] | None = None
) -> dict[str, Any]:
    return {"op": "set", "params": params or {}, "variables": variables or {}}


RESTART: dict[str, Any] = {"op": "restart"}
EMIT: dict[str, Any] = {"op": "emit", "shift": None}

# expected rows: time, variables and, where events assign them, parameters
Row = tuple[float, dict[str, float]] | tuple[float, dict[str, float], dict[str, float]]


def _vector(  # noqa: PLR0917
    name: str,
    description: str,
    variables: dict[str, tuple[str, float]],
    parameters: dict[str, float],
    events: list[dict[str, Any]],
    ops: list[dict[str, Any]] | list[list[dict[str, Any]]],
    rows: list[Row] | list[list[Row]],
    *,
    end: tuple[dict[str, float], dict[str, float]] | None = None,
    code: str | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    solvers: list[int] | None = None,
) -> dict[str, Any]:
    """`ops`: one node's, or a chain of nodes (each the child of the one before)."""
    chain: list[Any] = ops if ops and isinstance(ops[0], list) else [ops]
    row_lists: list[Any] = rows if rows and isinstance(rows[0], list) else [rows]
    last = len(chain) - 1
    return {
        "name": name,
        "description": description,
        "definition": {
            "variables": {
                k: {"rhs": rhs, "initial": x0} for k, (rhs, x0) in variables.items()
            },
            "parameters": parameters,
            "events": events,
        },
        "solvers": solvers or ALL_SOLVERS,
        "solver_rtol": 1e-10,
        "solver_atol": 1e-12,
        "rtol": rtol,
        "atol": atol,
        "nodes": [
            {
                "parent": k - 1,
                "record": True,
                "checkpoint": k == last and end is not None,
                "ops": node,
            }
            for k, node in enumerate(chain)
        ],
        "expected": {
            "status": [
                "failed" if code and k == last else "ok" for k in range(last + 1)
            ],
            "codes": {str(last): code} if code else {},
            "rows": [
                {"node": k, "t": r[0], "x": r[1], **({"p": r[2]} if len(r) > 2 else {})}  # noqa: PLR2004
                for k, node_rows in enumerate(row_lists)
                for r in node_rows
            ],
            "checkpoints": [{"node": last, "x": end[0], "p": end[1]}] if end else [],
        },
    }


def _time_dose() -> dict[str, Any]:
    k, x0, d = 0.5, 2.0, 3.0

    def x(t: float) -> float:
        return x0 * math.exp(-k * t) + (d * math.exp(-k * (t - 1.5)) if t >= 1.5 else 0)  # noqa: PLR2004

    grid = [0.0, 1.0, 1.5, 2.0, 4.0]
    return _vector(
        "event_time_dose",
        "A dose at t = 1.5: a stop time. The row exactly on it is the state after it.",
        {"x": ("-k * x", x0)},
        {"k": k, "dose": d, "t_dose": 1.5},
        [_event("time - t_dose", {"x": "x + dose"}, kind="time")],
        [RESTART, _run(4.0, grid), EMIT],
        [(t, {"x": x(t)}) for t in grid],
    )


def _threshold() -> dict[str, Any]:
    k, x0, th = 1.0, 2.0, 0.5
    period = math.log(x0 / th) / k
    grid = [0.0, 1.0, 1.3, 1.5, 2.7, 2.9, 5.0]
    return _vector(
        "event_threshold_reset",
        "Decay reset to x0 whenever it falls to a threshold (a located root, repeated).",
        {"x": ("-k * x", x0)},
        {"k": k, "x0": x0, "th": th},
        [_event("x - th", {"x": "x0"}, direction="falling")],
        [RESTART, _run(5.0, grid), EMIT],
        [(t, {"x": x0 * math.exp(-k * (t % period))}) for t in grid],
    )


OSC = {
    "x": ("v", 0.0),
    "v": ("-x", 1.0),
    "up": ("0", 0.0),
    "down": ("0", 0.0),
    "any": ("0", 0.0),
}


def _directions() -> dict[str, Any]:
    # x = sin t crosses 0.5 upwards at pi/6 + 2 pi n, downwards at 5 pi/6 + 2 pi n
    grid = [0.0, 0.5, 1.0, 3.0, 7.0, 9.0, 12.0]

    def n(first: float, t: float) -> float:
        return float(math.floor((t - first) / (2 * math.pi)) + 1)

    rows: list[Row] = []
    for t in grid:
        up, down = n(math.pi / 6, t), n(5 * math.pi / 6, t)
        rows.append(
            (
                t,
                {
                    "x": math.sin(t),
                    "v": math.cos(t),
                    "up": up,
                    "down": down,
                    "any": up + down,
                },
            )
        )
    return _vector(
        "event_directions",
        "x = sin t through 0.5: rising, falling and both count their own crossings.",
        OSC,
        {"th": 0.5},
        [
            _event("x - th", {"up": "up + 1"}),
            _event("x - th", {"down": "down + 1"}, direction="falling"),
            _event("x - th", {"any": "any + 1"}, direction="both"),
        ],
        [RESTART, _run(12.0, grid), EMIT],
        rows,
    )


def _bounce(direction: str) -> dict[str, Any]:
    g, e, h = 10.0, 0.5, 5.0  # first impact at t = 1, speed 10
    grid = [0.0, 0.5, 1.0, 1.5, 2.25, 2.6]

    def state(t: float) -> dict[str, float]:
        if t < 1:
            return {"h": h - g / 2 * t**2, "v": -g * t, "n": 0.0}
        t, speed, n = t - 1, e * g, 1
        while t >= 2 * speed / g:
            t, speed, n = t - 2 * speed / g, speed * e, n + 1
        return {"h": speed * t - g / 2 * t**2, "v": speed - g * t, "n": float(n)}

    return _vector(
        f"event_bounce_{direction}",
        "A bouncing ball. The state after an impact sits on the root: it mustn't fire again"
        " there, whatever the direction.",
        {"h": ("v", h), "v": ("-g", 0.0), "n": ("0", 0.0)},
        {"g": g, "e": e},
        [_event("h", {"v": "-e * v", "n": "n + 1"}, direction=direction)],
        [RESTART, _run(2.6, grid), EMIT],
        [(t, state(t)) for t in grid],
        atol=1e-6,
    )


def _tie(name: str, gap: float, kind: str, *, together: bool) -> dict[str, Any]:
    # A doubles x at 1, B adds 1 at 1 + gap; B has the higher priority
    x = (1.0 + 1.0) * 2.0 if together else 1.0 * 2.0 + 1.0
    s = "time" if kind == "time" else "s"
    return _vector(
        name,
        f"Two {kind} events {gap:g} apart: "
        + (
            "within the window, so simultaneous, and the higher priority runs first."
            if together
            else "further apart than the window, so in the order of time."
        ),
        {"x": ("0", 1.0), "s": ("1", 0.0)},
        {"at": 1.0, "gap": gap},
        [
            _event(
                f"{s} - at",
                {"x": "2 * x"},
                kind=kind,
                values_at="execution",
                priority="1",
            ),
            _event(
                f"{s} - (at + gap)",
                {"x": "x + 1"},
                kind=kind,
                values_at="execution",
                priority="2",
            ),
        ],
        [RESTART, _run(2.0, [0.5, 1.5, 2.0]), EMIT],
        [(0.5, {"x": 1.0}), (1.5, {"x": x}), (2.0, {"x": x})],
    )


def _values_at() -> dict[str, Any]:
    # at t = 1: x = 10 first, then y and z take 2 x
    return _vector(
        "event_values_at",
        "Three events at one instant: `trigger` reads the state before the instant,"
        " `execution` what the higher priority left. No priority runs last, ties in"
        " declaration order.",
        {"x": ("0", 1.0), "y": ("0", 0.0), "z": ("0", 0.0), "last": ("0", 0.0)},
        {},
        [
            _event("time - 1", {"last": "x + y"}, kind="time", values_at="execution"),
            _event("time - 1", {"y": "2 * x"}, kind="time", priority="1"),
            _event(
                "time - 1",
                {"z": "2 * x"},
                kind="time",
                priority="1",
                values_at="execution",
            ),
            _event("time - 1", {"x": "10"}, kind="time", priority="5"),
        ],
        [RESTART, _run(2.0, [2.0]), EMIT],
        [(2.0, {"x": 10.0, "y": 2.0, "z": 20.0, "last": 12.0})],
    )


def _chain() -> dict[str, Any]:
    return _vector(
        "event_chain",
        "An assignment turns another event's condition true: it fires at the same instant,"
        " and sets off a third.",
        {"x": ("0", 0.0), "y": ("0", 0.0), "z": ("0", 0.0)},
        {},
        [
            _event("y - 1", {"z": "y + 5"}),
            _event("time - 1", {"x": "2"}, kind="time"),
            _event("x - 1", {"y": "x + 1"}),
        ],
        [RESTART, _run(2.0, [0.5, 1.0, 2.0]), EMIT],
        [
            (0.5, {"x": 0.0, "y": 0.0, "z": 0.0}),
            (1.0, {"x": 2.0, "y": 3.0, "z": 8.0}),
            (2.0, {"x": 2.0, "y": 3.0, "z": 8.0}),
        ],
    )


def _once_two_stages() -> dict[str, Any]:
    # x = s mod 1 restarts at 1, 2 ..; `once` counts the first one of every run
    ev = [
        _event("x - 1", {"x": "0", "n": "n + 1"}),
        _event("x - 1", {"m": "m + 1", "k": "k + 1"}, once=True),
    ]
    ops = [RESTART, _run(2.5, [2.5]), EMIT]
    return _vector(
        "event_runs_start_fresh",
        "Two stages and a `from` child: each run fires its `once` event again and starts"
        " with the parameter value the events changed set back. Variables carry on.",
        {"x": ("1", 0.0), "n": ("0", 0.0), "m": ("0", 0.0)},
        {"k": 1.0},
        ev,
        [ops + ops, ops],
        [
            [
                (2.5, {"x": 0.5, "n": 2.0, "m": 1.0}, {"k": 2.0}),
                (5.0, {"x": 0.0, "n": 5.0, "m": 2.0}, {"k": 2.0}),
            ],
            [(7.5, {"x": 0.5, "n": 7.0, "m": 3.0}, {"k": 2.0})],
        ],
        end=({"x": 0.5, "n": 7.0, "m": 3.0}, {"k": 1.0}),
    )


def _delay(values_at: str) -> dict[str, Any]:
    # x = t; triggered at 1, executed at 1.5
    y = 1.0 if values_at == "trigger" else 1.5
    return _vector(
        f"event_delay_values_at_{values_at}",
        "A delayed execution whose value is the state at the trigger / at the execution;"
        " it stays pending over the end of the step it was triggered in.",
        {"x": ("1", 0.0), "y": ("0", 0.0)},
        {"d": 0.5},
        [_event("x - 1", {"y": "x"}, delay="d * x", values_at=values_at)],
        [RESTART, _run(1.2, [1.0, 1.2]), _run(2.0, [1.4, 1.5, 2.0]), EMIT],
        [
            (1.0, {"x": 1.0, "y": 0.0}),
            (1.2, {"x": 1.2, "y": 0.0}),
            (1.4, {"x": 1.4, "y": 0.0}),
            (1.5, {"x": 1.5, "y": y}),
            (2.0, {"x": 2.0, "y": y}),
        ],
    )


def _delay_persistence() -> dict[str, Any]:
    # sin t > 0.5 from pi/6 for 2.09: a delay of 1 executes, one of 3 is cancelled
    grid = [1.0, 2.0, 4.0]
    return _vector(
        "event_delay_persistence",
        "A pending execution of a non-persistent event is cancelled when its trigger falls"
        " again (a located root); a shorter delay and a persistent event aren't.",
        {
            "x": ("v", 0.0),
            "v": ("-x", 1.0),
            "a": ("0", 0.0),
            "b": ("0", 0.0),
            "c": ("0", 0.0),
        },
        {"th": 0.5},
        [
            _event("x - th", {"a": "1"}, persistent=False, delay="1"),
            _event("x - th", {"b": "1"}, persistent=False, delay="3"),
            _event("x - th", {"c": "1"}, delay="3"),
        ],
        [RESTART, _run(4.0, grid), EMIT],
        [
            (
                t,
                {
                    "x": math.sin(t),
                    "v": math.cos(t),
                    "a": float(t > math.pi / 6 + 1),
                    "b": 0.0,
                    "c": float(t > math.pi / 6 + 3),
                },
            )
            for t in grid
        ],
    )


def _queue_persistence() -> dict[str, Any]:
    return _vector(
        "event_queue_persistence",
        "At one instant the higher priority turns the conditions of two queued events false:"
        " only the persistent one still runs.",
        {"x": ("1", 0.0), "a": ("0", 0.0), "b": ("0", 0.0)},
        {},
        [
            _event("x - 1", {"a": "1"}, persistent=False, priority="1"),
            _event("x - 1", {"b": "1"}, priority="1"),
            _event("x - 1", {"x": "-5"}, priority="2"),
        ],
        [RESTART, _run(2.0, [0.5, 2.0]), EMIT],
        [(0.5, {"x": 0.5, "a": 0.0, "b": 0.0}), (2.0, {"x": -4.0, "a": 0.0, "b": 1.0})],
    )


def _queue_persistence_time() -> dict[str, Any]:
    return _vector(
        "event_queue_persistence_time",
        "The same at an exact time stop, where the strict `time > 1` isn't true yet.",
        {"x": ("0", 0.0), "a": ("0", 0.0), "b": ("0", 0.0)},
        {},
        [
            _event(
                "min(time - 1, 5 - x)",
                {"a": "1"},
                roots=[("time - 1", "time"), ("5 - x", "state")],
                condition="time > 1 and x < 5",
                persistent=False,
                priority="1",
            ),
            _event("time - 1", {"b": "1"}, kind="time", persistent=False, priority="1"),
            _event("time - 1", {"x": "10"}, kind="time", priority="2"),
        ],
        [RESTART, _run(2.0, [2.0]), EMIT],
        [(2.0, {"x": 10.0, "a": 0.0, "b": 1.0})],
    )


def _queue_guard() -> dict[str, Any]:
    return _vector(
        "event_queue_guard",
        "The condition has a guard its trigger doesn't have: an execution at the same exact"
        " time stop that turns the guard false drops the queued event.",
        {"x": ("0", 4.5), "a": ("0", 0.0), "b": ("0", 0.0)},
        {},
        [
            _event(
                "time - 1",
                {"a": "1"},
                kind="time",
                condition="time >= 1 and x > 4",
                persistent=False,
                priority="1",
            ),
            _event("time - 1", {"b": "1"}, kind="time", persistent=False, priority="1"),
            _event("time - 1", {"x": "0"}, kind="time", priority="2"),
        ],
        [RESTART, _run(2.0, [2.0]), EMIT],
        [(2.0, {"x": 0.0, "a": 0.0, "b": 1.0})],
    )


def _early(at: str) -> dict[str, Any]:
    # x = t up to 1, then 1e-3 (t - 1) slower; B's threshold is 2e-11 above A's
    if at == "tie":
        text = "Two events within the window, the first slows x down so that the second's own"
        ops = [RESTART, _run(2.0, [2.0]), EMIT]
        rows: list[Row] = [(2.0, {"x": 1.001, "n": 1.0})]
    else:
        text = "A step ends a hair before the crossing: the event fires in it, and its"
        end = 1.0 - 2e-11
        ops = [
            RESTART,
            _run(end, [end]),
            _run(2.0, [2.0]),
            _set(params={"th": 0.5}),
            _run(3.0, [3.0]),
            _set(variables={"x": 0.0}, params={"k": 1.0}),
            _run(4.0, [4.0]),
            EMIT,
        ]
        rows = [
            (end, {"x": 1.0, "n": 1.0}),
            (2.0, {"x": 1.001, "n": 1.0}),
            (3.0, {"x": 1.002, "n": 1.0}),
            # x restarts from 0 at rate 1: a new crossing of 0.5, which sets k to 1e-3
            (4.0, {"x": 0.5005, "n": 2.0}),
        ]
    events = [_event("x - (th + gap)", {"n": "n + 1", "k": "0.001"})]
    if at == "tie":
        events.append(_event("x - th", {"k": "0.001"}))
    return _vector(
        f"event_fires_early_{at}",
        f"{text} crossing comes much later than the window. It is the same firing.",
        {"x": ("k", 0.0), "n": ("0", 0.0)},
        {"k": 1.0, "th": 1.0, "gap": 2e-11 if at == "tie" else 0.0},
        events,
        ops,
        rows,
    )


def _no_roots() -> dict[str, Any]:
    return _vector(
        "event_without_roots",
        "An event that only fires at the initial time has no root to follow.",
        {"x": ("1", 0.0)},
        {},
        [_event("1", {"x": "5"}, roots=[], initial=True)],
        [RESTART, _run(1.0, [0.0, 1.0]), EMIT],
        [(0.0, {"x": 5.0}), (1.0, {"x": 6.0})],
    )


def _initial_time() -> dict[str, Any]:
    return _vector(
        "event_initial_time",
        "Conditions true at the start: only the `initial` event fires, and not again in the"
        " next step. `time > 0` doesn't hold at 0, and a trigger that starts at 0 and rises"
        " doesn't cross.",
        {
            "x": ("0", 2.0),
            "a": ("0", 0.0),
            "b": ("0", 0.0),
            "c": ("0", 0.0),
            "d": ("0", 0.0),
        },
        {},
        [
            _event("x - 1", {"a": "a + 1"}, initial=True),
            _event("x - 1", {"b": "b + 1"}),
            _event(
                "time", {"c": "c + 1"}, kind="time", condition="time > 0", initial=True
            ),
            _event(
                "time", {"d": "d + 1"}, kind="time", condition="time >= 0", initial=True
            ),
        ],
        [RESTART, _run(1.0, [0.0, 1.0]), _run(2.0, [2.0]), EMIT],
        [
            (t, {"x": 2.0, "a": 1.0, "b": 0.0, "c": 0.0, "d": 1.0})
            for t in (0.0, 1.0, 2.0)
        ],
    )


def _op_end(kind: str) -> dict[str, Any]:
    s = "time" if kind == "time" else "s"
    ops = [
        RESTART,
        _run(1.0, [0.5, 1.0]),
        _run(1.0, [1.0]),
        _run(2.0, [1.0, 1.5, 2.0]),
        EMIT,
    ]
    return _vector(
        f"event_on_op_end_{kind}",
        "An event exactly on a step's end fires in that step, once: its last row, a"
        " zero-length step and the next one have the state after it.",
        {"x": ("0", 0.0), "s": ("1", 0.0)},
        {},
        [_event(f"{s} - 1", {"x": "x + 1"}, kind=kind)],
        ops,
        [
            (0.5, {"x": 0.0}),
            (1.0, {"x": 1.0}),
            (1.0, {"x": 1.0}),
            (1.0, {"x": 1.0}),
            (1.5, {"x": 1.0}),
            (2.0, {"x": 1.0}),
        ],
    )


def _set_across() -> dict[str, Any]:
    ops = [
        _set(params={"th": 1.0}),
        RESTART,
        _run(1.0, [0.0, 1.0]),
        _set(params={"th": 5.0}),
        _run(2.0, [2.0]),
        _set(params={"th": 1.0}),
        _run(2.0, [2.0]),
        _set(variables={"x": 0.0}),
        _run(3.0, [3.0]),
        _set(variables={"x": 4.0}),
        _run(4.0, [4.0]),
        EMIT,
    ]
    return _vector(
        "event_set_across_threshold",
        "A run doesn't fire for a condition that is true at its start. A SET of a parameter"
        " or a variable inside the run that turns it true does, at the next step's start"
        " (a zero-length one too).",
        {"x": ("0", 2.0), "n": ("0", 0.0)},
        {"th": 1.0},
        [_event("x - th", {"n": "n + 1"})],
        ops,
        [
            (0.0, {"x": 2.0, "n": 0.0}),
            (1.0, {"x": 2.0, "n": 0.0}),
            (2.0, {"x": 2.0, "n": 0.0}),
            (2.0, {"x": 2.0, "n": 1.0}),
            (3.0, {"x": 0.0, "n": 1.0}),
            (4.0, {"x": 4.0, "n": 2.0}),
        ],
    )


def _parameter() -> dict[str, Any]:
    ops = [
        RESTART,
        _run(2.0, [0.5, 1.0, 2.0]),
        _run(3.0, [3.0]),
        _set(params={"k": 10.0}),
        _run(4.0, [4.0]),
        EMIT,
    ]
    return _vector(
        "event_parameter_assignment",
        "An event sets a rate constant: rows before it have the old value, the next step"
        " keeps the new one until a SET of the parameter wins. After the run the parameter"
        " is what the SETs gave it.",
        {"x": ("k", 0.0)},
        {"k": 1.0},
        [_event("time - 1", {"k": "k + 2"}, kind="time")],
        ops,
        [
            (0.5, {"x": 0.5}, {"k": 1.0}),
            (1.0, {"x": 1.0}, {"k": 3.0}),
            (2.0, {"x": 4.0}, {"k": 3.0}),
            (3.0, {"x": 7.0}, {"k": 3.0}),
            (4.0, {"x": 17.0}, {"k": 10.0}),
        ],
        end=({"x": 17.0}, {"k": 10.0}),
    )


def _pre_run() -> dict[str, Any]:
    ops = [
        {"op": "push"},
        _set(params={"k": 2.0}),
        RESTART,
        _run(2.0, []),
        {"op": "discard"},
        {"op": "pop"},
        RESTART,
        _run(2.0, [0.5, 2.0]),
        EMIT,
    ]
    return _vector(
        "event_pre_run",
        "A `pre` run in which the event changes k; the run after it has the k from before.",
        {"x": ("k", 0.0)},
        {"k": 1.0},
        [_event("time - 1", {"k": "3 * k"}, kind="time")],
        ops,
        [(0.5, {"x": 8.5}, {"k": 1.0}), (2.0, {"x": 12.0}, {"k": 3.0})],
    )


def _periodic() -> dict[str, Any]:
    k, d = 1.0, 1.0
    grid = [0.5, 1.0, 2.5, 3.0, 6.9]
    return _vector(
        "event_periodic_dose",
        "A dose that sets its own next time: the root affine in time is solved again after"
        " every execution.",
        {"x": ("-k * x", 0.0)},
        {"k": k, "dose": d, "next": 1.0},
        [_event("time - next", {"x": "x + dose", "next": "next + 2"}, kind="time")],
        [RESTART, _run(6.9, grid), EMIT],
        [
            (
                t,
                {"x": sum(d * math.exp(-k * (t - s)) for s in (1, 3, 5) if s <= t)},
                {"next": 1.0 + 2 * sum(s <= t for s in (1, 3, 5))},
            )
            for t in grid
        ],
    )


def _composite() -> dict[str, Any]:
    # x = t: `time >= 1 and x >= 1.5` turns true at 1.5, `or` at 1; false again never
    both = [("time - 1", "time"), ("x - 1.5", "state")]
    return _vector(
        "event_composite_trigger",
        "min / max of relations: every relation has a root, the whole trigger decides. A"
        " trigger that is a step function is bisected.",
        {"x": ("1", 0.0), "a": ("0", 0.0), "o": ("0", 0.0), "s": ("0", 0.0)},
        {},
        [
            _event("min(time - 1, x - 1.5)", {"a": "a + x"}, roots=both),
            _event("max(time - 1, x - 1.5)", {"o": "o + x"}, roots=both),
            _event("2 * (x * x >= 1.44) - 1", {"s": "s + x"}, kind="step"),
        ],
        [RESTART, _run(2.0, [0.9, 1.1, 1.3, 1.6, 2.0]), EMIT],
        [
            (
                t,
                {
                    "x": t,
                    "a": 1.5 if t >= 1.5 else 0.0,  # noqa: PLR2004
                    "o": float(t >= 1),
                    "s": 1.2 if t >= 1.2 else 0.0,  # noqa: PLR2004
                },
            )
            for t in (0.9, 1.1, 1.3, 1.6, 2.0)
        ],
    )


def _short_step() -> dict[str, Any]:
    t = 100.0 + 1e-9
    return _vector(
        "event_short_step",
        "A step shorter than the window is still integrated.",
        {"x": ("k", 0.0)},
        {"k": 0.0},
        [_event("x - 1000", {"x": "0"})],
        [RESTART, _run(100.0, [100.0]), _set(params={"k": 1e9}), _run(t, [t]), EMIT],
        [(100.0, {"x": 0.0}), (t, {"x": 1e9 * (t - 100.0)})],
        rtol=1e-4,
    )


def _fast_transient() -> dict[str, Any]:
    return _vector(
        "event_fast_transient",
        "After a jump y relaxes at rate 1e6 towards x, never below it: the trigger y < -1"
        " mustn't fire from the slope at the restart.",
        {"x": ("0", 1.0), "y": ("-r * (y - x)", 1.0), "n": ("0", 0.0)},
        {"r": 1e6},
        [
            _event("time - 1", {"y": "100"}, kind="time"),
            _event("y + 1", {"n": "n + 1"}, direction="falling"),
        ],
        [RESTART, _run(2.0, [1.0, 2.0]), EMIT],
        [
            (1.0, {"x": 1.0, "y": 100.0, "n": 0.0}),
            (2.0, {"x": 1.0, "y": 1.0, "n": 0.0}),
        ],
        solvers=[0, 3, 4],
    )


def _steady(name: str, criterion: str) -> dict[str, Any]:
    # x -> a / k = 2, but passes 1 on the way, which sets a to 6
    op = {
        "op": "steady",
        "criterion": criterion,
        "rel_norm": False,
        "sens": "ift",
        "rows": 1,
        "tol": 1e-8,
        "t_max": 100.0,
    }
    return _vector(
        name,
        "An event on the way to the steady state changes a parameter; the time course after"
        " it, on the unmoved clock, keeps it.",
        {"x": ("a - k * x", 0.0)},
        {"a": 2.0, "k": 1.0},
        [_event("x - 1", {"a": "6"}, once=True)],
        [RESTART, op, _run(1.0, [1.0]), EMIT],
        [(0.0, {"x": 6.0}, {"a": 6.0}), (1.0, {"x": 6.0}, {"a": 6.0})],
        end=({"x": 6.0}, {"a": 2.0}),
    )


def _failure(  # noqa: PLR0917
    name: str,
    code: str,
    description: str,
    events: list[dict[str, Any]],
    variables: dict[str, tuple[str, float]],
    parameters: dict[str, float] | None = None,
    op: dict[str, Any] | None = None,
    solvers: list[int] | None = None,
) -> dict[str, Any]:
    return _vector(
        name,
        description,
        variables,
        parameters or {},
        events,
        [RESTART, op or _run(2.0, [2.0]), EMIT],
        [],
        code=code,
        solvers=solvers,
    )


STEADY = {
    "op": "steady",
    "criterion": "windows",
    "rel_norm": False,
    "sens": "ift",
    "rows": 1,
    "tol": 1e-8,
    "t_max": 10.0,
}


def event_vectors() -> list[dict[str, Any]]:
    """Every event vector."""
    x = {"x": ("0", 0.0)}
    return [
        _time_dose(),
        _threshold(),
        _directions(),
        _bounce("falling"),
        _bounce("both"),
        _tie("event_tie_priority", 0.0, "time", together=True),
        _tie("event_tie_priority_state", 0.0, "state", together=True),
        _tie("event_near_tie_inside", 2e-11, "time", together=True),
        _tie("event_near_tie_inside_state", 2e-11, "state", together=True),
        _tie("event_near_tie_outside", 1e-6, "time", together=False),
        _tie("event_near_tie_outside_state", 1e-6, "state", together=False),
        _values_at(),
        _chain(),
        _once_two_stages(),
        _delay("trigger"),
        _delay("execution"),
        _delay_persistence(),
        _queue_persistence(),
        _queue_persistence_time(),
        _queue_guard(),
        _early("tie"),
        _early("op_end"),
        _no_roots(),
        _initial_time(),
        _op_end("time"),
        _op_end("state"),
        _set_across(),
        _parameter(),
        _pre_run(),
        _periodic(),
        _composite(),
        _short_step(),
        _fast_transient(),
        _steady("event_steady_windows", "windows"),
        _steady("event_steady_rhs", "rhs"),
        _failure(
            "event_cascade",
            "cascade",
            "Two events that set each other off at one instant without end.",
            [
                _event("time - 1", {"x": "1"}, kind="time"),
                _event("x - 0.5", {"x": "-1"}),
                _event("-0.5 - x", {"x": "1"}),
            ],
            x,
        ),
        _failure(
            "event_limit",
            "limit",
            "An event every 1e-5: more than 100 000 in one integration.",
            [_event("time - next", {"next": "next + 0.00001"}, kind="time")],
            x,
            {"next": 0.00001},
            solvers=[2],
        ),
        _failure(
            "event_negative_delay",
            "value",
            "A delay below 0 at the trigger.",
            [_event("time - 1", {"x": "1"}, kind="time", delay="x - 1")],
            x,
        ),
        _failure(
            "event_value_not_finite",
            "value",
            "An assigned value that isn't finite.",
            [_event("time - 1", {"x": "1 / x"}, kind="time")],
            x,
        ),
        _failure(
            "event_steady_periodic",
            "not_converged",
            "An event that keeps resetting x: no steady state.",
            [_event("x - 1.75", {"x": "0"})],
            {"x": ("2 - x", 0.0)},
            op=STEADY,
            solvers=[2],
        ),
        _failure(
            "event_steady_period_divides_window",
            "not_converged",
            "A dose every 1: the state is the same at every window's end, but not steady.",
            [_event("time - next", {"x": "x + 1", "next": "next + 1"}, kind="time")],
            {"x": ("-x", 0.0)},
            {"next": 0.5},
            op=STEADY,
            solvers=[2],
        ),
        _failure(
            "event_steady_delayed",
            "unsupported",
            "Delayed events aren't supported on the way to a steady state.",
            [_event("x - 1", {"x": "0"}, delay="1")],
            {"x": ("2 - x", 0.0)},
            op=STEADY,
        ),
    ]
