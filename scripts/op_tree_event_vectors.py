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

A vector with `wrt` (parameters, and variables for their initial values) has sensitivities:
every parameter is a direction, `S` / `P` of a row are d(variable) / d(parameter in force) by
name, and an integrate op's `tau` is as in the other vectors.
"""

from __future__ import annotations

import cmath
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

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


H = 1e-30  # complex step

Theta = dict[str, complex]
# values at t: variables and the parameters events assign
State = tuple[dict[str, complex], dict[str, complex]]


def _forward(  # noqa: PLR0917
    name: str,
    description: str,
    variables: dict[str, tuple[str, float]],
    parameters: dict[str, float],
    events: list[dict[str, Any]],
    ops: list[dict[str, Any]],
    times: list[float],
    solution: Callable[[float, Theta], State],
    *,
    wrt: list[str] | None = None,
    link: list[list[float]] | None = None,
    code: str | None = None,
    solvers: list[int] | None = None,
) -> dict[str, Any]:
    """`solution(t, theta)`: the closed form, analytic in theta (the variables' are initial values)."""
    names = [*parameters, *variables] if wrt is None else wrt
    at: Theta = {k: complex(v) for k, v in parameters.items()} | {
        k: complex(x0) for k, (_, x0) in variables.items()
    }
    rows: list[Row] = []
    derivatives = []
    for t in times:
        x, p = solution(t, at)
        rows.append(
            (t, {k: v.real for k, v in x.items()}, {k: v.real for k, v in p.items()})
        )
        d_x, d_p = {}, {}
        for q in names:
            x, p = solution(t, at | {q: at[q] + H * 1j})
            d_x[q] = {k: complex(v).imag / H for k, v in x.items()}
            d_p[q] = {k: complex(v).imag / H for k, v in p.items()}
        derivatives.append((d_x, d_p))
    v = _vector(
        name,
        description,
        variables,
        parameters,
        events,
        ops,
        rows,
        code=code,
        solvers=solvers,
        atol=1e-7,
    )
    v["wrt"] = names
    if link:
        v["definition"]["link"] = link
    for row, (d_x, d_p) in zip(v["expected"]["rows"], derivatives, strict=True):
        row["S"], row["P"] = d_x, d_p
    return v


def _moving(op: dict[str, Any], **tau: dict[str, float]) -> dict[str, Any]:
    return op | {"tau": {"start": {}, "end": {}, "offset": {}} | tau}


def _forward_dose() -> dict[str, Any]:
    def solution(t: float, q: Theta) -> State:
        x = q["x"] * cmath.exp(-q["k"] * t)
        if t >= 1.5:  # noqa: PLR2004
            x += q["dose"] * cmath.exp(-q["k"] * (t - q["t_dose"]))
        return {"x": x}, {}

    grid = [1.0, 1.5, 2.0, 4.0]
    return _forward(
        "event_forward_dose",
        "A dose at a fitted time. The row on it is the derivative from the right.",
        {"x": ("-k * x", 2.0)},
        {"k": 0.5, "dose": 3.0, "t_dose": 1.5},
        [_event("time - t_dose", {"x": "x + dose"}, kind="time")],
        [RESTART, _run(4.0, grid), EMIT],
        grid,
        solution,
    )


def _forward_threshold() -> dict[str, Any]:
    def solution(t: float, q: Theta) -> State:
        x0, last = q["x"], 0j
        while True:
            hit = last + cmath.log(x0 / q["th"]) / q["k"]
            if hit.real > t:
                return {"x": x0 * cmath.exp(-q["k"] * (t - last))}, {}
            x0, last = q["reset"], hit

    grid = [1.0, 1.5, 2.7, 5.0]
    return _forward(
        "event_forward_threshold",
        "Decay reset whenever it falls to a fitted threshold: every event moves the next.",
        {"x": ("-k * x", 3.0)},
        {"k": 1.0, "reset": 2.0, "th": 0.5},
        [_event("x - th", {"x": "reset"}, direction="falling")],
        [RESTART, _run(5.0, grid), EMIT],
        grid,
        solution,
    )


def _forward_parameter() -> dict[str, Any]:
    # x = a t up to th; then a = b x + time
    def solution(t: float, q: Theta) -> State:
        at = (q["th"] - q["x"]) / q["a"]
        if t < at.real:
            return {"x": q["x"] + q["a"] * t}, {"a": q["a"]}
        a = q["b"] * q["th"] + at
        return {"x": q["th"] + a * (t - at)}, {"a": a}

    grid = [0.5, 1.5, 3.0]
    return _forward(
        "event_forward_parameter",
        "An event sets a fitted parameter from the state and the time: its row changes, the"
        " fitted value only counts before.",
        {"x": ("a", 0.5)},
        {"a": 2.0, "b": 1.5, "th": 2.5},
        [_event("x - th", {"a": "b * x + time"}, once=True)],
        [RESTART, _run(3.0, grid), EMIT],
        grid,
        solution,
    )


def _forward_delay(values_at: str) -> dict[str, Any]:
    # x = a t triggers at x = th; y = c x + time (y' = r), after d x + 0.1 time
    def solution(t: float, q: Theta) -> State:
        trigger = q["th"] / q["a"]
        done = trigger + q["d"] * q["th"] + 0.1 * trigger
        x = q["a"] * t
        if t < done.real:
            return {"x": x, "y": q["y"] + q["r"] * t}, {}
        s = trigger if values_at == "trigger" else done
        return {"x": x, "y": q["c"] * q["a"] * s + s + q["r"] * (t - done)}, {}

    grid = [0.5, 1.2, 2.0, 3.0]
    return _forward(
        f"event_forward_delay_{values_at}",
        f"A fitted delay that reads the state and time; the value is that of the {values_at}.",
        {"x": ("a", 0.0), "y": ("r", 1.0)},
        {"a": 2.0, "r": 0.5, "th": 2.0, "d": 0.4, "c": 1.5},
        [
            _event(
                "x - th",
                {"y": "c * x + time"},
                delay="d * x + 0.1 * time",
                values_at=values_at,
            )
        ],
        [RESTART, _run(3.0, grid), EMIT],
        grid,
        solution,
        wrt=["a", "r", "th", "d", "c", "y"],
    )


def _forward_chain() -> dict[str, Any]:
    # at the fitted time x = 2 b sets off y = x + z, z = r t
    def solution(t: float, q: Theta) -> State:
        z = q["r"] * t
        if t < 1:
            return {"x": q["x"], "y": q["y"], "z": z}, {}
        x = 2 * q["b"]
        return {"x": x, "y": x + q["r"] * q["at"], "z": z}, {}

    grid = [0.5, 2.0]
    return _forward(
        "event_forward_chain",
        "An event set off by another one happens when that one does.",
        {"x": ("0", 0.0), "y": ("0", 0.0), "z": ("r", 0.0)},
        {"at": 1.0, "b": 3.0, "r": 0.7},
        [
            _event("x - 1", {"y": "x + z"}, values_at="execution"),
            _event("time - at", {"x": "2 * b"}, kind="time"),
        ],
        [RESTART, _run(2.0, grid), EMIT],
        grid,
        solution,
        wrt=["at", "b", "r", "x"],
    )


def _forward_tie() -> dict[str, Any]:
    # y' = x; x + d1 at t1 and y + d2 at t2, both 1
    def solution(t: float, q: Theta) -> State:
        k = q["k"]
        x = q["x"] * cmath.exp(-k * t)
        y = q["y"] + q["x"] / k * (1 - cmath.exp(-k * t))
        if t >= 1:
            e = cmath.exp(-k * (t - q["t1"]))
            x += q["d1"] * e
            y += q["d2"] + q["d1"] / k * (1 - e)
        return {"x": x, "y": y}, {}

    grid = [0.5, 1.5, 3.0]
    return _forward(
        "event_forward_independent_tie",
        "Two doses at equal fitted times into different variables: each moves with its own.",
        {"x": ("-k * x", 1.0), "y": ("x", 0.0)},
        {"k": 0.8, "t1": 1.0, "t2": 1.0, "d1": 2.0, "d2": 5.0},
        [
            _event("time - t1", {"x": "x + d1"}, kind="time"),
            _event("time - t2", {"y": "y + d2"}, kind="time"),
        ],
        [RESTART, _run(3.0, grid), EMIT],
        grid,
        solution,
    )


def _forward_end() -> dict[str, Any]:
    def solution(t: float, q: Theta) -> State:
        def first(t: complex) -> complex:
            x = q["x"] * cmath.exp(-q["k"] * t)
            if t.real >= 1:
                x += q["dose"] * cmath.exp(-q["k"] * (t - q["at"]))
            return x

        if t <= 2:  # noqa: PLR2004
            return {"x": first(t)}, {}
        return {"x": first(q["end"]) * cmath.exp(-3.0 * (t - q["end"]))}, {}

    return _forward(
        "event_forward_moving_end",
        "A dose, then a step whose fitted end changes the rate.",
        {"x": ("-k * x", 2.0)},
        {"k": 0.5, "dose": 3.0, "at": 1.0, "end": 2.0},
        [_event("time - at", {"x": "x + dose"}, kind="time")],
        [
            RESTART,
            _moving(_run(2.0, [0.5, 1.5]), end={"end": 1.0}),
            _set(params={"k": 3.0}),
            _moving(_run(3.0, [2.5, 3.0]), start={"end": 1.0}),
            EMIT,
        ],
        [0.5, 1.5, 2.5, 3.0],
        solution,
    )


def _forward_start() -> dict[str, Any]:
    # x = a t; at the fitted end th falls below x: y = x, y' = -y
    def solution(t: float, q: Theta) -> State:
        x = q["a"] * t
        if t <= 1:
            return {"x": x, "y": q["y"] * cmath.exp(-t)}, {}
        return {"x": x, "y": q["a"] * q["end"] * cmath.exp(-(t - q["end"]))}, {}

    return _forward(
        "event_forward_moving_start",
        "An event the next step's values fire moves with the step's fitted start.",
        {"x": ("a", 0.0), "y": ("-y", 0.5)},
        {"a": 2.0, "th": 9.0, "end": 1.0},
        [_event("x - th", {"y": "x"})],
        [
            RESTART,
            _moving(_run(1.0, [0.5]), end={"end": 1.0}),
            _set(params={"th": 1.0}),
            _moving(_run(3.0, [1.5, 3.0]), start={"end": 1.0}),
            EMIT,
        ],
        [0.5, 1.5, 3.0],
        solution,
        wrt=["a", "th", "end", "y"],
    )


def _forward_steady(name: str, criterion: str, sens: str) -> dict[str, Any]:
    # x <-> y; a dose adds to the total on the way
    def solution(t: float, q: Theta) -> State:  # noqa: ARG001
        total = q["x"] + q["y"] + q["dose"]
        kf, kr = 2 * q["kr"], q["kr"]
        return {
            "x": total * kr / (kf + kr),
            "y": total * kf / (kf + kr),
        }, {"kf": kf}

    op = STEADY | {"criterion": criterion, "sens": sens, "t_max": 1000.0}
    return _forward(
        name,
        "An event on the way to a steady state changes the conserved total and a parameter.",
        {"x": ("kr * y - kf * x", 3.0), "y": ("kf * x - kr * y", 0.5)},
        {"kf": 1.0, "kr": 0.5, "dose": 2.0, "th": 2.0},
        [
            _event(
                "x - th",
                {"x": "x + dose", "kf": "2 * kr"},
                direction="falling",
                once=True,
            )
        ],
        [RESTART, op, EMIT],
        [0.0],
        solution,
        link=[[1.0, 1.0]],
    )


def _forward_settled(name: str, sens: str) -> dict[str, Any]:
    # starts at its steady state: x doesn't move, but S has to get there; the event never fires
    def solution(t: float, q: Theta) -> State:  # noqa: ARG001
        return {"x": q["a"]}, {}

    return _forward(
        name,
        "The states start steady, their sensitivities don't; the event never fires.",
        {"x": ("k * (a - x)", 2.0)},
        {"k": 1.0, "a": 2.0, "th": 5.0},
        [_event("x - th", {"x": "0"})],
        [RESTART, STEADY | {"criterion": "rhs", "sens": sens, "t_max": 1e4}, EMIT],
        [0.0],
        solution,
    )


def _forward_stopped_slow() -> dict[str, Any]:
    # as _forward_stopped, with a slow z that starts steady: its S settles long after the states
    def solution(t: float, q: Theta) -> State:  # noqa: ARG001
        x = {"a": q["th"], "b": q["a"] + q["b"] - q["th"], "z": q["c"]}
        return x, {"k": 0.0 * q["k"]}

    return _forward(
        "event_forward_steady_continuum_slow",
        "A continuum of steady states whose states settle before their sensitivities.",
        {"a": ("-k * a", 2.0), "b": ("k * a", 0.5), "z": ("0.1 * (c - z)", 1.5)},
        {"k": 1.0, "th": 0.7, "c": 1.5},
        [_event("a - th", {"k": "0"}, direction="falling")],
        [RESTART, STEADY | {"criterion": "rhs", "t_max": 1e4}, EMIT],
        [0.0],
        solution,
        link=[[1.0, 1.0, 0.0]],
    )


def _forward_stopped() -> dict[str, Any]:
    # a -> b until a falls to th: every (a, b) is steady then
    def solution(t: float, q: Theta) -> State:  # noqa: ARG001
        return {"a": q["th"], "b": q["a"] + q["b"] - q["th"]}, {"k": 0.0 * q["k"]}

    return _forward(
        "event_forward_steady_continuum",
        "The event switches the reaction off: a continuum of steady states, [J; L] singular.",
        {"a": ("-k * a", 2.0), "b": ("k * a", 0.5)},
        {"k": 1.0, "th": 0.7},
        [_event("a - th", {"k": "0"}, direction="falling")],
        [RESTART, STEADY | {"t_max": 1000.0}, EMIT],
        [0.0],
        solution,
        link=[[1.0, 1.0]],
    )


def _forward_failure(  # noqa: PLR0917
    name: str,
    code: str,
    description: str,
    variables: dict[str, tuple[str, float]],
    parameters: dict[str, float],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    ops = [RESTART, _run(2.0, [2.0]), EMIT]
    return _forward(
        name,
        description,
        variables,
        parameters,
        events,
        ops,
        [],
        lambda *_: ({}, {}),
        code=code,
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
        _forward_dose(),
        _forward_threshold(),
        _forward_parameter(),
        _forward_delay("trigger"),
        _forward_delay("execution"),
        _forward_chain(),
        _forward_tie(),
        _forward_end(),
        _forward_start(),
        _forward_steady("event_forward_steady_ift", "windows", "ift"),
        _forward_steady("event_forward_steady_integrate", "rhs", "integrate"),
        _forward_stopped(),
        _forward_stopped_slow(),
        _forward_settled("event_forward_steady_start_ift", "ift"),
        _forward_settled("event_forward_steady_start_integrate", "integrate"),
        _forward_failure(
            "event_forward_dependent_tie",
            "tied",
            "Two doses at equal fitted times into one variable, each reading it.",
            {"x": ("-x", 1.0)},
            {"t1": 1.0, "t2": 1.0, "d": 2.0},
            [
                _event("time - t1", {"x": "x + d"}, kind="time"),
                _event("time - t2", {"x": "2 * x"}, kind="time"),
            ],
        ),
        _forward_failure(
            "event_forward_delayed_tie",
            "tied",
            "A delayed dose reads x at the time another one changes it.",
            {"x": ("-x", 1.0)},
            {"t1": 1.0, "t2": 1.0, "d": 0.5},
            [
                _event("time - t1", {"x": "2 * x"}, kind="time", delay="d"),
                _event("time - t2", {"x": "x + 1"}, kind="time"),
            ],
        ),
        _forward_failure(
            "event_forward_grazing",
            "grazing",
            "s - r + (s - 1)^3 with s = r = t crosses 0 with a slope of 0.",
            {
                "s": ("1", 0.0),
                "r": ("1", 0.0),
            },
            {"th": 0.0},
            [_event("s - r + (s - 1) * (s - 1) * (s - 1) - th", {"r": "0"})],
        ),
    ]
