# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Integrating a model with events: the rules, and what carries over between runs.

`integrate_with_events` is the reference for mxl-solvers' `c/events.c`, which
`Native` and the op trees run: the same rules, on any solver that yields its
steps with dense output (`Scipy`). `EventState` is what both keep between two
integrations of a simulation, so one can continue where the other stopped.

- Location. After every accepted step the triggers' signs are compared with
  those they had before; a change is located on the step's dense output, at the
  right end of a bracket a few ulps wide. After an event the integration
  restarts as a fresh initial value problem. Two sign changes of a trigger
  within one step are missed.
- The window at t after a step h: max(100 eps, min(rtol, 1e-6)) (|t| + |h|).
  Events whose triggers change sign within the window after the located time are
  simultaneous, and an event ignores sign changes within the window after it
  fired. So a bounce whose period shrinks below the window is lost. An event
  within the window of the end of an integration fires in it, not again in the
  next one.
- One instant: due delayed executions first (by fire time, trigger time and
  declaration), then the fired events by priority (re-evaluated after every
  execution, none last, then declaration order). After each execution an event
  whose condition turned true is queued too, a queued one without a persistent
  trigger whose condition turned false is dropped.
- Integrating on: an event whose condition is true now and wasn't at the end of
  the last integration (the user changed a variable or parameter) fires at the
  start.
- Parameters events assign are kept in the state, over the model's own values.

References
----------
- Event location: Shampine & Thompson (2000). Event location for ordinary differential
  equations. Comput. Math. Appl. 39(5-6). https://doi.org/10.1016/S0898-1221(00)00045-6
- Illinois method: Dowell & Jarratt (1971). A modified regula falsi method for computing
  the root of an equation. BIT 11(2). https://doi.org/10.1007/BF01934364
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from mxlpy.types import InitialAssignment

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from mxlpy.types import Array, Event

__all__ = [
    "EventRows",
    "EventState",
    "Pending",
    "Step",
    "event_parameters",
    "integrate_with_events",
    "model_events",
]

_EPS = float(np.finfo(float).eps)
MAX_INSTANT = 10_000
MAX_EVENTS = 100_000


def event_parameters(rhs: Any) -> list[str]:
    """The parameters the model's events assign."""
    variables = set(rhs.get_variable_names()) if model_events(rhs) else set()
    return sorted(
        {k for ev in model_events(rhs).values() for k in ev.assignments} - variables
    )


def model_events(rhs: Any) -> dict[str, Event]:
    """The events of an integrator's right-hand side; none if it isn't a model with events."""
    return getattr(rhs, "_events", None) or {}


def cascade_message(t: float | None = None) -> str:
    """Message of a chain of events that doesn't end."""
    at = "" if t is None else f" at t={t}"
    return f"Event cascade{at} did not terminate after {MAX_INSTANT} executions"


LIMIT_MESSAGE = f"More than {MAX_EVENTS} event executions in one integration"


###############################################################################
# What carries over
###############################################################################


@dataclass(frozen=True)
class Pending:
    """A triggered delayed event waiting for its execution.

    `values`: its assignments' values, None if they are computed when it
    executes (`values_at="execution"`).
    """

    event: str
    fire: float
    trigger: float
    values: tuple[float, ...] | None


@dataclass
class EventState:
    """What a simulation's events carry from one integration to the next.

    Times are the integrator's. An event missing from a table was added to
    the model since: it counts as not fired, with a condition that holds (it
    fires at its next crossing).

    Attributes
    ----------
    t0_done
        The initial-time events were handled
    started
        `condition` and `trigger` are those at the end of an integration
    fired
        `once` events that fired
    condition, trigger
        Every event's condition and trigger at the end of the last integration
    ignore
        Trigger sign changes up to this time belong to the last firing
    ahead
        The side to which an event fired a hair before its trigger got there
    overrides
        Parameters events assigned; they override the model's values
    given
        The model's own values of `overrides` at the last integration: a
        change of one by the user wins over the event
    pending
        Delayed executions
    both_rows
        An output time on an event has the state before and after it
        (`Simulator`), else only the one after it (analyses)

    """

    t0_done: bool = False
    started: bool = False
    fired: set[str] = field(default_factory=set)
    condition: dict[str, bool] = field(default_factory=dict)
    trigger: dict[str, float] = field(default_factory=dict)
    ignore: dict[str, float] = field(default_factory=dict)
    ahead: dict[str, int] = field(default_factory=dict)
    overrides: dict[str, float] = field(default_factory=dict)
    given: dict[str, float] = field(default_factory=dict)
    pending: list[Pending] = field(default_factory=list)
    both_rows: bool = True

    def copy(self) -> EventState:
        """A copy sharing nothing mutable."""
        return EventState(
            t0_done=self.t0_done,
            started=self.started,
            fired=set(self.fired),
            condition=dict(self.condition),
            trigger=dict(self.trigger),
            ignore=dict(self.ignore),
            ahead=dict(self.ahead),
            overrides=dict(self.overrides),
            given=dict(self.given),
            pending=list(self.pending),
            both_rows=self.both_rows,
        )

    def search(self) -> EventState:
        """The state a steady-state search starts with.

        A fresh run, except that `once` events stay fired and parameters keep
        the values events gave them.
        """
        return EventState(
            fired=set(self.fired),
            overrides=dict(self.overrides),
            given=dict(self.given),
            both_rows=self.both_rows,
        )

    def release(self, names: Iterable[str]) -> None:
        """The user set these parameters: their values win over the events'."""
        for k in names:
            self.overrides.pop(k, None)

    def sync(self, values: dict[str, float]) -> None:
        """Release what the user changed in the model since the last integration.

        `values`: the model's own parameter values, remembered for the next call.
        """
        self.release(
            [
                k
                for k in self.overrides
                if k not in values or self.given.get(k, values[k]) != values[k]
            ]
        )
        self.given = {k: values[k] for k in self.overrides}


class EventRows(NamedTuple):
    """The rows of an integration with events.

    `parameters`: from which row on which event-assigned parameters hold,
    empty if no event assigned any.
    """

    time: Array
    values: Array
    parameters: list[tuple[int, dict[str, float]]]


def row_parameters(
    overrides: Sequence[dict[str, float]],
) -> list[tuple[int, dict[str, float]]]:
    """`EventRows.parameters` of one dict of overrides per row."""
    out: list[tuple[int, dict[str, float]]] = []
    for i, now in enumerate(overrides):
        if not out or out[-1][1] != now:
            out.append((i, now))
    return [] if all(not p for _, p in out) else out


###############################################################################
# The model's functions
###############################################################################


@contextmanager
def _applied(model: Any, state: EventState) -> Iterator[Callable[[str, float], None]]:
    """The model with the state's parameters meanwhile; yields their setter.

    Values computed by initial assignments stay those of the start: an event
    changes the parameter it names, not what was initialised from it.
    """
    targets = {t for e in model_events(model).values() for t in e.assignments}
    raw = {k: p.value for k, p in model.get_raw_parameters(as_copy=False).items()}
    if not (targets & set(raw)) and not state.overrides:
        yield state.overrides.__setitem__
        return
    from mxlpy.symbolic.jacobian import all_parameter_values  # noqa: PLC0415

    values = all_parameter_values(model)
    state.sync({k: float(values[k]) for k in raw})
    changed: dict[str, Any] = {}

    def put(name: str, value: float) -> None:
        changed.setdefault(name, raw[name])
        model.update_parameter(name, value)

    def assign(name: str, value: float) -> None:
        state.overrides[name] = value
        state.given[name] = float(values[name])
        put(name, value)

    # Replacing an initial assignment is a change of structure, undone below
    structure = model._structure  # noqa: SLF001
    try:
        for k, v in raw.items():
            if isinstance(v, InitialAssignment):
                put(k, float(values[k]))
        for k, v in state.overrides.items():
            put(k, v)
        yield assign
    finally:
        for k, v in changed.items():
            model.update_parameter(k, v)
        model._structure = structure  # noqa: SLF001


def _sign(v: float) -> int:
    """0 for a NaN too: no information."""
    return int(v > 0) - int(v < 0)


def _true_side(event: Event) -> int:
    return -1 if event.direction == "falling" else 1


def _fires(event: Event, side: int) -> bool:
    """Whether a change to `side` is in the event's direction."""
    return event.direction == "both" or _true_side(event) == side


class Step(NamedTuple):
    """An accepted solver step: `dense(t)` for t in [t_old, t]."""

    t_old: float
    t: float
    y: Array
    dense: Callable[[float], Array]


###############################################################################
# One integration
###############################################################################


class _Run:
    def __init__(
        self,
        model: Any,
        state: EventState,
        assign: Callable[[str, float], None],
        *,
        rtol: float,
        t0: float,
        x: Array,
        grid: Array | None,
    ) -> None:
        self.args: Callable[[float, Array], dict[str, float]] = model.get_dependent
        self.rhs = model
        self.events = list(model_events(model).items())
        self.index = {name: i for i, (name, _) in enumerate(self.events)}
        self.var_index = {k: i for i, k in enumerate(model.get_variable_names())}
        self.state = state
        self.assign = assign
        self.rtol = rtol
        self.t, self.h = t0, 0.0
        self.x = np.array(x, dtype=float)
        n = len(self.events)
        self.side = [0] * n  # the sign of each trigger, 0: not known yet
        self.back: tuple[float, Array] | None = None  # the slope at the last step's end
        self.hit = [0] * n  # events that fired: the side their trigger goes to
        self.executed = 0
        self.grid = grid
        self.k = 0  # the next grid time
        self.rows_t: list[float] = []
        self.rows_x: list[Array] = []
        self.rows_p: list[dict[str, float]] = []

    # The model's functions

    def window(self, t: float) -> float:
        """The window at `t` after the last step (module docstring)."""
        return max(100.0 * _EPS, min(self.rtol, 1e-6)) * (abs(t) + abs(self.h))

    def triggers(self, args: dict[str, float]) -> list[float]:
        """Every trigger's value; -1 / 1 for a boolean."""
        out = []
        for _, ev in self.events:
            v = ev.evaluate_trigger(args)
            out.append((1.0 if v else -1.0) if isinstance(v, bool | np.bool_) else v)
        return [float(v) for v in out]

    def signs(
        self, t: float, x: Array, near: Callable[[], tuple[float, Array]]
    ) -> tuple[list[float], list[int], list[bool]]:
        """The triggers at `t`, their sides, and which of them are flat.

        A trigger of exactly 0 has no side (0), unless it is 0 at the instant
        `near` too: a step function's 0 counts as not triggered.
        """
        values = self.triggers(self.args(t, x))
        sides = [_sign(v) for v in values]
        flat = [False] * len(values)
        if 0 in sides:
            other = self.triggers(self.args(*near()))
            for i, (_, ev) in enumerate(self.events):
                if values[i] == 0 and other[i] == 0:
                    sides[i], flat[i] = -_true_side(ev), True
        return values, sides, flat

    def armed(self, i: int) -> bool:
        """Whether event `i` can still fire."""
        name, ev = self.events[i]
        return not (ev.once and name in self.state.fired)

    def cancellable(self, i: int) -> bool:
        """Whether `i` has an execution pending that its condition turning false cancels."""
        name, ev = self.events[i]
        return not ev.persistent_trigger and any(
            p.event == name for p in self.state.pending
        )

    # Rows

    def push(self, t: float, x: Array) -> None:
        self.rows_t.append(t)
        self.rows_x.append(np.array(x, dtype=float))
        self.rows_p.append(dict(self.state.overrides))

    def rows_until(self, t: float, x: Array, dense: Callable | None = None) -> None:
        """The grid times up to `t`; without `dense`, `x` is the state for all."""
        if self.grid is None:
            return
        while self.k < len(self.grid) and self.grid[self.k] <= t:
            tg = float(self.grid[self.k])
            self.push(tg, x if dense is None or tg == t else dense(tg))
            self.k += 1

    def retract_rows(self) -> None:
        """Takes back the grid rows within the window before an instant (not `both_rows`)."""
        since = self.t - self.window(self.t)
        while self.rows_t and self.rows_t[-1] >= since:
            self.k -= 1
            for rows in (self.rows_t, self.rows_x, self.rows_p):
                rows.pop()

    # Following the triggers

    def state_after(self, te: float, step: Step | None) -> tuple[float, Array]:
        """The state one window after `te`: on the step, beyond its end along its slope.

        Not along the right-hand side, which right after a jump can be a fast
        transient's.
        """
        tw = te + self.window(te)
        if step is not None and tw <= step.t:
            return tw, step.dense(tw)
        t, x = (self.t, self.x) if step is None else (step.t, step.y)
        if self.back is None:
            return tw, x
        t_back, x_back = self.back
        return tw, x + (tw - t) / (t - t_back) * (x - x_back)

    def look(self, te: float, xe: Array, after: tuple[float, Array]) -> bool:
        """Whether events fire at `te` (into `hit`).

        Their triggers changed sign by the window after it in their direction,
        and the change isn't their last firing's. Drops pending executions whose condition turned false.
        """
        st = self.state
        _, sides, _ = self.signs(te, xe, lambda: after)
        _, sides_w, _ = self.signs(*after, lambda: (te, xe))
        self.hit = [0] * len(self.events)
        for i, (name, ev) in enumerate(self.events):
            s = self.side[i]
            if s == 0:
                self.side[i] = sides_w[i]
            elif -s in (sides[i], sides_w[i]):
                if (
                    _fires(ev, -s)
                    and self.armed(i)
                    and te > st.ignore.get(name, -math.inf)
                    and st.ahead.get(name, 0) != -s
                ):
                    self.hit[i] = -s
                else:
                    self.side[i] = -s
                    st.ahead[name] = 0
        if any(self.cancellable(i) for i in range(len(self.events))):
            now, later = self.args(te, xe), self.args(*after)
            st.pending = [
                p
                for p in st.pending
                if (ev := self.events[self.index[p.event]][1]).persistent_trigger
                or te <= st.ignore.get(p.event, -math.inf)
                or (ev.evaluate_condition(now) and ev.evaluate_condition(later))
            ]
        return any(self.hit)

    def locate(  # noqa: PLR0917
        self,
        i: int,
        s: int,
        lo: float,
        g_lo: float,
        hi: float,
        g_hi: float,
        *,
        flat: bool,
        dense: Callable[[float], Array],
    ) -> float:
        """The first time in (lo, hi] at which trigger `i` has left the side `s`.

        Illinois' method, bisecting whenever three steps didn't halve the bracket.
        """
        tol = 4.0 * _EPS * (max(abs(lo), abs(hi)) + (hi - lo))
        ref, last, slow = hi - lo, 0, 0
        for _ in range(200):
            if hi - lo <= tol or (g_hi == 0 and not flat):
                break
            m = lo + 0.5 * (hi - lo)
            if (
                not flat
                and slow < 3  # noqa: PLR2004
                and math.isfinite(g_lo)
                and math.isfinite(g_hi)
                and g_hi != g_lo
            ):
                m = hi - g_hi * (hi - lo) / (g_hi - g_lo)
                m = min(max(m, lo + 0.25 * tol), hi - 0.25 * tol)
            if not lo < m < hi:
                break
            g = self.triggers(self.args(m, dense(m)))[i]
            if _sign(g) == s or math.isnan(g) or (g == 0 and not flat):
                lo, g_lo = m, g
                if last < 0:
                    g_hi *= 0.5
                last = -1
            else:
                hi, g_hi = m, g
                if last > 0:
                    g_lo *= 0.5
                last = 1
            if hi - lo <= 0.5 * ref:
                ref, slow = hi - lo, 0
            else:
                slow += 1
        return hi

    def follow(self, step: Step) -> bool:
        """Records the grid over the step; stops at the first instant an event fires."""
        t = step.t
        self.h = t - step.t_old
        back = min(max(self.window(t), 4.0 * _EPS * abs(t)), self.h)
        self.back = (t - back, np.array(step.dense(t - back), dtype=float))
        g_t, sides_t, flat = self.signs(t, step.y, lambda: self.back)  # type: ignore[arg-type,return-value]
        lo = step.t_old
        for _ in range(64 * (len(self.events) + 1)):
            te = math.inf
            g_lo: list[float] | None = None
            for i, s in enumerate(self.side):
                if s == 0 or sides_t[i] in (0, s):
                    continue
                if not self.armed(i) and not self.cancellable(i):
                    continue
                if g_lo is None:
                    g_lo = self.triggers(self.args(lo, step.dense(lo)))
                # a value at lo off the side s (rounding of the dense output): it's there
                on_side = _sign(g_lo[i]) != -s
                tr = (
                    self.locate(
                        i, s, lo, g_lo[i], t, g_t[i], flat=flat[i], dense=step.dense
                    )
                    if on_side
                    else math.nextafter(lo, math.inf)
                )
                te = min(te, tr, t)
            if te == math.inf:
                break
            xe = np.array(step.y if te == t else step.dense(te), dtype=float)
            if self.look(te, xe, self.state_after(te, step)):
                self.rows_until(te, xe, step.dense)
                if self.grid is None:
                    self.push(te, xe)
                self.t, self.x = te, xe
                return True
            if te == t:
                break
            lo = te
        self.side = [
            now if before == 0 else before
            for before, now in zip(self.side, sides_t, strict=True)
        ]
        if self.grid is None:
            self.push(t, step.y)
        self.rows_until(t, step.y, step.dense)
        return False

    def set_sides(self) -> None:
        """The sides at the current state; a value of exactly 0 takes the side it moves to."""

        def ahead() -> tuple[float, Array]:
            # so small that no variable moves by more than 1e-7 of itself
            f = np.asarray(self.rhs(self.t, self.x), dtype=float)
            f = np.where(np.isfinite(f), f, 0.0)
            d = 1e-7 * (1.0 + abs(self.t))
            if (moves := f != 0).any():
                small = 1e-7 * (1.0 + np.abs(self.x[moves])) / np.abs(f[moves])
                d = min(d, float(small.min()))
            return self.t + d, self.x + d * f

        values, self.side, _ = self.signs(self.t, self.x, ahead)
        if 0 in self.side:
            moved = [_sign(v) for v in self.triggers(self.args(*ahead()))]
            self.side = [
                m if v == 0 and s == 0 else s
                for v, s, m in zip(values, self.side, moved, strict=True)
            ]

    # One instant

    def conditions(self, firing: list[int]) -> list[bool]:
        """The conditions now.

        An event that fired may sit a hair short of its exact condition: for it
        the condition one window later counts. Where even that was false when it
        fired, the event holds until an assignment moves its trigger back from
        the side it fired to.
        """
        args = self.args(self.t, self.x)
        now = [ev.evaluate_condition(args) for _, ev in self.events]
        if any(firing):
            later = self.args(self.t + self.window(self.t), self.x)
            trig = self.triggers(args)
            for i, (_, ev) in enumerate(self.events):
                if (f := firing[i]) and not now[i]:
                    now[i] = ev.evaluate_condition(later) or (
                        not self.cond0[i]
                        and _sign(self.trig0[i]) != f
                        and not f * (trig[i] - self.trig0[i]) < 0
                    )
        return now

    def values(self, i: int) -> tuple[float, tuple[float, ...]]:
        """The delay and the assignments' values of event `i` now."""
        _, ev = self.events[i]
        args = self.args(self.t, self.x)
        return ev.evaluate_delay(args), tuple(
            float(v) for v in ev.apply_assignments(args).values()
        )

    def apply(self, i: int, values: tuple[float, ...]) -> None:
        """Assign event `i`'s values."""
        name, ev = self.events[i]
        for target, v in zip(ev.assignments, values, strict=True):
            if not math.isfinite(v):
                msg = f"Event {name!r} assigns {v} to {target!r} at t={self.t}"
                raise ValueError(msg)
        for target, v in zip(ev.assignments, values, strict=True):
            if (j := self.var_index.get(target)) is not None:
                self.x[j] = v
            else:
                self.assign(target, v)

    def count(self) -> None:
        self.executed += 1
        if self.executed > MAX_EVENTS:
            raise RuntimeError(LIMIT_MESSAGE)

    def instant(self, firing: list[int]) -> bool:
        """Everything at the current time (module docstring); whether something was assigned."""
        st, events = self.state, self.events
        n = len(events)
        w = self.window(self.t)
        jumped = False
        cond0 = self.conditions(firing)
        # 1. due executions; new ones can't join, only the queue below adds any
        while due := [p for p in st.pending if p.fire <= self.t + w]:
            p = min(due, key=lambda p: (p.fire, p.trigger, self.index[p.event]))
            st.pending.remove(p)
            i = self.index[p.event]
            if not events[i][1].persistent_trigger and not self.conditions(firing)[i]:
                continue
            self.count()
            self.apply(i, self.values(i)[1] if p.values is None else p.values)
            jumped = True
        # 2. the events that fired, and those a due execution turned true (their
        # trigger is past zero when the integration restarts)
        now = self.conditions(firing)
        queue: list[tuple[int, float, tuple[float, ...]]] = [
            (i, *self.values(i))
            for i in [
                *(i for i in range(n) if firing[i]),
                *(
                    i
                    for i in range(n)
                    if not firing[i] and now[i] and not cond0[i] and self.armed(i)
                ),
            ]
        ]
        prev = [now[i] or bool(firing[i]) for i in range(n)]
        # 3. by priority
        n_exec = 0
        while queue:
            if n_exec >= MAX_INSTANT:
                raise RuntimeError(cascade_message(self.t))
            n_exec += 1
            args = self.args(self.t, self.x)

            def order(item: tuple[int, float, Any]) -> tuple[int, float, int]:
                p = events[item[0]][1].evaluate_priority(args)  # noqa: B023
                return (1, 0.0, item[0]) if p is None else (0, -p, item[0])

            queue.remove(item := min(queue, key=order))
            i, delay, values = item
            name, ev = events[i]
            if not ev.persistent_trigger and not self.conditions(firing)[i]:
                continue
            if ev.once:
                st.fired.add(name)
            st.ignore[name] = self.t + w
            if delay > 0:
                if len(st.pending) >= MAX_EVENTS:
                    raise RuntimeError(LIMIT_MESSAGE)
                st.pending.append(
                    Pending(
                        name,
                        self.t + delay,
                        self.t,
                        values if ev.values_at == "trigger" else None,
                    )
                )
                continue
            self.count()
            self.apply(i, values if ev.values_at == "trigger" else self.values(i)[1])
            jumped = True
            now = self.conditions(firing)
            queued = {i for i, _, _ in queue}
            for c, (_, other) in enumerate(events):
                if not prev[c] and now[c] and self.armed(c) and c not in queued:
                    queue.append((c, *self.values(c)))
                elif prev[c] and not now[c] and not other.persistent_trigger:
                    queue = [q for q in queue if q[0] != c]
            prev = now
        return jumped

    def forget_ahead(self, before: Sequence[float | None]) -> None:
        """Where the trigger's value changed, an early firing's crossing won't come any more."""
        now = self.triggers(self.args(self.t, self.x))
        for (name, _), a, b in zip(self.events, now, before, strict=True):
            if a != b:
                self.state.ahead[name] = 0

    def fire(self, firing: list[int], *, crossed: bool = True) -> None:
        """`instant` with its rows.

        `crossed`: the events fired at a located crossing, not at a start
        (their trigger can then be on either side, and its next crossing is a
        new one).
        """
        # Before the executions: the triggers, and whether the conditions hold by
        # the end of the window
        args = self.args(self.t, self.x)
        later = self.args(self.t + self.window(self.t), self.x)
        self.trig0 = self.triggers(args)
        self.cond0 = [
            ev.evaluate_condition(args) or ev.evaluate_condition(later)
            for _, ev in self.events
        ]
        both = self.state.both_rows or self.grid is None
        if both:
            self.rows_until(self.t + self.window(self.t), self.x)
        else:
            self.retract_rows()
        jumped = self.instant(firing)
        for (name, _), f, g in zip(self.events, firing, self.trig0, strict=True):
            if f:
                self.state.ahead[name] = f if crossed and _sign(g) == -f else 0
        self.forget_ahead(self.trig0)
        if jumped and both:
            # a row within the window of the event (a grid time on it) and this one share their time
            last = self.rows_t[-1] if self.rows_t else -math.inf
            self.push(last if last >= self.t - self.window(self.t) else self.t, self.x)
        elif not both:
            self.rows_until(self.t, self.x)
        self.back = None  # the slope before doesn't hold after a jump
        self.set_sides()

    def begin(self) -> None:
        """Initial-time events, and events whose condition a change by the user turned true."""
        st = self.state
        if st.started:
            self.forget_ahead([st.trigger.get(name) for name, _ in self.events])
        args = self.args(self.t, self.x)
        now = {name: ev.evaluate_condition(args) for name, ev in self.events}
        # an execution of an event the model lost since is dropped too
        st.pending = [
            p
            for p in st.pending
            if p.event in now
            and (
                self.events[self.index[p.event]][1].persistent_trigger
                or now[p.event]
                or not (st.started and st.condition.get(p.event, True))
            )
        ]
        firing = [
            _true_side(ev)
            if now[name]
            and self.armed(i)
            and (
                (not st.t0_done and ev.fire_at_initial_time)
                or (st.started and not st.condition.get(name, True))
            )
            else 0
            for i, (name, ev) in enumerate(self.events)
        ]
        st.t0_done = True
        if any(firing):
            self.fire(firing, crossed=False)
        else:
            self.set_sides()

    def finish(self) -> None:
        """The conditions the next integration starts from."""
        st = self.state
        args = self.args(self.t, self.x)
        for i, (name, ev) in enumerate(self.events):
            true = _true_side(ev)
            # an event that fired a hair short of its condition counts as true
            st.condition[name] = ev.evaluate_condition(args) or (
                st.ignore.get(name, -math.inf) >= self.t
                and true in (self.side[i], st.ahead.get(name, 0))
            )
        st.trigger = dict(
            zip((name for name, _ in self.events), self.triggers(args), strict=True)
        )
        st.started = True


def integrate_with_events(
    model: Any,
    state: EventState,
    steps: Callable[[float, float, Array], Iterable[Step]],
    *,
    rtol: float,
    t0: float,
    t1: float,
    x: Array,
    grid: Array | None,
) -> tuple[Array, EventRows, int]:
    """Integrates `x` from `t0` to `t1` with the model's events.

    Parameters
    ----------
    model
        The model; it computes with the parameters the events assigned
        meanwhile and gets its own values back.
    state
        What the last integration left, updated.
    steps
        `steps(t0, t1, x)` yields a solver's accepted steps from t0 to t1. Its
        exceptions propagate.
    rtol
        The solver's relative tolerance, for the window
    t0, t1, x
        The integration, t1 >= t0
    grid
        The ascending output times within it: a time on an event has the state
        before it, followed by a row with the state after it, or only the
        latter (`EventState.both_rows`). None: every accepted step and both
        sides of every event.

    Returns
    -------
    tuple[Array, EventRows, int]
        The state at `t1`, the rows and the number of executions

    """
    with _applied(model, state) as assign:
        run = _Run(model, state, assign, rtol=rtol, t0=t0, x=x, grid=grid)
        if grid is None:
            run.push(t0, run.x)
        run.begin()
        from_step = False
        while True:
            # what happens within the window from here
            after = (
                run.state_after(run.t, None)
                if from_step
                else (run.t + run.window(run.t), run.x)
            )
            w = run.window(run.t)
            from_step = False
            if run.look(run.t, run.x, after) or any(
                p.fire <= run.t + w for p in state.pending
            ):
                run.fire(run.hit)
                continue
            run.rows_until(run.t, run.x)
            # a solver can't step over a rest of a few ulps
            eps = 100.0 * _EPS
            if t1 - run.t <= eps * max(abs(run.t), abs(t1)):
                break
            stop = min([t1, *(p.fire for p in state.pending)])
            if t1 - stop <= eps * abs(t1):
                stop = t1
            for step in steps(run.t, stop, run.x):
                if run.follow(step):
                    run.fire(run.hit)
                    break
            else:
                run.t, run.x = stop, np.array(step.y, dtype=float)  # type: ignore[possibly-unbound]
                from_step = True
        run.t = t1
        run.rows_until(math.inf, run.x)
        run.finish()
    rows = EventRows(
        np.array(run.rows_t, dtype=float),
        np.array(run.rows_x, dtype=float).reshape(len(run.rows_t), len(run.x)),
        row_parameters(run.rows_p),
    )
    return run.x, rows, run.executed
