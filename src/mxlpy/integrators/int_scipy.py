# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Scipy integrator for solving ODEs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from mxlpy.integrators.abstract import (
    AbstractIntegrator,
    TimeCourse,
)
from mxlpy.integrators.utils import (
    OscillationDetector,
    cancellable,
    no_oscillation_detection,
)
from mxlpy.types import ArrayLike, Event, IntegrationFailure, NoSteadyState, Result

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.types import Array, Rhs

# Tied-event trigger values are compared against `self.atol` scaled by this
# factor, rather than a fixed constant, so tightening/loosening the solver's
# own tolerance also tightens/loosens tie detection (default atol=1e-8 gives
# the same 1e-6 threshold used before this became configurable).
_TIE_TRIGGER_ATOL_FACTOR = 100

# Executions at one instant before a chaining cascade counts as runaway.
_MAX_INSTANT_EXECUTIONS = 10_000


__all__ = [
    "Scipy",
]

_DIRECTION: dict[str, int] = {"rising": 1, "falling": -1, "both": 0}


def _priority_key(priority: float | None, decl_index: int) -> tuple[int, float, int]:
    """Execution order at one instant: higher priority first, None last, then declaration."""
    if priority is None:
        return (1, 0.0, decl_index)
    return (0, -priority, decl_index)


class _PendingExecution(NamedTuple):
    """A triggered delayed event waiting for its fire time.

    ``updates`` are the assignment values computed from the trigger-time
    state, applied unchanged at ``fire_time`` (absolute model time); None
    for ``values_at="execution"``, whose values are computed at fire time.
    """

    fire_time: float
    trigger_time: float
    decl_index: int
    name: str
    updates: dict[str, float] | None

    def order(self) -> tuple[float, float, int]:
        """Execution order of pending executions due at the same time."""
        return (self.fire_time, self.trigger_time, self.decl_index)


@dataclass
class Scipy(AbstractIntegrator):
    """Scipy integrator for solving ODEs.

    Attributes
    ----------
    rhs
        Right-hand side function of the ODE.
    y0
        Initial conditions.
    atol
        Absolute tolerance for the solver.
    rtol
        Relative tolerance for the solver.
    t0
        Initial time point.
    _y0_orig
        Original initial conditions.

    """

    rhs: Rhs
    y0: tuple[float, ...]
    jacobian: Callable | None = None
    atol: float = 1e-8
    rtol: float = 1e-8
    t0: float = 0.0
    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "LSODA"
    _y0_orig: tuple[float, ...] = field(default_factory=tuple)
    _events: dict[str, Event] = field(default_factory=dict)
    _var_names: list[str] = field(default_factory=list)
    _get_dependent: Callable[[float, Array], dict[str, float]] | None = field(
        default=None
    )
    _param_update_callback: Callable[[str, float], None] | None = field(default=None)
    # Names of `once` events that have already fired. Persists across
    # integrate()/integrate_time_course() calls (not just within one) so a
    # one-shot event stays fired across e.g. repeated Simulator.simulate()
    # calls in simulate_protocol().
    _fired_names: set[str] = field(default_factory=set)
    # Delayed-event executions triggered but not yet fired. Carried exactly
    # like _fired_names: kept across integrate()/simulate() calls and
    # integrator rebuilds, cleared only by reset().
    _pending: list[_PendingExecution] = field(default_factory=list)
    # Whether the initial-time events (fire_at_initial_time) were handled.
    # Carried like _fired_names, cleared only by reset(), so a simulate()
    # continuation or the steady-state search never fires them again.
    _t0_done: bool = False

    def __post_init__(self) -> None:
        """Create copy of initial state."""
        self._y0_orig = self.y0

    def reset(self) -> None:
        """Reset the integrator."""
        self.t0 = 0
        self.y0 = self._y0_orig
        self._fired_names = set()
        self._pending = []
        self._t0_done = False

    def _build_scipy_event(self, event: Event) -> Callable[[float, Array], float]:
        """Build a scipy-compatible event callable from an Event.

        Parameters
        ----------
        event
            The event to convert.

        Returns
        -------
        Callable
            A function ``f(t, y) -> float`` with ``.terminal`` and
            ``.direction`` attributes set for scipy's event API.

        """
        get_dependent = self._get_dependent
        assert get_dependent is not None  # noqa: S101

        def scipy_event(t: float, y: Array) -> float:
            return event.evaluate_trigger(get_dependent(t, y))

        scipy_event.terminal = True  # type: ignore[attr-defined]
        scipy_event.direction = _DIRECTION[event.direction]  # type: ignore[attr-defined]
        return scipy_event

    @staticmethod
    def _build_pending_root(fire_time: float) -> Callable[[float, Array], float]:
        """Pseudo-root ``t - fire_time`` for a pending delayed execution.

        Going through scipy's event machinery (rather than ending the segment
        at the fire time) lets a due execution share the tie detection and
        restart logic of model events.
        """

        def pending_root(t: float, y: Array) -> float:  # noqa: ARG001
            return t - fire_time

        pending_root.terminal = True  # type: ignore[attr-defined]
        pending_root.direction = 1  # type: ignore[attr-defined]
        return pending_root

    def _apply_updates(self, updates: dict[str, float], y: Array) -> None:
        """Write event assignment values into ``y`` (variables, in place) or parameters."""
        for name, value in updates.items():
            if name in self._var_names:
                y[self._var_names.index(name)] = value
            elif self._param_update_callback is not None:
                self._param_update_callback(name, value)
            else:
                msg = (
                    f"Event assignment targets parameter {name!r}, but no "
                    "parameter-update callback is wired on this integrator."
                )
                raise RuntimeError(msg)

    def _fire_initial_events(
        self, t: float, y: Array, suppressed_once: set[str]
    ) -> Array | None:
        """Fire the ``fire_at_initial_time`` events whose condition holds at ``t``.

        Only on the first integration after ``reset()``. Returns the
        post-event state, or None if nothing changed it.
        """
        if self._t0_done:
            return None
        self._t0_done = True
        get_dependent = self._get_dependent
        assert get_dependent is not None  # noqa: S101
        args = get_dependent(t, y)
        triggered = [
            name
            for name, ev in self._events.items()
            if ev.fire_at_initial_time
            and name not in self._fired_names
            and ev.evaluate_condition(args)
        ]
        if not triggered:
            return None
        y_post = np.array(y, dtype=float)
        jumped = self._execute_instant(
            t, y_post, triggered, self._fired_names, suppressed_once
        )
        return y_post if jumped else None

    def _build_cancel_root(self, event: Event) -> Callable[[float, Array], float]:
        """Root of ``event``'s trigger turning false, for pending-execution cancellation."""
        get_dependent = self._get_dependent
        assert get_dependent is not None  # noqa: S101

        def cancel_root(t: float, y: Array) -> float:
            return event.evaluate_trigger(get_dependent(t, y))

        cancel_root.terminal = True  # type: ignore[attr-defined]
        cancel_root.direction = -_DIRECTION[event.direction]  # type: ignore[attr-defined]
        return cancel_root

    def _cancel_candidates(self) -> list[str]:
        """Events with a pending execution that their trigger turning false cancels."""
        return list(
            dict.fromkeys(
                p.name
                for p in self._pending
                if not self._events[p.name].persistent_trigger
            )
        )

    def _execute_instant(
        self,
        t: float,
        y: Array,
        triggered: list[str],
        fired_names: set[str],
        suppressed_once: set[str],
        *,
        due: list[_PendingExecution] | None = None,
    ) -> bool:
        """Execute everything happening at the instant ``t``, updating ``y`` in place.

        1. Due pending executions run first, in ``(fire_time, trigger_time,
           decl_index)`` order. One with ``persistent_trigger=False`` is
           dropped if its event's condition is false now; one with
           ``values_at="execution"`` computes its values now.
        2. The ``triggered`` events are queued with a snapshot of the
           post-pending state (their trigger-time values).
        3. The queue runs in priority order (higher first, re-evaluated after
           every execution, events without a priority last, ties in
           declaration order). After each execution, an event whose condition
           turned true is queued (chaining) and a queued one with
           ``persistent_trigger=False`` whose condition turned false is
           dropped. A delayed event is moved to the pending queue instead of
           executing.

        Returns whether the state jumped (any assignment applied).
        """
        get_dependent = self._get_dependent
        assert get_dependent is not None  # noqa: S101
        events = self._events
        decl_index = {name: i for i, name in enumerate(events)}

        args = get_dependent(t, y)
        cond0 = {name: ev.evaluate_condition(args) for name, ev in events.items()}
        firing = set(triggered)

        def holds(name: str, cur: dict[str, float]) -> bool:
            # Events triggered by a root may sit a hair short of their exact
            # condition (the root finder lands on either side), so for them
            # only a change of the condition by an assignment counts.
            now = events[name].evaluate_condition(cur)
            if name in firing and now == cond0[name]:
                return True
            return now

        jumped = False
        for p in sorted(due or [], key=_PendingExecution.order):
            self._pending.remove(p)
            event = events[p.name]
            if not event.persistent_trigger and not holds(p.name, args):
                continue
            updates = (
                p.updates if p.updates is not None else event.apply_assignments(args)
            )
            self._apply_updates(updates, y)
            args = get_dependent(t, y)
            jumped = True

        # (name, trigger-time snapshot); not a dict, an event can be queued
        # again after it executed.
        queue: list[tuple[str, dict[str, float]]] = [
            (name, args) for name in sorted(triggered, key=decl_index.__getitem__)
        ]
        # An event whose condition a due pending execution turned true is
        # queued too: the integration restarts with its trigger already past
        # zero, so no root would report it.
        now = {name: holds(name, args) for name in events}
        queue.extend(
            (name, args)
            for name in events
            if now[name]
            and not cond0[name]
            and name not in firing
            and name not in fired_names
        )
        prev = {name: now[name] or name in firing for name in events}

        for _ in range(_MAX_INSTANT_EXECUTIONS):
            if not queue:
                return jumped
            i_next = min(
                range(len(queue)),
                key=lambda i: _priority_key(
                    events[queue[i][0]].evaluate_priority(args),
                    decl_index[queue[i][0]],
                ),
            )
            name, snapshot = queue.pop(i_next)
            event = events[name]
            if not event.persistent_trigger and not holds(name, args):
                continue

            if event.once:
                fired_names.add(name)
            else:
                suppressed_once.add(name)

            delay = event.evaluate_delay(snapshot)
            if delay > 0:
                self._pending.append(
                    _PendingExecution(
                        fire_time=t + delay,
                        trigger_time=t,
                        decl_index=decl_index[name],
                        name=name,
                        updates=(
                            event.apply_assignments(snapshot)
                            if event.values_at == "trigger"
                            else None
                        ),
                    )
                )
                continue

            source = snapshot if event.values_at == "trigger" else args
            self._apply_updates(event.apply_assignments(source), y)
            args = get_dependent(t, y)
            jumped = True

            now = {n: holds(n, args) for n in events}
            queued = {n for n, _ in queue}
            for n, ev in events.items():
                if not prev[n] and now[n] and n not in fired_names and n not in queued:
                    queue.append((n, args))
                elif prev[n] and not now[n] and not ev.persistent_trigger:
                    queue = [(m, s) for m, s in queue if m != n]
            prev = now

        msg = (
            f"Event cascade at t={t} did not terminate after "
            f"{_MAX_INSTANT_EXECUTIONS} executions"
        )
        raise RuntimeError(msg)

    def _apply_tied_events(
        self,
        active: dict[str, Event],
        res: Any,
        fired_names: set[str],
        suppressed_once: set[str],
        *,
        t_seg_start: float,
        y_seg_start: Array,
        pending: list[_PendingExecution] | None = None,
        cancel: list[str] | None = None,
    ) -> tuple[float, Array, bool] | None:
        """Apply the winning event plus any other active event tied at the same instant.

        scipy's `solve_ivp` stops as soon as any terminal event's root is
        found and does not keep searching for other events' roots within
        that same step - so a second event that (mathematically) crosses
        zero at the exact same instant is never populated in
        `res.t_events`, even though it did cross. Ties are therefore not
        detected by comparing scipy's per-event root arrays (there is only
        ever one populated), but by evaluating every *other* active event's
        trigger directly at the winning event's `(t_event, y_at_event)`
        state: a near-zero value there (``atol * _TIE_TRIGGER_ATOL_FACTOR``)
        means it crossed at the same instant. A candidate is only accepted
        as tied if that crossing is actually consistent with its own declared
        ``direction`` (checked by comparing sign at the segment start against
        the near-zero value at the event) - otherwise a
        same-magnitude-but-wrong-direction event would be forced to fire even
        though scipy would never have reported it standalone. The tied events
        then execute together through `_execute_instant` (priority order,
        declaration order for equal priorities).

        Pending delayed executions take part as pseudo-roots (appended after
        the model events in ``res.t_events``), followed by the cancellation
        roots of events with ``persistent_trigger=False`` pending executions.
        Every pending execution due within the tie tolerance of the winning
        time runs **first**; a pending execution with
        ``persistent_trigger=False`` whose condition is false (or whose
        cancellation root won) is dropped.

        Parameters
        ----------
        active
            Events considered for this segment, keyed by name.
        res
            The `scipy.integrate.solve_ivp` result for the segment.
        fired_names
            Names of one-shot events already fired; extended in place for any
            ``once`` event applied here.
        suppressed_once
            Names to suppress for a short buffer window after firing
            (floating-point hazard right at the restart point); extended in
            place for any repeating event applied here.
        t_seg_start
            Time at the start of this integration segment, used to determine
            each tied candidate's crossing direction.
        y_seg_start
            State at the start of this integration segment.
        pending
            Pending executions whose pseudo-roots follow the model events in
            ``res.t_events``, in the same order.
        cancel
            Event names whose cancellation roots follow the pending roots.

        Returns
        -------
        tuple[float, Array, bool] | None
            ``(t_event, y_post, jumped)`` to resume integration from, where
            ``jumped`` is False when nothing changed the state (only queueing
            or cancelling delayed executions), or None if no event fired in
            this segment.

        """
        pending = pending or []
        cancel = cancel or []
        event_names = list(active.keys())
        t_event = float("inf")
        fired_idx = -1
        for i, t_arr in enumerate(res.t_events):
            if len(t_arr) > 0 and float(t_arr[0]) < t_event:
                t_event = float(t_arr[0])
                fired_idx = i

        if fired_idx == -1:
            return None

        y_at_event = np.array(res.y_events[fired_idx][0], dtype=float)
        get_dependent = self._get_dependent
        assert get_dependent is not None  # noqa: S101
        tie_atol = self.atol * _TIE_TRIGGER_ATOL_FACTOR
        args = get_dependent(t_event, y_at_event)
        args_start: dict[str, float] = get_dependent(t_seg_start, y_seg_start)

        n_model = len(event_names)
        winner_model = fired_idx < n_model
        cancelled = (
            {cancel[fired_idx - n_model - len(pending)]}
            if fired_idx >= n_model + len(pending)
            else set()
        )
        cancelled |= {
            name for name in cancel if not self._events[name].evaluate_condition(args)
        }
        if cancelled:
            self._pending = [p for p in self._pending if p.name not in cancelled]

        due = [
            p
            for p in pending
            if p.fire_time - t_event < tie_atol and p.name not in cancelled
        ]

        triggered = [event_names[fired_idx]] if winner_model else []
        for i, name in enumerate(event_names):
            if winner_model and i == fired_idx:
                continue
            candidate = active[name]
            if abs(candidate.evaluate_trigger(args)) >= tie_atol:
                continue
            # Reject candidates whose declared direction is inconsistent
            # with the sign of their trigger at the segment start: e.g. a
            # "rising" event whose trigger was already positive at the
            # start of the segment is not undergoing a rising crossing here,
            # even though its value also happens to be near zero now.
            trigger_start = candidate.evaluate_trigger(args_start)
            if candidate.direction == "rising" and trigger_start > 0:
                continue
            if candidate.direction == "falling" and trigger_start < 0:
                continue
            triggered.append(name)

        y_post = y_at_event.copy()
        jumped = self._execute_instant(
            t_event, y_post, triggered, fired_names, suppressed_once, due=due
        )
        return t_event, y_post, jumped

    def _integrate_with_events(self, time_points: Array) -> Result[TimeCourse]:
        """Segment-restart integration loop with event handling.

        Parameters
        ----------
        time_points
            Requested output time points (monotonically increasing).

        Returns
        -------
        Result[TimeCourse]
            Concatenated trajectory across all segments.

        """
        t_end = float(time_points[-1])
        all_t: list[Array] = []
        all_y: list[Array] = []

        t_current = self.t0
        y_current = np.array(self.y0, dtype=float)
        fired_names = self._fired_names
        # Events suppressed for a short buffer window right after firing, to
        # avoid scipy re-detecting their (near-)zero trigger at the exact
        # restart point as a fresh crossing. Bounded rather than open-ended
        # so the event is re-armed shortly after and isn't lost for the rest
        # of the simulation when it is the only active event.
        suppressed_once: set[str] = set()

        y_t0 = self._fire_initial_events(t_current, y_current, suppressed_once)
        if y_t0 is not None:
            all_t.extend([np.array([t_current]), np.array([t_current])])
            all_y.extend([y_current[np.newaxis, :], y_t0[np.newaxis, :]])
            y_current = y_t0

        while t_current < t_end - 1e-12:
            # scipy never reports a root at the segment start, so pending
            # executions already due here (delay below the restart eps, fire
            # times closer together than eps, or carried over from a previous
            # call) fire now, at the effective time t_current.
            due = [
                p
                for p in self._pending
                if p.fire_time <= t_current + 1e-10 * max(t_end - t_current, 1.0)
            ]
            if due:
                y_due = y_current.copy()
                if self._execute_instant(
                    t_current, y_due, [], fired_names, suppressed_once, due=due
                ):
                    if not all_t:
                        all_t.append(np.array([t_current], dtype=float))
                        all_y.append(y_current[np.newaxis, :])
                    all_t.append(np.array([t_current], dtype=float))
                    all_y.append(y_due[np.newaxis, :])
                    y_current = y_due

            active = {
                name: ev
                for name, ev in self._events.items()
                if name not in fired_names and name not in suppressed_once
            }
            scipy_events = [self._build_scipy_event(ev) for ev in active.values()]
            pending = list(self._pending)
            scipy_events.extend(self._build_pending_root(p.fire_time) for p in pending)
            cancel = self._cancel_candidates()
            scipy_events.extend(
                self._build_cancel_root(self._events[n]) for n in cancel
            )

            is_buffer_step = bool(suppressed_once)
            seg_end = (
                min(t_end, t_current + 1e-6 * max(abs(t_current), 1.0))
                if is_buffer_step
                else t_end
            )

            # Requested output points falling inside this segment, always
            # bracketed by the segment's own start/end so scipy is asked to
            # actually integrate (and sample) the full segment - including a
            # bounded buffer sub-step, whose trajectory must still be
            # recorded so points requested inside that tiny window aren't
            # silently dropped from the output.
            mask = (time_points > t_current) & (time_points <= seg_end)
            seg_eval = time_points[mask]
            if not is_buffer_step and len(seg_eval) == 0:
                break
            if len(seg_eval) == 0 or seg_eval[0] != t_current:
                seg_eval = np.concatenate([[t_current], seg_eval])
            if seg_eval[-1] != seg_end:
                seg_eval = np.concatenate([seg_eval, [seg_end]])

            seg_t_start, seg_y_start = t_current, y_current

            import scipy.integrate as spi  # noqa: PLC0415

            res = spi.solve_ivp(
                fun=cancellable(self.rhs),
                y0=tuple(y_current),
                t_span=(t_current, seg_end),
                t_eval=seg_eval,
                events=scipy_events or None,
                jac=self.jacobian,
                atol=self.atol,
                rtol=self.rtol,
                method=self.method,
            )
            if not res.success and res.status != 1:
                return Result(IntegrationFailure())

            t_seg = np.array(res.t, dtype=float)
            y_seg = np.array(res.y, dtype=float).T

            start = 1 if all_t else 0
            if len(t_seg) > start:
                all_t.append(t_seg[start:])
                all_y.append(y_seg[start:])

            if is_buffer_step and res.status != 1:
                # No (non-suppressed) event fired inside the buffer
                # window: re-arm and retry from here with the real
                # segment end.
                t_current = float(res.t[-1])
                y_current = np.array(res.y[:, -1], dtype=float)
                suppressed_once = set()
                continue

            if res.status != 1:
                break

            fired = self._apply_tied_events(
                active,
                res,
                fired_names,
                suppressed_once,
                t_seg_start=seg_t_start,
                y_seg_start=seg_y_start,
                pending=pending,
                cancel=cancel,
            )
            if fired is None:
                break
            t_event, y_post, jumped = fired

            # Advance slightly past t_event so time-based triggers (t - t0 = 0
            # at restart) are not immediately re-detected as crossings.
            eps = 1e-10 * max(t_end - t_event, 1.0)

            # Record discontinuity: post-assignment state at event time.
            # A trigger that only queued delayed executions has no jump, so
            # it gets no row - unless this restart ends the loop, where the
            # row stands in for the t_end point and carries t0/y0 forward.
            if jumped or t_event + eps >= t_end - 1e-12:
                all_t.append(np.array([t_event], dtype=float))
                all_y.append(y_post[np.newaxis, :])

            t_current = t_event + eps
            y_current = y_post

        if not all_t:
            return Result(IntegrationFailure())

        t_final = np.concatenate(all_t)
        y_final = np.concatenate(all_y)

        self.t0 = float(t_final[-1])
        self.y0 = tuple(float(v) for v in y_final[-1])

        return Result(TimeCourse(time=t_final, values=y_final))

    def integrate(
        self,
        *,
        t_end: float,
        steps: int | None = None,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system.

        Parameters
        ----------
        t_end
            Terminal time point for the integration.
        steps
            Number of steps for the integration.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        steps = 100 if steps is None else steps + 1
        return self.integrate_time_course(
            time_points=np.linspace(self.t0, t_end, steps, dtype=float)
        )

    def integrate_time_course(
        self,
        *,
        time_points: ArrayLike,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system over a time course.

        Parameters
        ----------
        time_points
            Time points for the integration.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        time_points = np.asarray(time_points, dtype=float)

        if self._events:
            if time_points[0] != self.t0:
                time_points = np.concatenate([[self.t0], time_points])
            return self._integrate_with_events(time_points)

        if time_points[0] != self.t0:
            time_points = np.insert(time_points, 0, self.t0)

        import scipy.integrate as spi  # noqa: PLC0415

        res = spi.solve_ivp(
            fun=cancellable(self.rhs),
            y0=self.y0,
            t_span=(time_points[0], time_points[-1]),
            t_eval=time_points,
            jac=self.jacobian,
            atol=self.atol,
            rtol=self.rtol,
            method=self.method,
        )

        if res.success:
            t = np.atleast_1d(np.array(res.t, dtype=float))
            y = np.atleast_2d(np.array(res.y, dtype=float).T)

            self.t0 = t[-1]
            self.y0 = y[-1]
            return Result(TimeCourse(time=t, values=y))
        return Result(IntegrationFailure())

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
        step_size: int = 100,
        max_steps: int = 1000,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system to steady state.

        Parameters
        ----------
        tolerance
            Tolerance for determining steady state.
        rel_norm
            Whether to use relative normalization.
        oscillation_detector
            Callable that analyses each trajectory segment and returns an
            :class:`~mxlpy.types.OscillationDetected` exception when
            oscillatory behaviour is found, or ``None`` otherwise.  Pass
            :func:`detect_oscillations` (autocorrelation-based) or
            :func:`detect_oscillations_scipy` (peak-finding) to enable detection.
            Default: :func:`no_oscillation_detection` (disabled).
        step_size
            Step size for the integration (default: 100).
        max_steps
            Maximum number of steps for the integration (default: 1,000).

        Returns
        -------
        Result[TimeCourse]
            Integration result containing the steady-state time and values.

        """
        if self._pending or any(ev.is_delayed for ev in self._events.values()):
            # The steady-state loop doesn't handle the pending queue, and a
            # re-firing delayed event would never drain it.
            msg = "simulate_to_steady_state does not support delayed events"
            raise NotImplementedError(msg)
        # reset() restores y0/t0 for the steady-state search, but must not
        # un-fire `once` events - that guarantee is Simulator-lifetime
        # state, only meant to be cleared by an explicit reset() call from the
        # caller, not as a side effect of this internal one.
        # The search restarts at t0 from the initial state, so the initial-
        # time events fire again there (reset() clears _t0_done).
        fired_names = self._fired_names
        self.reset()
        self._fired_names = fired_names

        if self._events:
            return self._integrate_to_steady_state_with_events(
                tolerance=tolerance,
                rel_norm=rel_norm,
                oscillation_detector=oscillation_detector,
                step_size=step_size,
                max_steps=max_steps,
            )

        y1 = np.array(self.y0, dtype=float)
        t0 = self.t0

        for _ in range(max_steps):
            t_end = t0 + step_size
            import scipy.integrate as spi  # noqa: PLC0415

            res = spi.solve_ivp(
                fun=cancellable(self.rhs),
                y0=y1,
                t_span=(t0, t_end),
                method=self.method,
                atol=self.atol,
                rtol=self.rtol,
                jac=self.jacobian,
            )
            if not res.success:
                return Result(IntegrationFailure())

            y2 = res.y[:, -1]
            diff = (y2 - y1) / y1 if rel_norm else y2 - y1

            if np.linalg.norm(diff, ord=2) < tolerance:
                return Result(
                    TimeCourse(
                        time=np.array([t_end], dtype=float),
                        values=np.array([y2], dtype=float),
                    )
                )

            if oscillation_detector is not None:
                hist = res.y.T
                var_names = [str(i) for i in range(hist.shape[1])]
                if (
                    osc := oscillation_detector(hist, var_names, times=res.t)
                ) is not None:
                    return Result(osc)

            y1 = y2
            t0 = t_end

        return Result(NoSteadyState())

    def _integrate_to_steady_state_with_events(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None,
        step_size: int,
        max_steps: int,
    ) -> Result[TimeCourse]:
        """Steady-state search with event handling.

        Integrates in `step_size` increments, same as the event-free path.
        Any events that cross zero inside an increment are applied via the
        same segment-restart machinery as `_integrate_with_events` before the
        increment's endpoint is used for the convergence check, so a shutoff/
        dosing event mid-search is not silently skipped. `fired_names`
        persists across increments (not just within one) so a one-shot event
        stays fired for the rest of the search.
        """
        y1 = np.array(self.y0, dtype=float)
        t0 = self.t0
        fired_names = self._fired_names
        # Initial-time events fire before the first increment, whose buffer
        # window they then start.
        suppressed_t0: set[str] = set()
        y_t0 = self._fire_initial_events(t0, y1, suppressed_t0)
        if y_t0 is not None:
            y1 = y_t0

        for _ in range(max_steps):
            t_end = t0 + step_size
            t_current = t0
            y_current = y1.copy()
            hist_t: list[Array] = []
            hist_y: list[Array] = []
            # A buffer window must never survive past an increment boundary.
            suppressed_once: set[str] = suppressed_t0
            suppressed_t0 = set()

            while t_current < t_end - 1e-12:
                active = {
                    name: ev
                    for name, ev in self._events.items()
                    if name not in fired_names and name not in suppressed_once
                }
                scipy_events = [self._build_scipy_event(ev) for ev in active.values()]

                seg_end = (
                    min(t_end, t_current + 1e-6 * max(abs(t_current), 1.0))
                    if suppressed_once
                    else t_end
                )
                seg_t_start, seg_y_start = t_current, y_current

                import scipy.integrate as spi  # noqa: PLC0415

                res = spi.solve_ivp(
                    fun=cancellable(self.rhs),
                    y0=tuple(y_current),
                    t_span=(t_current, seg_end),
                    events=scipy_events or None,
                    jac=self.jacobian,
                    atol=self.atol,
                    rtol=self.rtol,
                    method=self.method,
                )
                if not res.success and res.status != 1:
                    return Result(IntegrationFailure())

                if seg_end < t_end and res.status != 1:
                    # No (non-suppressed) event fired inside the buffer
                    # window: re-arm and retry from here with the real
                    # increment end.
                    t_current = float(res.t[-1])
                    y_current = np.array(res.y[:, -1], dtype=float)
                    suppressed_once = set()
                    continue

                t_seg = np.array(res.t, dtype=float)
                y_seg = np.array(res.y, dtype=float).T
                hist_t.append(t_seg)
                hist_y.append(y_seg)
                t_current = float(t_seg[-1])
                y_current = y_seg[-1]

                if res.status != 1:
                    break

                fired = self._apply_tied_events(
                    active,
                    res,
                    fired_names,
                    suppressed_once,
                    t_seg_start=seg_t_start,
                    y_seg_start=seg_y_start,
                )
                if fired is None:
                    break
                t_event, y_post, _ = fired

                hist_t.append(np.array([t_event], dtype=float))
                hist_y.append(y_post[np.newaxis, :])

                eps = 1e-10 * max(t_end - t_event, 1.0)
                t_current = t_event + eps
                y_current = y_post

            y2 = y_current
            diff = (y2 - y1) / y1 if rel_norm else y2 - y1

            if np.linalg.norm(diff, ord=2) < tolerance:
                return Result(
                    TimeCourse(
                        time=np.array([t_end], dtype=float),
                        values=np.array([y2], dtype=float),
                    )
                )

            if oscillation_detector is not None:
                hist = np.concatenate(hist_y)
                times = np.concatenate(hist_t)
                var_names = [str(i) for i in range(hist.shape[1])]
                if (
                    osc := oscillation_detector(hist, var_names, times=times)
                ) is not None:
                    return Result(osc)

            y1 = y2
            t0 = t_end

        return Result(NoSteadyState())
