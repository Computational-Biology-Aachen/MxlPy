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
from mxlpy.integrators.utils import OscillationDetector, no_oscillation_detection
from mxlpy.types import ArrayLike, Event, IntegrationFailure, NoSteadyState, Result

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.types import Array, Rhs

# Tied-event trigger values are compared against `self.atol` scaled by this
# factor, rather than a fixed constant, so tightening/loosening the solver's
# own tolerance also tightens/loosens tie detection (default atol=1e-8 gives
# the same 1e-6 threshold used before this became configurable).
_TIE_TRIGGER_ATOL_FACTOR = 100


__all__ = [
    "Scipy",
]

_DIRECTION: dict[str, int] = {"rising": 1, "falling": -1, "both": 0}


class _PendingExecution(NamedTuple):
    """A triggered delayed event waiting for its fire time.

    ``updates`` are the assignment values computed from the trigger-time
    state; they are applied unchanged at ``fire_time`` (absolute model time).
    """

    fire_time: float
    trigger_time: float
    decl_index: int
    name: str
    updates: dict[str, float]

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
    # Names of non-persistent events that have already fired. Persists across
    # integrate()/integrate_time_course() calls (not just within one) so a
    # one-shot event stays fired across e.g. repeated Simulator.simulate()
    # calls in simulate_protocol().
    _fired_names: set[str] = field(default_factory=set)
    # Delayed-event executions triggered but not yet fired. Carried exactly
    # like _fired_names: kept across integrate()/simulate() calls and
    # integrator rebuilds, cleared only by reset().
    _pending: list[_PendingExecution] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Create copy of initial state."""
        self._y0_orig = self.y0

    def reset(self) -> None:
        """Reset the integrator."""
        self.t0 = 0
        self.y0 = self._y0_orig
        self._fired_names = set()
        self._pending = []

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

    def _fire_pending(self, due: list[_PendingExecution], y: Array) -> None:
        """Apply ``due`` pending executions to ``y`` in execution order and dequeue them."""
        for p in sorted(due, key=_PendingExecution.order):
            self._pending.remove(p)
            self._apply_updates(p.updates, y)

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
        state: a near-zero value there means it crossed at the same instant.
        A candidate is only accepted as tied if that crossing is actually
        consistent with its own declared ``direction`` (checked by comparing
        sign at the segment start against the near-zero value at the event) -
        otherwise a same-magnitude-but-wrong-direction event would be forced
        to fire even though scipy would never have reported it standalone.
        All tied events are then applied together via `Event.apply_assignments`,
        which chains through a shared ``args`` dict (later assignments see
        earlier ones' new values); tied events are applied in declaration
        order (not the arbitrary order scipy happened to report the winning
        root in) so that chaining is deterministic and matches the order the
        user wrote them in.

        Pending delayed executions take part as pseudo-roots (appended after
        the model events in ``res.t_events``). Every pending execution due
        within the tie tolerance of the winning time is applied **first**, in
        ``(fire_time, trigger_time, decl_index)`` order; the model events'
        triggers are then re-checked, and their assignments computed, from
        the post-pending state. A tied model event with ``delay > 0`` is
        queued with its trigger-time values instead of being applied.

        Parameters
        ----------
        active
            Events considered for this segment, keyed by name.
        res
            The `scipy.integrate.solve_ivp` result for the segment.
        fired_names
            Names of one-shot events already fired; extended in place for any
            non-persistent event applied here.
        suppressed_once
            Names to suppress for a short buffer window after firing
            (floating-point hazard right at the restart point); extended in
            place for any persistent event applied here.
        t_seg_start
            Time at the start of this integration segment, used to determine
            each tied candidate's crossing direction.
        y_seg_start
            State at the start of this integration segment.
        pending
            Pending executions whose pseudo-roots follow the model events in
            ``res.t_events``, in the same order.

        Returns
        -------
        tuple[float, Array, bool] | None
            ``(t_event, y_post, jumped)`` to resume integration from, where
            ``jumped`` is False when the only thing that happened was queueing
            delayed executions (no state jump to record), or None if no event
            fired in this segment.

        """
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

        y_post = y_at_event.copy()
        due = [p for p in pending or [] if p.fire_time - t_event < tie_atol]
        if due:
            self._fire_pending(due, y_post)
            args: dict[str, float] = get_dependent(t_event, y_post)
        else:
            args = get_dependent(t_event, y_at_event)
        args_start: dict[str, float] = get_dependent(t_seg_start, y_seg_start)

        # Without due pending executions the winner is a model event and is
        # applied unconditionally (as before delays existed); after pending
        # executions changed the state, every model event - winner included -
        # is re-checked against the post-pending state.
        tied_idxs = set() if due else {fired_idx}
        for i, name in enumerate(event_names):
            if i == fired_idx and not due:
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
            tied_idxs.add(i)

        jumped = bool(due)
        decl_names = list(self._events)
        for idx in sorted(tied_idxs):
            name = event_names[idx]
            fired_event = active[name]
            updates = fired_event.apply_assignments(args)
            if fired_event.delay > 0:
                self._pending.append(
                    _PendingExecution(
                        fire_time=t_event + fired_event.delay,
                        trigger_time=t_event,
                        decl_index=decl_names.index(name),
                        name=name,
                        updates=updates,
                    )
                )
            else:
                self._apply_updates(updates, y_post)
                args.update(updates)
                jumped = True

            if fired_event.persistent:
                suppressed_once.add(name)
            else:
                fired_names.add(name)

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
                if not all_t:
                    all_t.append(np.array([t_current], dtype=float))
                    all_y.append(y_current[np.newaxis, :])
                y_current = y_current.copy()
                self._fire_pending(due, y_current)
                all_t.append(np.array([t_current], dtype=float))
                all_y.append(y_current[np.newaxis, :])

            active = {
                name: ev
                for name, ev in self._events.items()
                if name not in fired_names and name not in suppressed_once
            }
            scipy_events = [self._build_scipy_event(ev) for ev in active.values()]
            pending = list(self._pending)
            scipy_events.extend(self._build_pending_root(p.fire_time) for p in pending)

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
                fun=self.rhs,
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
            fun=self.rhs,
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
        if self._pending or any(ev.delay > 0 for ev in self._events.values()):
            # The steady-state loop doesn't handle the pending queue, and a
            # re-firing delayed event would never drain it.
            msg = "simulate_to_steady_state does not support delayed events"
            raise NotImplementedError(msg)
        # reset() restores y0/t0 for the steady-state search, but must not
        # un-fire non-persistent events - that guarantee is Simulator-lifetime
        # state, only meant to be cleared by an explicit reset() call from the
        # caller, not as a side effect of this internal one.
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
                fun=self.rhs,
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

        for _ in range(max_steps):
            t_end = t0 + step_size
            t_current = t0
            y_current = y1.copy()
            hist_t: list[Array] = []
            hist_y: list[Array] = []
            # A buffer window must never survive past an increment boundary.
            suppressed_once: set[str] = set()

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
                    fun=self.rhs,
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
