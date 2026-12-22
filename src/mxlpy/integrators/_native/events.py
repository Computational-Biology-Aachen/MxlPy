# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""A model's events in compiled code, run by mxl-solvers' `c/events.c`.

`lower_events` turns the event functions into the ones the C side calls (see
`OtEvents` in op_tree.h): values only, the C code owns queue, cascade, delays
and persistence. `compile_events` compiles and checks them, `event_gradients` the
derivatives sensitivities need, `integrate` runs one integration, with the rules
of `mxlpy.integrators._events`.

A trigger's sign decides whether its event fires. Where it changes is found
from its roots: a trigger built from `Min` / `Max`, `and` / `or` or conditions
gets one root per relation in it, as the solver's search needs a function that
crosses zero. Roots that are affine in time and read no state are solved
exactly and are stop times of the solver.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import sympy

from mxlpy.integrators._events import (
    LIMIT_MESSAGE,
    EventRows,
    EventState,
    Pending,
    cascade_message,
    model_events,
    row_parameters,
)
from mxlpy.integrators._native.lower import (
    Lowered,
    NativeLoweringError,
    content_key,
    events_fingerprint,
    lower_exprs,
)
from mxlpy.integrators.utils import check_states
from mxlpy.meta.source_tools import fn_to_sympy_expr
from mxlpy.types import Derived

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterator

    from mxlpy.types import Array, Event

__all__ = [
    "CompiledEvents",
    "compile_events",
    "event_gradients",
    "integrate",
    "register",
]

# op_tree.h
_RISING, _FALLING, _ONCE, _INITIAL = 1, 2, 4, 8
_NOT_PERSISTENT, _AT_EXECUTION, _PRIORITY, _DELAYED = 16, 32, 64, 128
_ROOT_TIME, _ROOT_STEP = 1, 2
# mxn_model_set_events' functions; the trigger's derivatives (4, 5) are unused
_SLOTS = 14
_SLOT = {
    "root": 0,
    "trigger": 3,
    "condition": 6,
    "delay": 7,
    "priority": 10,
    "assign": 11,
}
# the slots sensitivities differentiate: those of the gradient and of d/dt
_GRADIENTS = {"root": (1, 2), "delay": (8, 9), "assign": (12, 13)}
METHODS = {"Radau": 0, "LSODA": 1, "CVODE_BDF": 2, "CVODE_Adams": 3}
_NO_MEMORY = -101
_CASCADE, _LIMIT, _VALUE = -110, -111, -112

_TIME = sympy.Symbol("time")
_STEPS = (sympy.floor, sympy.ceiling, sympy.sign, sympy.Heaviside)
# Inlined triggers beyond this many operations keep one root
_MAX_OPS = 5_000
_CHECK_RTOL = 1e-8
_CHECK_STATES = 3


###############################################################################
# Lowering
###############################################################################


@dataclass(frozen=True)
class Layout:
    """The integer tables of `mxn_model_set_events`.

    `moving_steps`: events with a step root that reads more than time, whose
    crossing has no derivative.
    """

    flags: list[int]
    root_event: list[int]
    root_flags: list[int]
    assign_start: list[int]
    target: list[int]
    reads_start: list[int]
    reads: list[int]
    moving_steps: list[int]


def _expr(origin: str, fn: Any, args: list[Any]) -> Any:
    try:
        expr = fn_to_sympy_expr(fn, origin=origin, model_args=args)
    except Exception as e:
        msg = f"Native can't lower {origin}: {e!r}"
        raise NativeLoweringError(msg) from e
    if expr is None:
        msg = f"Native can't lower {origin}: its function can't be parsed"
        raise NativeLoweringError(msg)
    return sympy.sympify(expr)


def _is_boolean(e: Any) -> bool:
    return isinstance(e, sympy.logic.boolalg.Boolean) and not e.is_Symbol


def _symbols(names: list[str]) -> list[Any]:
    return [sympy.Symbol(k) for k in names]


def _number(origin: str, value: Any) -> Any:
    if isinstance(value, Derived):
        return _expr(origin, value.fn, _symbols(value.args))
    return sympy.Float(float(value))


def _true_side(ev: Event) -> int:
    return -1 if ev.direction == "falling" else 1


def _assignments(name: str, ev: Event) -> Iterator[Any]:
    """The values of `Event.apply_assignments`: a later one reads an earlier one's."""
    now: dict[str, Any] = {}
    for target, der in ev.assignments.items():
        args = [now.get(k, sympy.Symbol(k)) for k in der.args]
        now[target] = _expr(f"event {name!r}'s value of {target!r}", der.fn, args)
        yield now[target]


def _relations(e: Any) -> list[Any]:
    """Left minus right side of every relation in `e`."""
    rels = sorted(e.atoms(sympy.core.relational.Relational), key=str)
    return [r.lhs - r.rhs for r in rels]


def _is_step(e: Any, moving: set[Any]) -> bool:
    """Whether `e` only changes where a relation in it does."""
    rels = e.atoms(sympy.core.relational.Relational)
    if not any(r.free_symbols & moving for r in rels):
        return False
    rest = e.xreplace({r: sympy.Dummy() > 0 for r in rels})
    return not rest.free_symbols & moving


def _roots(e: Any, moving: set[Any]) -> list[Any]:
    """Functions one of which crosses zero wherever `e` changes its sign."""
    if _is_boolean(e) or _is_step(e, moving):
        found = _relations(e)
    elif isinstance(e, sympy.Min | sympy.Max):
        found = [r for a in e.args for r in _roots(a, moving)]
    elif isinstance(e, sympy.Piecewise):
        found = [r for _, c in e.args for r in _relations(c)]
        found += [r for a, _ in e.args for r in _roots(a, moving)]
    else:
        found = [e]
    return [r for r in dict.fromkeys(found) if r.free_symbols & moving]


def _root_flag(e: Any, variables: set[Any]) -> int:
    if e.has(*_STEPS):
        return _ROOT_STEP
    if e.free_symbols & variables or e.has(sympy.Piecewise, sympy.Min, sympy.Max):
        return 0
    slope = sympy.diff(e, _TIME)
    affine = not (
        _TIME in slope.free_symbols or slope.has(sympy.Derivative, sympy.Subs)
    )
    return _ROOT_TIME if affine else 0


def _inline(e: Any, body: list[tuple[str, Any]], arrays: set[str]) -> Any | None:
    """`e` over variables, parameters and time; None if that's too large or reads arrays."""
    for name, value in reversed(body):
        if (s := sympy.Symbol(name)) in e.free_symbols:
            e = e.xreplace({s: sympy.sympify(value)})
            if e.count_ops() > _MAX_OPS:
                return None
    return None if {str(s) for s in e.free_symbols} & arrays else e


def _reads(
    exprs: list[Any],
    body: list[tuple[str, Any]],
    arrays: set[str],
    index: dict[str, int],
) -> list[int]:
    """The variables and parameters `exprs` read, by index; all of them if that's unknown."""
    names: set[str] = set()
    for e in exprs:
        if (full := _inline(sympy.sympify(e), body, arrays)) is None:
            return list(index.values())
        names |= {str(s) for s in full.free_symbols}
    return sorted(index[k] for k in names & set(index))


def _flags(ev: Event) -> int:
    direction = {"rising": _RISING, "falling": _FALLING, "both": _RISING | _FALLING}
    return (
        direction[ev.direction]
        | _ONCE * ev.once
        | _INITIAL * ev.fire_at_initial_time
        | _NOT_PERSISTENT * (not ev.persistent_trigger)
        | _AT_EXECUTION * (ev.values_at == "execution")
        | _PRIORITY * (ev.priority is not None)
        | _DELAYED * ev.is_delayed
    )


def lower_events(model: Any) -> tuple[Layout, dict[str, Lowered]]:
    """The model's event functions, by slot, and their tables."""
    from mxlpy.meta._via_sym_repr import _normalized_symbolic_model  # noqa: PLC0415

    events = model_events(model)
    var_names = list(model.get_variable_names())
    names = var_names + list(model.get_addressable_names())
    index = {k: i for i, k in enumerate(names)}
    try:
        body = _normalized_symbolic_model(
            model, names[len(var_names) :], None, {}
        ).extended
    except Exception as e:
        msg = f"Native can't lower this model to symbolic form: {e!r}"
        raise NativeLoweringError(msg) from e
    arrays = set(getattr(model, "_data", None) or {})
    variables = set(_symbols(var_names))
    moving = variables | {_TIME}

    out: dict[str, list[Any]] = {k: [] for k in _SLOT}
    tables = Layout([], [], [], [0], [], [0], [], [])
    for i, (name, ev) in enumerate(events.items()):
        trigger = _expr(
            f"event {name!r}'s trigger", ev.trigger_fn, _symbols(ev.trigger_args)
        )
        if ev.condition is None:
            condition = (
                trigger
                if _is_boolean(trigger)
                else trigger < 0
                if _true_side(ev) < 0
                else trigger > 0
            )
            if _is_boolean(trigger) and _true_side(ev) < 0:
                condition = sympy.Not(trigger)
        else:
            condition = _number(f"event {name!r}'s condition", ev.condition)
            if not _is_boolean(condition):
                condition = sympy.Ne(condition, 0)
        full = _inline(trigger, body, arrays)
        roots = [trigger] if full is None else _roots(full, moving)
        for r in roots:
            out["root"].append(r)
            tables.root_event.append(i)
            flag = 0 if full is None else _root_flag(r, variables)
            tables.root_flags.append(flag)
            if flag == _ROOT_STEP and r.free_symbols - {_TIME}:
                tables.moving_steps.append(i)
        # Only its sign counts: a boolean is -1 or 1, a step's 0 is "not triggered"
        if _is_boolean(trigger):
            trigger = sympy.Piecewise((1, trigger), (-1, True))
        elif full is not None and _is_step(full, moving):
            trigger = sympy.Piecewise(
                (trigger, sympy.Ne(trigger, 0)), (-_true_side(ev), True)
            )
        out["trigger"].append(trigger)
        out["condition"].append(sympy.Piecewise((1, condition), (0, True)))
        out["delay"].append(_number(f"event {name!r}'s delay", ev.delay))
        out["priority"].append(
            _number(
                f"event {name!r}'s priority",
                0.0 if ev.priority is None else ev.priority,
            )
        )
        values = list(_assignments(name, ev))
        out["assign"] += values
        read = [trigger, *(out[k][-1] for k in ("condition", "delay", "priority"))]
        tables.reads.extend(_reads([*read, *values], body, arrays, index))
        tables.reads_start.append(len(tables.reads))
        tables.target.extend(index[k] for k in ev.assignments)
        tables.assign_start.append(len(tables.target))
        tables.flags.append(_flags(ev))
    slots = [
        k
        for k, v in out.items()
        if v
        and (k != "delay" or any(f & _DELAYED for f in tables.flags))
        and (k != "priority" or any(f & _PRIORITY for f in tables.flags))
    ]
    exprs = [[sympy.sympify(e) for e in out[k]] for k in slots]
    return tables, dict(zip(slots, lower_exprs(model, exprs), strict=True))


###############################################################################
# Compiling
###############################################################################


@dataclass
class CompiledEvents:
    """A model's compiled event functions by slot, and their tables.

    `gradients`: per differentiated slot the compiled derivatives by state and
    parameter, and by time (None: none of its outputs reads it); empty until
    `event_gradients`.
    """

    names: list[str]
    par_names: list[str]
    layout: Layout
    functions: dict[str, Any] = field(repr=False)
    gradients: dict[str, tuple[Any, Any | None]] = field(
        default_factory=dict, repr=False
    )


_CACHE: OrderedDict[Hashable, CompiledEvents] = OrderedDict()
_CACHE_SIZE = 32


def _check(compiled: CompiledEvents, model: Any, t: float, y0: Array) -> None:
    """Compare the compiled event functions with the Python ones, to catch lowering errors.

    States at which the Python functions fail are skipped.
    """
    from mxlpy.integrators._native.compiled import parameters  # noqa: PLC0415

    events = model_events(model)
    pars = parameters(model, compiled.par_names)

    def python(args: dict[str, float]) -> dict[str, list[float]]:
        trigger = []
        for ev in events.values():
            v = ev.evaluate_trigger(args)
            v = (1.0 if v else -1.0) if isinstance(v, bool | np.bool_) else float(v)
            trigger.append(v)
        return {
            "trigger": trigger,
            "condition": [float(ev.evaluate_condition(args)) for ev in events.values()],
            "delay": [ev.evaluate_delay(args) for ev in events.values()],
            "priority": [ev.evaluate_priority(args) or 0.0 for ev in events.values()],
            "assign": [
                float(v)
                for ev in events.values()
                for v in ev.apply_assignments(args).values()
            ],
        }

    for y in check_states(np.asarray(y0, dtype=float), _CHECK_STATES, seed=0):
        try:
            with np.errstate(all="ignore"):
                expected = python(model.get_dependent(t, y))
        except (ArithmeticError, ValueError):
            continue
        for slot, want in expected.items():
            if (fn := compiled.functions.get(slot)) is None:
                continue
            a = np.array(want)
            got = fn.eval_rows(np.array([t]), y[None, :], pars, len(a))[0]
            mask = np.isfinite(a) & np.isfinite(got)
            if slot == "trigger":
                mask &= a != 0  # a step's 0 is compiled to a side
            atol = _CHECK_RTOL * max(1.0, float(np.abs(a[mask]).max(initial=0.0)))
            if not np.allclose(got[mask], a[mask], rtol=_CHECK_RTOL, atol=atol):
                msg = f"Compiled event functions ({slot}) disagree with the model"
                raise NativeLoweringError(msg)


def compile_events(model: Any, backend: str, t: float, y0: Array) -> CompiledEvents:
    """The model's compiled events (holding Native's lock), cached like its right-hand side.

    Raises `NativeLoweringError` naming the event function that can't be compiled.
    """
    from mxlpy.integrators._native.compiled import backend_module  # noqa: PLC0415
    from mxlpy.integrators.int_native import _SHARED, _Entry, _share  # noqa: PLC0415

    key = (backend, events_fingerprint(model))
    if (hit := _CACHE.get(key)) is not None:
        _CACHE.move_to_end(key)
        return hit
    names = list(model_events(model))
    par_names = list(model.get_addressable_names())
    content = content_key(model, events=True)
    shared = None if content is None else ("events", backend, content)
    compiled: CompiledEvents | None = None
    entry = None if shared is None else _SHARED.get((*shared, "tables"))
    if entry is not None:
        # code another process compiled: names holds the tables and slots
        try:
            tables, slots = json.loads(entry.names[0])
            functions = {k: _SHARED[*shared, k].compiled for k in slots}  # type: ignore[misc,union-attr]
            compiled = CompiledEvents(names, par_names, Layout(**tables), functions)
            _check(compiled, model, t, y0)
        except Exception:  # noqa: BLE001
            compiled = None
    if compiled is None:
        layout, lowered = lower_events(model)
        module = backend_module(backend)
        functions = {k: module.compile_model(low) for k, low in lowered.items()}
        compiled = CompiledEvents(names, par_names, layout, functions)
        _check(compiled, model, t, y0)
        if shared is not None:
            for k, f in functions.items():
                _share((*shared, k), _Entry(backend, f.blob, par_names, _compiled=f))
            meta = json.dumps([vars(layout), list(functions)])
            _share((*shared, "tables"), _Entry(backend, b"", par_names, [meta]))
    _CACHE[key] = compiled
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return compiled


def _outputs(layout: Layout, slot: str) -> int:
    counts = {"root": len(layout.root_event), "assign": len(layout.target)}
    return counts.get(slot, len(layout.flags))


def event_gradients(model: Any, backend: str, compiled: CompiledEvents) -> None:
    """Add the derivatives of `compiled`'s functions, which sensitivities need.

    Checked against central differences. Raises `NativeUnsupported` if they
    can't be compiled, or if an event's time has no derivative.
    """
    from mxlpy.integrators._native import differentiate  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import (  # noqa: PLC0415
        CheckFailed,
        NativeUnsupported,
        _check_gradients,
        _checked_at,
        backend_module,
        cached,
        initial_values,
        parameters,
    )
    from mxlpy.integrators.int_native import _SHARED, _Entry, _share  # noqa: PLC0415

    if compiled.gradients:
        return
    if compiled.layout.moving_steps:
        names = [compiled.names[i] for i in compiled.layout.moving_steps]
        msg = f"the triggers of events {names} are steps in the state or a parameter"
        raise NativeUnsupported(msg)
    par_names = compiled.par_names
    slots = [k for k in _GRADIENTS if k in compiled.functions]
    content = content_key(model, events=True)

    def check(gradients: dict[str, tuple[Any, Any | None]]) -> None:
        for slot in slots:
            try:
                _check_gradients(
                    gradients[slot][0],
                    compiled.functions[slot],
                    n=len(model.get_variable_names()),
                    n_derived=_outputs(compiled.layout, slot),
                    theta=list(range(len(par_names))),
                    pars=parameters(model, par_names),
                    y0=initial_values(model),
                    at_y0=False,
                )
            except CheckFailed as e:
                msg = f"the compiled gradients of the events' {slot} functions disagree with the model"
                raise CheckFailed(msg) from e

    def load(key: Hashable) -> dict[str, tuple[Any, Any | None]] | None:
        """The functions another process compiled."""
        try:
            by_time = json.loads(cast(Any, _SHARED[key, "tables"]).names[0])
            found = {
                k: (
                    cast(Any, _SHARED[key, k, "grad"]).compiled,
                    cast(Any, _SHARED[key, k, "dt"]).compiled if k in by_time else None,
                )
                for k in slots
            }
            check(found)
        except Exception:  # noqa: BLE001
            return None
        return found

    def build() -> dict[str, tuple[Any, Any | None]]:
        key = None if content is None else ("event_gradients", backend, content)
        if key is not None and (found := load(key)) is not None:
            return found
        try:
            _, lowered = lower_events(model)
            module = backend_module(backend)
            theta = list(range(len(par_names)))
            gradients = {}
            for k in slots:
                by_time = differentiate.time_derivatives(lowered[k])
                gradients[k] = (
                    module.compile_model(differentiate.gradients(lowered[k], theta)),
                    None if by_time is None else module.compile_model(by_time),
                )
        except Exception as e:
            msg = f"the events can't be differentiated ({e})"
            raise NativeUnsupported(msg) from e
        check(gradients)
        if key is not None:
            for k, functions in gradients.items():
                for role, f in zip(("grad", "dt"), functions, strict=True):
                    if f is not None:
                        entry = _Entry(backend, f.blob, par_names, _compiled=f)
                        _share((key, k, role), entry)
            meta = json.dumps([k for k, (_, dt) in gradients.items() if dt is not None])
            _share((key, "tables"), _Entry(backend, b"", par_names, [meta]))
        return gradients

    compiled.gradients = cached(
        model,
        ("event_gradients", backend, events_fingerprint(model)),
        build,
        at=_checked_at(model, par_names),
    )


###############################################################################
# Running
###############################################################################


def register(
    call: Callable[[str, list[Any]], Any], handle: int, events: CompiledEvents
) -> None:
    """Attach the events to a model handle (`mxn_model_set_events`)."""
    fns = [0] * _SLOTS
    for slot, f in events.functions.items():
        fns[_SLOT[slot]] = f.address
    for slot, functions in events.gradients.items():
        for at, f in zip(_GRADIENTS[slot], functions, strict=True):
            fns[at] = 0 if f is None else f.address
    la = events.layout
    rc = int(
        call(
            "mxn_model_set_events",
            [
                ("i", handle),
                ("i", len(la.flags)),
                ("ints", la.flags),
                ("i", len(la.root_event)),
                ("ints", la.root_event),
                ("ints", la.root_flags),
                ("ints", la.assign_start),
                ("ints", la.target),
                ("ints", la.reads_start),
                ("ints", la.reads),
                ("ptrs", fns),
            ],
        )
    )
    if rc != 0:
        msg = f"the solver library refused the model's events (code {rc})"
        raise RuntimeError(msg)


def _pack(state: EventState, events: CompiledEvents) -> np.ndarray:
    """The state as `ot_event_state_get`'s doubles (events.h)."""
    names, la = events.names, events.layout
    pending = [p for p in state.pending if p.event in names]
    head: list[Any] = [
        state.t0_done,
        state.started,
        len(pending),
        *(k in state.fired for k in names),
        *(state.condition.get(k, True) for k in names),
        *(state.ignore.get(k, -math.inf) for k in names),
        *(state.ahead.get(k, 0) for k in names),
        *(state.trigger.get(k, math.nan) for k in names),
        *(k in state.overrides for k in events.par_names),
        *(state.overrides.get(k, 0.0) for k in events.par_names),
    ]
    for p in pending:
        i = names.index(p.event)
        slots = [0.0] * len(la.target)
        if p.values is not None:
            slots[la.assign_start[i] : la.assign_start[i + 1]] = p.values
        head += [i, p.fire, p.trigger, *slots]
    return np.array(head, dtype=float)


def _unpack(
    v: np.ndarray, events: CompiledEvents, model: Any, given: dict[str, float]
) -> EventState:
    names, la, own = events.names, events.layout, model_events(model)
    ne, np_ = len(names), len(events.par_names)
    tables = v[3 : 3 + 5 * ne].reshape(5, ne)
    at = 3 + 5 * ne
    is_set, value = v[at : at + np_], v[at + np_ : at + 2 * np_]
    overrides = {
        k: float(x)
        for k, s, x in zip(events.par_names, is_set, value, strict=True)
        if s != 0
    }
    pending = []
    for row in v[at + 2 * np_ :].reshape(int(v[2]), 3 + len(la.target)):
        i = int(row[0])
        slots = row[3:][la.assign_start[i] : la.assign_start[i + 1]]
        at_trigger = own[names[i]].values_at == "trigger"
        pending.append(
            Pending(
                names[i],
                float(row[1]),
                float(row[2]),
                tuple(map(float, slots)) if at_trigger else None,
            )
        )

    def table(k: int) -> dict[str, float]:
        return dict(zip(names, map(float, tables[k]), strict=True))

    return EventState(
        t0_done=bool(v[0]),
        started=bool(v[1]),
        fired={k for k, x in table(0).items() if x},
        condition={k: x != 0 for k, x in table(1).items()},
        ignore=table(2),
        ahead={k: int(x) for k, x in table(3).items()},
        trigger=table(4),
        overrides=overrides,
        given={k: given[k] for k in overrides},
        pending=pending,
    )


def integrate(
    model: Any,
    state: EventState,
    events: CompiledEvents,
    *,
    backend: str,
    rhs: Any,
    jacobian: Any | None,
    method: str,
    reuse_jacobian: bool,
    rtol: float,
    atol: float,
    nmax: int,
    y0: Array,
    pars: Array,
    t_out: Array,
    both_rows: bool,
) -> tuple[int, Array, EventRows]:
    """One integration with the model's events (holding Native's lock).

    Returns the solver's code (negative: it failed, `state` is unchanged), the
    state at the end and the rows, as `_events.integrate_with_events` (`both_rows`
    as in `EventState`, for this call). Raises
    what that raises for an endless cascade, too many events and invalid values.
    """
    from mxlpy.integrators._native.calls import pointers  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import library  # noqa: PLC0415
    from mxlpy.integrators._native.interrupt import interruptible  # noqa: PLC0415

    call = library(backend)
    n, n_p = len(y0), len(events.par_names)
    given = dict(zip(events.par_names, map(float, pars), strict=False))
    state.sync(given)
    y = np.array(y0, dtype=float)
    failed = EventRows(np.empty(0), np.empty((0, n)), [])
    none: list[Any] = [("i", 0), ("null", None)]
    handle = int(
        call(
            "mxn_model_add",
            [
                ("i", n),
                ("i", n_p),
                ("ptr", pointers([rhs], 1)[0]),
                ("ptr", 0 if jacobian is None else pointers([jacobian], 1)[0]),
                *none, ("ptr", 0), ("ptr", 0),
                *none,
                *none, ("null", None),
                ("i", 0), ("ptr", 0), ("ptr", 0),
            ],
        )
    )  # fmt: skip
    if handle < 0:
        msg = f"the solver library couldn't register the model (code {handle})"
        raise RuntimeError(msg)
    c_state = 0
    try:
        register(call, handle, events)
        c_state = int(call("mxn_event_state_new", [("i", handle)]))
        packed = _pack(state, events)
        if c_state == 0 or int(
            call(
                "mxn_event_state_set",
                [("ptr", c_state), ("doubles", packed), ("i", len(packed))],
            )
        ):
            msg = "the solver library refused the event state"
            raise RuntimeError(msg)
        with interruptible(backend):
            rc = int(
                call(
                    "mxn_integrate_events",
                    [
                        ("i", handle),
                        ("ptr", c_state),
                        ("i", METHODS[method]),
                        ("i", int(reuse_jacobian)),
                        ("d", rtol),
                        ("d", atol),
                        ("i", nmax),
                        ("out", y),
                        ("doubles", pars),
                        ("i", len(t_out)),
                        ("doubles", t_out),
                        ("i", int(both_rows)),
                    ],
                )
            )
        if rc == _CASCADE:
            raise RuntimeError(cascade_message())
        if rc == _LIMIT:
            raise RuntimeError(LIMIT_MESSAGE)
        if rc == _VALUE:
            msg = "Event delay must be finite and non-negative, and the values it assigns finite"
            raise ValueError(msg)
        if rc == _NO_MEMORY:
            raise MemoryError
        if rc < 0:
            return rc, y, failed
        t, x, p = np.empty(rc), np.empty(rc * n), np.empty(rc * n_p)
        call("mxn_event_rows_get", [("out", t), ("out", x), ("out", p)])
        after = np.empty(
            int(call("mxn_event_state_get", [("ptr", c_state), ("null", None)]))
        )
        call("mxn_event_state_get", [("ptr", c_state), ("out", after)])
    finally:
        call("mxn_event_rows_free", [])
        if c_state:
            call("mxn_event_state_free", [("ptr", c_state)])
        call("mxn_model_remove", [("i", handle)])
    new = _unpack(after, events, model, given)
    new.both_rows = state.both_rows
    vars(state).update(vars(new))
    targets = {k for ev in model_events(model).values() for k in ev.assignments}
    columns = [j for j, k in enumerate(events.par_names) if k in targets]
    rows_p = p.reshape(rc, n_p)[:, columns]
    names = [events.par_names[j] for j in columns]
    overrides = [
        {
            k: float(v)
            for k, v in zip(names, row, strict=True)
            if k in new.overrides and v != given[k]
        }
        for row in rows_p
    ]
    rows = EventRows(t, x.reshape(rc, n), row_parameters(overrides))
    return rc, y, cast(EventRows, rows)
