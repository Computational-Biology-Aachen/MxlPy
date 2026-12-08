# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Scenarios as fit conditions: predictions and forward sensitivities.

A condition's scenario lowers to the ops of its `from` chain, root first,
with its own recorded run moved to the data's time points. The model is the
fit's copy of the condition, with the root's edits already applied and the
fitted values set; it is left with those values.

Sensitivities to the fitted names are carried through the ops (Phase 2 of
#288 for adjoints, here for forward sensitivities): a variable set by a
scenario value gets the gradient of its expression, a steady state the
implicit-function-theorem solution with the conserved totals of the state it
started from, and every integration starts the augmented system from the
carried (x, S), compiled by Native where possible.

The state after a condition's prefix (its `from` chain) is cached by the
model's structure and values, so conditions continuing from the same prefix
run it once per objective evaluation.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mxlpy._planned import todo
from mxlpy.analysis import _expr
from mxlpy.analysis._model import Ids, evaluate_value
from mxlpy.analysis._ops import (
    Discard,
    Edit,
    Emit,
    EmitState,
    Executor,
    ForwardCarrier,
    IntegrateTo,
    Pop,
    Push,
    Restart,
    SetValues,
    ToSteadyState,
    TreeNode,
    _scenario_ops,
    protocol_ops,
)
from mxlpy.analysis._spec import Scenario
from mxlpy.forward_sensitivities._core import (
    ForwardSensitivities,
    _assemble,
    _chain_factors,
    _output_names,
    _resume,
    _select_times,
    _Setup,
    _setup,
    _steady_state_sensitivities,
    _values,
)
from mxlpy.integrators import DefaultIntegrator
from mxlpy.simulation import Simulation
from mxlpy.simulator import Simulator
from mxlpy.types import Result

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mxlpy.analysis._ops import DerivativeCarrier, DerivativeMode, Op
    from mxlpy.analysis._spec import Value
    from mxlpy.integrators.abstract import IntegratorType
    from mxlpy.types import Array, DynamicModel

__all__ = [
    "check_condition",
    "check_hidden_states",
    "check_parameters",
    "output_window",
    "overridden",
    "protocol_sensitivities",
    "sensitivities",
    "simulate",
    "start_offset",
    "unfittable",
]

_CACHE_SIZE = 64
# key -> (prefix, its final state, setup); the prefix is kept alive so its
# `id` in the key can't be reused by another scenario
_PREFIXES: OrderedDict[tuple[Any, ...], tuple[Scenario, _State, Any]] = OrderedDict()


###############################################################################
# Static checks
###############################################################################


def _end_offset(s: Scenario) -> float:
    """The output offset after `s`, see mxl-schemas ADR 0016."""
    offset = 0.0 if s.from_ is None else _end_offset(s.from_)
    runs = list(s.stages or ()) if s.stages is not None else []
    if s.stages is None and s.simulate is not None:
        runs = [{"simulate": s.simulate}]
    for run in runs:
        sim = run["simulate"]
        match sim["kind"]:
            case "timeCourse":
                offset += float(sim["tEval"][-1])
            case "protocol":
                offset += (
                    float(sim["tEval"][-1])
                    if sim.get("tEval") is not None
                    else float(sum(step["duration"] for step in sim["steps"]))
                )
    return offset


def start_offset(s: Scenario) -> float:
    """Output time at which `s`'s own recorded run starts."""
    return 0.0 if s.from_ is None else _end_offset(s.from_)


def _set_names(s: Scenario) -> set[str]:
    """Names any op of the chain sets."""
    out: set[str] = set()
    for c in s.chain():
        out |= set(c.parameters) | set(c.initial)
        for pre in c.pre:
            out |= set(pre.get("set", {}))
            out |= {k for step in pre.get("steps", []) for k in step["set"]}
        if c.simulate is not None and c.simulate.get("kind") == "protocol":
            out |= {k for step in c.simulate["steps"] for k in step["set"]}
    return out


def _edit_names(s: Scenario) -> set[str]:
    out: set[str] = set()
    for edit in s.chain()[0].edits:
        for key in (
            "addParameter",
            "clampVariable",
            "parameterToAssignment",
            "setAssignment",
            "setData",
        ):
            if key in edit:
                out.add(str(edit[key]))
    return out


def _refs(values: Iterable[Value]) -> set[str]:
    """Parameters (`param.<id>`) the expressions among `values` read."""
    out: set[str] = set()
    for v in values:
        if not isinstance(v, (int, float)):
            out |= {
                n.removeprefix("param.")
                for n in _expr.names(v)
                if n.startswith("param.")
            }
    return out


def _parameter_values(s: Scenario) -> list[Value]:
    """Every parameter value the chain sets: its own, `pre` runs' and protocol steps'."""
    out: list[Value] = []
    for c in s.chain():
        out += list(c.parameters.values())
        for pre in c.pre:
            out += list(pre.get("set", {}).values())
            out += [v for step in pre.get("steps", []) for v in step["set"].values()]
        if c.simulate is not None and c.simulate.get("kind") == "protocol":
            out += [v for step in c.simulate["steps"] for v in step["set"].values()]
    return out


def _parameter_refs(s: Scenario) -> set[str]:
    """Parameters the chain's parameter values are computed from.

    Their derivatives aren't carried through a parameter set from them.
    """
    return _refs(_parameter_values(s))


def overridden(s: Scenario) -> set[str]:
    """Model ids a scenario condition sets, so they aren't fitted in it."""
    return _set_names(s) | _edit_names(s)


def unfittable(s: Scenario, model: DynamicModel) -> set[str]:
    """Model names a condition with scenario `s` can't fit (see `check_condition`)."""
    ids = Ids.of(model)
    return {ids.name(k) for k in _set_names(s) | _edit_names(s) | _parameter_refs(s)}


def output_window(s: Scenario) -> tuple[float, float]:
    """First and last output time `s`'s recorded run can be simulated at.

    A time course goes on indefinitely, a protocol ends with its last step.
    """
    start = start_offset(s)
    if (steps := s.protocol) is not None:
        return start, start + float(sum(float(step["duration"]) for step in steps))
    return start, math.inf


def _check_overlap(
    who: str,
    s: Scenario,
    model: DynamicModel,
    names: Iterable[str],
    *,
    what: str,
    reads: bool,
) -> None:
    """Raise if the chain of `s` sets, edits or (with `reads`) computes values from `names`.

    `what` names them in messages, with `{}` for the sorted overlap.
    """
    ids = Ids.of(model)
    given = {ids.id(k) for k in names} | set(names)
    if not given:
        return
    checks = [
        (_set_names(s), "its scenario sets"),
        (_edit_names(s), "its scenario's edits change"),
    ]
    if reads:
        checks.append(
            (_parameter_refs(s), "its scenario computes parameter values from")
        )
    for found, verb in checks:
        if both := sorted(given & {ids.id(k) for k in found}):
            msg = f"{who}: {verb} {what.format(both)}"
            raise ValueError(msg)


def check_condition(
    name: str,
    s: Scenario,
    model: DynamicModel,
    fitted: set[str],
    *,
    label: str | None = None,
    differentiable: bool = False,
) -> None:
    """Raise if a scenario condition sets, edits or reads a fitted name.

    Fitted values are the same in every condition, so a scenario can't
    override them, and parameter values computed from them don't carry their
    derivatives (`Condition` itself rejects stages and pure prefixes).
    Initial expressions may read them: their derivatives are carried.
    `label` names the owner in messages (default: the condition `name`).
    With `differentiable` (planned, #294 Phase 3a) the rule is
    `_relaxed_overlap`'s: expressions over fitted names are allowed.
    """
    who = f"Condition {name!r}" if label is None else label
    if differentiable:
        todo(294, _relaxed_overlap(who, s, model, fitted))
    _check_overlap(who, s, model, fitted, what="the fitted names {}", reads=True)


def _constant_sets(s: Scenario) -> set[str]:
    """Ids the chain sets to a constant (number), not to an expression."""
    todo(294, s.chain())


def _relaxed_overlap(
    who: str, s: Scenario, model: DynamicModel, fitted: set[str]
) -> None:
    """The overlap rule of differentiable levels (#288 Phase 3a).

    Scenario / protocol-step parameter values and `SetValues` values may be
    expressions over fitted parameters (as PEtab v2 targetValue
    expressions); their derivatives follow by the chain rule through ∂g/∂θ
    (`_model.value_gradient`). A CONSTANT set over a fitted name stays an
    error (θ would be silently dead), as do edits of fitted names; a fitted
    name set by an expression reading fitted names (e.g. a scaling
    `k = 2·param.k`) stays live and is allowed.
    """
    ids = Ids.of(model)
    constants = {ids.id(k) for k in _constant_sets(s)}
    todo(294, who, constants & {ids.id(k) for k in fitted}, _edit_names(s))


def check_parameters(
    name: str, s: Scenario, model: DynamicModel, parameters: Iterable[str]
) -> None:
    """Raise if a scenario sets or edits a parameter its condition sets.

    The condition's parameters are set in the model before the scenario
    runs, so a scenario setting or editing them would silently override
    them. Reading them is fine: its expressions see the condition's values.
    """
    _check_overlap(
        name, s, model, parameters, what="the parameters {} it sets itself", reads=False
    )


def check_hidden_states(
    name: str, s: Scenario, model: DynamicModel, hidden: Iterable[str]
) -> None:
    """Raise if a scenario sets or edits hidden states whose h(0) is fitted.

    The fitted h(0) of an augmented fit (`fit_h0`) is where the chain's
    hidden states start, so a scenario setting or editing them would
    silently override it. Reading them is fine: their derivatives are carried.
    """
    _check_overlap(
        f"Condition {name!r}",
        s,
        model,
        hidden,
        what="the hidden states {}, whose h(0) is fitted (fit_h0)",
        reads=False,
    )


###############################################################################
# Lowering for a fit
###############################################################################


def _retimed(s: Scenario, times: Array | None) -> Scenario:
    """`s` recording at the data's (output) time points, or its steady state."""
    sim = s.simulate
    if sim is None or times is None or sim["kind"] == "steadyState":
        return s
    local = [float(t) for t in np.asarray(times, dtype=float) - start_offset(s)]
    if sim["kind"] == "protocol":
        return replace(s, simulate={**sim, "tEval": local})
    return replace(s, simulate={"kind": "timeCourse", "tEval": local})


def _ops(s: Scenario) -> list[Op]:
    """A scenario's own ops; edits of the root are already in the fit's model."""
    ops, _ = _scenario_ops(replace(s, edits=()) if s.from_ is None else s, ())
    return [op for op in ops if not isinstance(op, Edit)]


###############################################################################
# Execution
###############################################################################


@dataclass
class _State:
    offset: float
    t: float
    x: dict[str, float]
    s: Array | None
    stack: tuple[dict[str, float], ...] = ()


@dataclass
class _Sens:
    """What carrying sensitivities needs: the compiled derivatives and chain."""

    setup: _Setup
    wrt: list[str]


@dataclass
class _Run:
    model: DynamicModel
    integrator: IntegratorType
    tolerance: float
    rel_norm: bool
    ids: Ids
    sens: _Sens | None
    var_names: list[str]
    recording: bool = False
    simulator: Simulator[Any] | None = None
    recorded: list[tuple[pd.DataFrame, dict[str, pd.DataFrame]]] = field(
        default_factory=list
    )
    result: Simulation | None = None

    # Values ###################################################################

    def _set_parameters(self, values: Mapping[str, float]) -> None:
        current = self.model.get_parameter_values()
        if changed := {k: v for k, v in values.items() if current.get(k) != v}:
            self.model.update_parameters(changed)

    def _set(self, st: _State, op: SetValues) -> _State:
        params = self.model.get_parameter_values()
        parameters = {
            self.ids.name(k): evaluate_value(v, params, st.x, self.ids)
            for k, v in op.parameters.items()
        }
        x = dict(st.x)
        s = st.s
        if op.initialise:
            self._set_parameters(parameters)
            x = dict(self.model.get_initial_conditions())
            if self.sens is not None:
                _, chain, s0 = _chain_factors(
                    self.model,
                    self.sens.wrt,
                    y0_from_model=True,
                    displacement=1e-3,
                )
                self.sens.setup = replace(self.sens.setup, chain=chain)
                s = s0
        else:
            self._set_parameters(parameters)
        new = {
            self.ids.name(k): evaluate_value(v, params, st.x, self.ids)
            for k, v in op.variables.items()
        }
        if s is not None and new:
            # `init.` reads the state before the op, through its (for a
            # root: the initial values') sensitivities
            before = replace(st, s=s)
            s = s.copy()
            for k, v in op.variables.items():
                s[self.var_names.index(self.ids.name(k))] = self._row(v, params, before)
        x |= new
        return replace(st, x=x, s=s)

    def _row(self, value: Any, params: Mapping[str, float], st: _State) -> Array:
        """D (a scenario value) / d (fitted names), through the state's sensitivities."""
        assert self.sens is not None  # noqa: S101
        wrt = self.sens.wrt
        row = np.zeros(len(wrt))
        if isinstance(value, (int, float)):
            return row
        for ref in _expr.names(value):
            scope, _, id_ = ref.partition(".")
            name = self.ids.name(id_)
            base = (params if scope == "param" else st.x)[name]
            h = 1e-6 * max(abs(base), 1.0)

            def at(v: float, scope: str = scope, name: str = name) -> float:
                p = dict(params) | ({name: v} if scope == "param" else {})
                x = dict(st.x) | ({name: v} if scope == "init" else {})
                return evaluate_value(value, p, x, self.ids)

            g = (at(base + h) - at(base - h)) / (2 * h)
            if scope == "init":
                row += g * st.s[self.var_names.index(name)]  # type: ignore[index]
            elif name in wrt:
                row[wrt.index(name)] += g
        return row

    # Integration ##############################################################

    def _plain(self, st: _State, op: IntegrateTo | ToSteadyState) -> _State:
        if self.simulator is None:
            self.simulator = Simulator(
                self.model, y0=dict(st.x), integrator=self.integrator
            )
        sim = self.simulator
        match op:
            case IntegrateTo(t_eval=None, t_end=t_end, steps=steps):
                sim.simulate(t_end, steps=steps)
            case IntegrateTo(t_eval=t_eval):
                sim.simulate_time_course(np.asarray(t_eval, dtype=float))
            case ToSteadyState(tolerance=tol):
                sim.simulate_to_steady_state(
                    self.tolerance if tol is None else float(tol),
                    rel_norm=self.rel_norm,
                )
        if sim._errors or sim.variables is None:  # noqa: SLF001
            raise _Failed(sim._errors[0] if sim._errors else None)  # noqa: SLF001
        last = sim.variables[-1].iloc[-1]
        end = st.t if isinstance(op, ToSteadyState) else float(op.t_end)
        return replace(st, t=end, x={k: float(v) for k, v in last.items()})

    def _augmented(self, st: _State, op: IntegrateTo | ToSteadyState) -> _State:
        assert self.sens is not None  # noqa: S101
        assert st.s is not None  # noqa: S101
        setup = self.sens.setup
        x0 = np.array([st.x[k] for k in self.var_names], dtype=float)
        if isinstance(op, ToSteadyState):
            res = (
                Simulator(self.model, y0=dict(st.x), integrator=self.integrator)
                .simulate_to_steady_state(
                    self.tolerance if op.tolerance is None else float(op.tolerance),
                    rel_norm=self.rel_norm,
                )
                .get_result()
            )
            if isinstance(sim := res.value, Exception):
                raise _Failed(sim)
            last = sim.get_new_y0()
            x = np.array([last[k] for k in self.var_names], dtype=float)
            s = _steady_state_sensitivities(setup, x, st.s, st.t)
            if self.recording:
                self._record(np.array([st.t]), x[None, :], s[None, :, :], st)
            return replace(st, x=dict(zip(self.var_names, x, strict=True)), s=s)
        if op.t_eval is not None:
            times = np.asarray(op.t_eval, dtype=float)
        elif op.steps is not None:
            times = np.linspace(st.t, op.t_end, op.steps)
        else:
            times = np.array([op.t_end])
        out = _resume(
            self.model,
            setup,
            self.integrator,
            x0=x0,
            s0=st.s,
            t0=st.t,
            time_points=times,
        )
        if isinstance(out, Exception):
            raise _Failed(out)
        time, x, s = out
        if self.recording:
            self._record(time, x, s, st)
        return replace(
            st,
            t=float(op.t_end),
            x=dict(zip(self.var_names, x[-1], strict=True)),
            s=s[-1],
        )

    def _record(self, time: Array, x: Array, s: Array, st: _State) -> None:
        """One segment's values and sensitivities, at the segment's parameters."""
        assert self.sens is not None  # noqa: S101
        setup = self.sens.setup
        values = _values(
            self.model, pd.DataFrame(x, index=time, columns=self.var_names)
        )
        derivatives = _assemble(setup, self.sens.wrt, values, x, s)
        values.index = values.index + st.offset
        for d in derivatives.values():
            d.index = d.index + st.offset
        self.recorded.append((values, derivatives))

    # Ops ######################################################################

    def run(self, ops: Sequence[Op], st: _State, *, record: bool) -> _State:
        self.recording = record
        for op in ops:
            match op:
                case SetValues():
                    st = self._set(st, op)
                case Push():
                    st = replace(
                        st, stack=(*st.stack, dict(self.model.get_parameter_values()))
                    )
                case Pop():
                    self._set_parameters(st.stack[-1])
                    st = replace(st, stack=st.stack[:-1])
                case Restart():
                    self.simulator = None
                    self.recorded = []
                    st = replace(st, t=0.0)
                case IntegrateTo() | ToSteadyState():
                    st = (
                        self._plain(st, op)
                        if self.sens is None
                        else self._augmented(st, op)
                    )
                case Emit(keep=keep):
                    st = self._emit(st, keep, record=record)
                case Discard():
                    self.simulator = None
                    self.recorded = []
                case EmitState() | Edit():
                    pass
        return st

    def _emit(
        self, st: _State, keep: tuple[float, ...] | None, *, record: bool
    ) -> _State:
        """End a recorded run; the offset moves on to its last output time."""
        end = st.offset + (keep[-1] if keep is not None else st.t)
        if self.sens is not None:
            if record:
                self._finish_sensitivities(keep, st.offset)
            self.recorded = []
            return replace(st, offset=end)
        assert self.simulator is not None  # noqa: S101
        res = self.simulator.get_result()
        if isinstance(sim := res.value, Exception):
            raise _Failed(sim)
        if record:
            steady = keep is None and st.t == 0.0
            raw = []
            for segment in sim.raw_variables:
                df = segment.copy()
                if steady:
                    df.index = pd.Index([0.0] * len(df), dtype=float)
                df.index = df.index + st.offset
                raw.append(df)
            # Its lazy evaluation sets each segment's parameters in its model,
            # so it mustn't hold the fit's working model
            self.result = Simulation(
                model=deepcopy(sim.model),
                raw_variables=raw,
                raw_parameters=list(sim.raw_parameters),
                args_fn=sim.args_fn,
            )
        self.simulator = None
        return replace(st, offset=end)

    def _finish_sensitivities(
        self, keep: tuple[float, ...] | None, offset: float
    ) -> None:
        values = pd.concat([v for v, _ in self.recorded])
        derivatives = {
            k: pd.concat([d[k] for _, d in self.recorded]) for k in self.recorded[0][1]
        }
        # A step's end, not the next step's start (its outputs read the old
        # parameters), as `Simulator` records protocols
        mask = ~values.index.duplicated(keep="first")
        if keep is not None:
            mask &= _select_times(
                values.index.to_numpy(dtype=float), np.asarray(keep) + offset
            )
        self.sensitivities = ForwardSensitivities(
            simulated=values.loc[mask],
            derivatives={k: v.loc[mask] for k, v in derivatives.items()},
            method="forward",
        )


class _Failed(Exception):
    def __init__(self, cause: object) -> None:
        super().__init__(str(cause))
        self.cause = cause


def _key(
    run: _Run,
    prefix: Scenario,
    wrt: list[str] | None,
    *,
    mode: DerivativeMode | None = None,
) -> tuple[Any, ...]:
    if mode is not None:
        # #294: the key gains the derivative mode (none / forward / adjoint),
        # as a prefix's cached end differs by what it carries
        todo(294, mode)
    m = run.model
    return (
        id(prefix),
        m._structure,  # noqa: SLF001
        # weights of hidden-state blocks change the prefix's trajectory too
        tuple(sorted(m.get_addressable_values().items())),
        tuple(sorted(m.get_initial_conditions().items())),
        None if wrt is None else tuple(wrt),
        repr(run.integrator),
        run.tolerance,
        run.rel_norm,
    )


def _execute(
    model: DynamicModel,
    scenario: Scenario,
    times: Array | None,
    runner: Any,
    wrt: list[str] | None,
) -> _Run:
    integrator = getattr(runner, "integrator", None) or DefaultIntegrator
    sens = None
    if wrt is not None:
        setup = _setup(
            model,
            list(wrt),
            _output_names(model),
            y0_from_model=True,
            displacement=1e-3,
        )
        sens = _Sens(setup=setup, wrt=list(wrt))
    run = _Run(
        model=model,
        integrator=integrator,
        tolerance=float(getattr(runner, "tolerance", 1e-6)),
        rel_norm=bool(getattr(runner, "rel_norm", False)),
        ids=Ids.of(model),
        sens=sens,
        var_names=model.get_variable_names(),
    )
    restore = dict(model.get_parameter_values())
    try:
        chain = scenario.chain()
        st = _State(offset=0.0, t=0.0, x=dict(model.get_initial_conditions()), s=None)
        if len(chain) > 1:
            prefix = chain[-2]
            key = _key(run, prefix, wrt)
            if (hit := _PREFIXES.get(key)) is not None and hit[0] is prefix:
                _PREFIXES.move_to_end(key)
                _, st, setup = hit
                if sens is not None:
                    sens.setup = replace(sens.setup, chain=setup[1])
                run._set_parameters(setup[2])  # noqa: SLF001
            else:
                for s in chain[:-1]:
                    st = run.run(_ops(s), st, record=False)
                _PREFIXES[key] = (
                    prefix,
                    st,
                    (
                        None if sens is None else sens.setup.compiled_wrt,
                        None if sens is None else sens.setup.chain,
                        dict(model.get_parameter_values()),
                    ),
                )
                if len(_PREFIXES) > _CACHE_SIZE:
                    _PREFIXES.popitem(last=False)
        run.run(_ops(_retimed(scenario, times)), st, record=True)
    finally:
        model.update_parameters(
            {k: v for k, v in restore.items() if model.get_parameter_values()[k] != v}
        )
    return run


def _execute_on_executor(
    model: DynamicModel,
    scenario: Scenario,
    times: Array | None,
    runner: Any,
    carrier: DerivativeCarrier,
) -> tuple[Simulation | None, DerivativeCarrier]:
    """`_execute` on `_ops.Executor` with a derivative carrier (#288 Phase 2a).

    Replaces `_Run` (its `_set` / `_augmented` / `_record` / `run` become
    `ForwardCarrier`'s; `_plain` is `NoDerivatives`'), keeping the prefix
    cache (`_PREFIXES`, keyed with the carrier's mode) and the parameter
    restore of `_execute`. Behaviour-preserving: the first commit of 2a is a
    golden-equality test of every existing fit condition's residuals and
    forward S and of `analysis.execute` outputs, before vs after.
    """
    integrator = getattr(runner, "integrator", None) or DefaultIntegrator
    executor = Executor(model, lambda _: integrator, carrier=carrier)
    todo(294, executor, _ops(_retimed(scenario, times)))


def protocol_sensitivities(
    model: DynamicModel,
    protocol: pd.DataFrame,
    times: Array,
    wrt: list[str],
    runner: Any,
) -> Result[ForwardSensitivities]:
    """Forward sensitivities of a protocol time course over the op tree (#288 Phase 2c).

    The protocol lowers to `SetValues` + `IntegrateTo` per step
    (`_ops.protocol_ops`, a fresh IVP per step) and runs with a
    `ForwardCarrier`. Lifts "protocol fits don't support forward
    sensitivities yet" (`fit._gradient.GradientResidual._forward_problem`).
    Raises for models with events (fits then use finite differences).
    """
    ops = protocol_ops(protocol, times)
    setup = _setup(
        model, list(wrt), _output_names(model), y0_from_model=True, displacement=1e-3
    )
    carrier = ForwardCarrier(setup=setup, wrt=list(wrt))
    integrator = getattr(runner, "integrator", None) or DefaultIntegrator
    node = TreeNode(Scenario(name="protocol"), [Restart(), *ops, Emit("protocol")])
    executor = Executor(model, lambda _: integrator, carrier=carrier)
    todo(294, executor.execute([node]), carrier.recorded)


def simulate(
    model: DynamicModel, scenario: Scenario, times: Array | None, runner: Any
) -> Result[Simulation]:
    """The condition's recorded run at the data's `times` (None: steady-state data).

    Times are output times of the analysis, counting on from the scenario's
    `from` chain (mxl-schemas ADR 0016).
    """
    try:
        run = _execute(model, scenario, times, runner, None)
    except _Failed as e:
        cause = e.cause if isinstance(e.cause, Exception) else e
        return Result(cause)
    assert run.result is not None  # noqa: S101
    return Result(run.result)


def sensitivities(
    model: DynamicModel,
    scenario: Scenario,
    times: Array | None,
    wrt: list[str],
    runner: Any,
) -> Result[ForwardSensitivities]:
    """Values and forward sensitivities of the condition's recorded run.

    Raises if they can't be carried (e.g. Native can't compile the augmented
    system); fits then fall back to finite differences.
    """
    if getattr(model, "_events", None):
        msg = "the model has events"
        raise ValueError(msg)
    try:
        run = _execute(model, scenario, times, runner, wrt)
    except _Failed as e:
        cause = e.cause if isinstance(e.cause, Exception) else e
        return Result(cause)
    return Result(run.sensitivities)  # type: ignore[attr-defined]
