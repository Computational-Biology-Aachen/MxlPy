# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Scenarios as fit conditions: predictions and forward sensitivities.

A condition's scenario lowers to the ops of its `from` chain, root first,
with its own recorded run moved to the data's time points. The model is the
fit's copy of the condition, with the root's edits already applied and the
fitted values set; it is left with those values.

The ops run on `_ops.Executor` (#288 Phase 2a) with a derivative carrier:
values only (`NoDerivatives`) or forward sensitivities to the fitted names
(`ForwardCarrier`): a variable set by a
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
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy.analysis import _expr
from mxlpy.analysis._model import Ids
from mxlpy.analysis._ops import (
    Emit,
    Executor,
    ForwardCarrier,
    IntegrateTo,
    NoDerivatives,
    Restart,
    ScenarioFailed,
    TreeNode,
    _scenario_ops,
    protocol_ops,
)
from mxlpy.analysis._spec import Scenario
from mxlpy.analysis._switch_times import bind_durations, duration_number
from mxlpy.forward_sensitivities._core import (
    ForwardSensitivities,
    _output_names,
    _select_times,
    _setup,
)
from mxlpy.integrators import DefaultIntegrator
from mxlpy.integrators._events import event_parameters
from mxlpy.simulation import Simulation
from mxlpy.types import Result

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from numpy.typing import NDArray

    from mxlpy.analysis._ops import Checkpoint, DerivativeCarrier, DerivativeMode, Op
    from mxlpy.analysis._spec import Value
    from mxlpy.forward_sensitivities._core import _Setup
    from mxlpy.integrators.abstract import IntegratorType
    from mxlpy.types import Array, DynamicModel

__all__ = [
    "check_condition",
    "check_hidden_states",
    "check_parameters",
    "output_window",
    "overridden",
    "protocol_sensitivities",
    "run_sensitivities",
    "replaced",
    "sensitivities",
    "simulate",
    "start_offset",
]

_CACHE_SIZE = 64
# key -> (prefix, its final state, setup); the prefix is kept alive so its
# `id` in the key can't be reused by another scenario
_PREFIXES: OrderedDict[tuple[Any, ...], tuple[Scenario, Checkpoint, Any]] = (
    OrderedDict()
)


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
                    else float(sum(duration_number(step) for step in sim["steps"]))
                )
    return offset


def start_offset(s: Scenario) -> float:
    """Output time at which `s`'s own recorded run starts."""
    return 0.0 if s.from_ is None else _end_offset(s.from_)


def _sets(s: Scenario) -> Iterator[tuple[str, Value, bool]]:
    """(id, value, whether it's an initial value) of every set of the chain.

    Its own parameters and initial values, `pre` runs' and protocol steps'.
    """
    for c in s.chain():
        for k, v in c.parameters.items():
            yield k, v, False
        for k, v in c.initial.items():
            yield k, v, True
        for pre in c.pre:
            for k, v in pre.get("set", {}).items():
                yield k, v, False
            for step in pre.get("steps", []):
                for k, v in step["set"].items():
                    yield k, v, False
        if c.simulate is not None and c.simulate.get("kind") == "protocol":
            for step in c.simulate["steps"]:
                for k, v in step["set"].items():
                    yield k, v, False


def _set_names(s: Scenario) -> set[str]:
    """Names any op of the chain sets."""
    return {k for k, _, _ in _sets(s)}


def _set_parameters(s: Scenario, model: DynamicModel) -> list[str]:
    """Model parameters the chain of `s` sets (by constants or expressions)."""
    ids = Ids.of(model)
    parameters = set(model.get_parameter_names())
    return sorted(n for k in _set_names(s) if (n := ids.name(k)) in parameters)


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
    return [v for _, v, initial in _sets(s) if not initial]


def _parameter_refs(s: Scenario) -> set[str]:
    """Parameters the chain's parameter values are computed from.

    Their derivatives aren't carried through a parameter set from them.
    """
    return _refs(_parameter_values(s))


def overridden(s: Scenario) -> set[str]:
    """Model ids a scenario condition sets, so they aren't fitted in it."""
    return _set_names(s) | _edit_names(s)


def replaced(s: Scenario, model: DynamicModel) -> set[str]:
    """Parameters whose model value the chain of `s` replaces by an independent one.

    Set without reading them, or edited. A scaling like `k = 2 param.k` reads
    the model's value, so it doesn't replace it. `check_condition` accepts
    every other parameter with `differentiable=True`, whatever else is fitted.
    """
    ids = Ids.of(model)
    lost = {
        k
        for k, v, initial in _sets(s)
        if not initial and ids.id(k) not in {ids.id(r) for r in _refs([v])}
    }
    return {ids.name(k) for k in lost | _edit_names(s)}


def output_window(s: Scenario) -> tuple[float, float]:
    """First and last output time `s`'s recorded run can be simulated at.

    A time course goes on indefinitely, a protocol ends with its last step.
    """
    start = start_offset(s)
    if (steps := s.protocol) is not None:
        return start, start + float(sum(duration_number(step) for step in steps))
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
    With `differentiable` (derivatives through the op tree, #288 Phase 3a)
    the rule is `_relaxed_overlap`'s: expressions over fitted names are
    allowed.
    """
    who = f"Condition {name!r}" if label is None else label
    if differentiable:
        _relaxed_overlap(who, s, model, fitted)
        return
    _check_overlap(who, s, model, fitted, what="the fitted names {}", reads=True)


def _constant_sets(s: Scenario, fitted: set[str]) -> set[str]:
    """Ids the chain sets independently of the fitted ids `fitted`.

    A number, or an expression reading neither a fitted parameter
    (`param.<id>`) nor a variable (whose derivatives are carried).
    """

    def live(v: Value) -> bool:
        if isinstance(v, (int, float)):
            return False
        return any(
            not n.startswith("param.") or n.removeprefix("param.") in fitted
            for n in _expr.names(v)
        )

    return {k for k, v, _ in _sets(s) if not live(v)}


def _relaxed_overlap(
    who: str, s: Scenario, model: DynamicModel, fitted: set[str]
) -> None:
    """The overlap rule of differentiable levels (#288 Phase 3a).

    Scenario / protocol-step parameter values and `SetValues` values may be
    expressions over fitted parameters (as PEtab v2 targetValue
    expressions); their derivatives follow by the chain rule through ∂g/∂θ
    (`_model.value_gradient`). A set of a fitted name that doesn't depend on
    fitted names (a constant, or an expression reading neither fitted
    parameters nor variables) stays an error (θ would be silently dead), as
    do edits of fitted names; a fitted name set by an expression reading
    fitted names (e.g. a scaling `k = 2·param.k`) stays live and is allowed.
    """
    ids = Ids.of(model)
    given = {ids.id(k) for k in fitted}
    if both := sorted(given & {ids.id(k) for k in _constant_sets(s, given)}):
        msg = (
            f"{who}: its scenario sets the fitted names {both} to values that"
            " don't depend on fitted names"
        )
        raise ValueError(msg)
    if both := sorted(given & {ids.id(k) for k in _edit_names(s)}):
        msg = f"{who}: its scenario's edits change the fitted names {both}"
        raise ValueError(msg)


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
    """A scenario's own ops; edits of the root are already in the fit's model.

    The edits of its stages stay (relative to the fit's model): an `Edit`
    switches the structure, as in `analysis.execute`.
    """
    ops, _ = _scenario_ops(replace(s, edits=()) if s.from_ is None else s, ())
    return ops


def _at_stage_times(
    s: Scenario, ops: list[Op], times: Array, *, extend: bool = False
) -> list[Op]:
    """The ops of a chain of `stages`, recording at the output `times` within each stage.

    Every stage keeps its duration, and records its start and end besides
    the times inside (`_stage_chain` drops what wasn't asked for). Raises
    for times outside the chain; with `extend`, its last step runs on to a
    time after its end (finite differences at an end that moves: a row there
    belongs to that step).
    """
    times = np.unique(np.asarray(times, dtype=float))
    out = list(ops)
    start = offset = start_offset(s)
    run: list[int] = []
    last = max(i for i, op in enumerate(ops) if isinstance(op, Emit))
    for i, op in enumerate(ops):
        match op:
            case Restart():
                run = []
            case IntegrateTo():
                run.append(i)
            case Emit(keep=keep):
                steps = [cast(IntegrateTo, ops[j]) for j in run]
                end = float(steps[-1].t_end if keep is None else keep[-1])
                if extend and i == last and (reach := float(times[-1] - offset)) > end:
                    end = reach
                    steps[-1] = replace(steps[-1], t_end=end)
                # a time at a step's end is that end up to rounding
                ends = np.unique([0.0, end, *(step.t_end for step in steps)])
                local = times - offset
                inside = local[(local > 0) & (local < end)]
                inside = inside[~_select_times(inside, ends)]
                points = np.union1d(ends, inside)
                t_start = -1.0  # the first step records the start too
                for j, step in zip(run, steps, strict=True):
                    at = points[(points > t_start) & (points <= step.t_end)]
                    t_eval = tuple(float(t) for t in at)
                    out[j] = replace(step, steps=None, t_eval=t_eval)
                    t_start = step.t_end
                if keep is not None:
                    at = np.union1d([0.0, end], inside)
                    out[i] = replace(op, keep=tuple(float(t) for t in at))
                offset += end
    within = (times >= start) & (times <= offset)
    within |= _select_times(times, np.array([start, offset]))
    if not within.all():
        msg = (
            f"Scenario {s.name!r}: the times {times[~within].tolist()} are outside"
            f" its stages, which run from {start} to {offset}"
        )
        raise ValueError(msg)
    return out


###############################################################################
# Execution
###############################################################################


def _key(
    model: DynamicModel,
    prefix: Scenario,
    wrt: list[str] | None,
    integrator: IntegratorType,
    tolerance: float,
    *,
    rel_norm: bool,
    mode: DerivativeMode,
) -> tuple[Any, ...]:
    """The prefix cache key: a prefix's end differs by what it carries (`mode`)."""
    return (
        id(prefix),
        model._structure,  # noqa: SLF001
        # weights of hidden-state blocks change the prefix's trajectory too
        tuple(sorted(model.get_addressable_values().items())),
        tuple(sorted(model.get_initial_conditions().items())),
        None if wrt is None else tuple(wrt),
        repr(integrator),
        tolerance,
        rel_norm,
        mode,
    )


def _snapshot(carrier: DerivativeCarrier) -> Any:
    """What a carrier hands on from a prefix besides the checkpoint.

    The chain rows by parameter, as conditions continuing from the prefix
    compile their derivatives for their own set parameters too, and the
    output-time offset of moving step ends.
    """
    if isinstance(carrier, ForwardCarrier):
        assert carrier.s is not None  # noqa: S101
        setup = carrier.setup
        rows = dict(zip(setup.compiled_wrt, setup.chain, strict=True))
        return carrier.s, rows, carrier.branch_state()
    return None


def _resume_from(carrier: DerivativeCarrier, snapshot: Any) -> None:
    if isinstance(carrier, ForwardCarrier) and snapshot is not None:
        s, rows, state = snapshot
        setup = carrier.setup
        chain = np.array(
            [rows.get(k, np.zeros(len(carrier.wrt))) for k in setup.compiled_wrt]
        ).reshape(setup.chain.shape)
        carrier.s = s
        carrier.setup = replace(setup, chain=chain)
        carrier.resume(state)


def _execute_on_executor(
    model: DynamicModel,
    scenario: Scenario,
    times: Array | None,
    runner: Any,
    carrier: DerivativeCarrier,
    *,
    on_python: Callable[[str, str], None] | None = None,
) -> DerivativeCarrier:
    """Run a condition's chain on `_ops.Executor` with a derivative carrier (#288 Phase 2a).

    The chain runs on the fit's model itself (`in_place`), root first, with
    its own recorded run at the data's times; the model's parameter values
    are restored afterwards. The state (and carried derivatives) after the
    prefix is cached (`_PREFIXES`, keyed with the carrier's mode). Returns
    the carrier, which holds the recorded runs. Raises `ScenarioFailed` for
    a failed simulation.
    """
    integrator = getattr(runner, "integrator", None) or DefaultIntegrator
    executor = Executor(
        model,
        lambda _: integrator,
        carrier=carrier,
        in_place=True,
        on_python=on_python,
    )
    restore = dict(model.get_parameter_values())
    wrt = carrier.wrt if isinstance(carrier, ForwardCarrier) else None
    # expression durations at the current values (#288 Phase 3b); the cache
    # keys the given prefix, as the key's model values determine the binding
    given = scenario.chain()
    scenario = bind_durations({"": scenario}, model)[""]
    try:
        chain = scenario.chain()
        executor.prepare(_ops(chain[-1]))
        cp = executor.initial()
        if len(chain) > 1:
            prefix = given[-2]
            key = _key(
                model,
                prefix,
                wrt,
                integrator,
                float(getattr(carrier, "tolerance", 1e-6)),
                rel_norm=bool(getattr(carrier, "rel_norm", False)),
                mode=carrier.mode,
            )
            # (forward sensitivities of a prefix ending in another structure
            # are compiled for it: it reruns)
            hit = _PREFIXES.get(key)
            if (
                hit is not None
                and hit[0] is prefix
                and (not isinstance(carrier, ForwardCarrier) or not hit[1].structure)
            ):
                _PREFIXES.move_to_end(key)
                _, cp, snapshot = hit
                _resume_from(carrier, snapshot)
            else:
                for s in chain[:-1]:
                    executor.prepare(_ops(s))
                for s in chain[:-1]:
                    cp = executor.run(TreeNode(s, _ops(s)), cp, None, record=False)
                _PREFIXES[key] = (prefix, cp, _snapshot(carrier))
                if len(_PREFIXES) > _CACHE_SIZE:
                    _PREFIXES.popitem(last=False)
        retimed = _retimed(scenario, times)
        ops = _ops(retimed)
        if retimed.stages is not None and times is not None:
            ops = _at_stage_times(retimed, ops, times)
        executor.run(TreeNode(retimed, ops), cp, None, record=True)
    finally:
        current = model.get_parameter_values()
        model.update_parameters({k: v for k, v in restore.items() if current[k] != v})
    return carrier


@dataclass
class _EveryRun(NoDerivatives):
    """`NoDerivatives` keeping every recorded run (each stage of a chain), in order.

    Each with its output offset and the times it keeps (`Emit.keep`).
    """

    runs: list[tuple[Simulation, float, tuple[float, ...] | None]] = field(
        default_factory=list, repr=False
    )

    def emit(self, cp: Checkpoint, op: Emit) -> None:
        """Keep the run's `Simulation`, its output offset and kept times."""
        super().emit(cp, op)
        if self.recording:
            assert self.result is not None  # noqa: S101
            self.runs.append((*self.result, op.keep))


def _kept(
    variables: list[pd.DataFrame], keep: tuple[float, ...] | None
) -> list[NDArray[np.bool_]]:
    """Per segment, the rows a run keeps (all, without `keep`), as `Executor._output`.

    A kept time recorded twice (a step's end and the next step's start)
    keeps its first row, the step's end.
    """
    time = np.concatenate([v.index.to_numpy(dtype=float) for v in variables])
    mask = np.ones(len(time), dtype=bool)
    if keep is not None:
        mask &= ~pd.Index(time).duplicated(keep="first")
        mask &= _select_times(time, np.asarray(keep, dtype=float))
    return np.split(mask, np.cumsum([len(v) for v in variables])[:-1])


def _on_output_clock(
    sim: Simulation, offset: float, keep: tuple[float, ...] | None, *, steady: bool
) -> Simulation:
    """One run's `Simulation` at its kept times on the output clock, on its own model copy.

    Its outputs are computed on the run's own clock (from 0, as the run
    integrated; they may read time), then the rows it keeps (`keep`, as
    `Executor._output`) selected and shifted with its variables. On a copy,
    as computing them sets each segment's parameters in the model, which
    mustn't be the fit's working model.
    """
    own = Simulation(
        model=deepcopy(sim.model),
        raw_variables=list(sim.raw_variables),
        raw_parameters=list(sim.raw_parameters),
        args_fn=sim.args_fn,
    )
    args = own._compute_args()  # noqa: SLF001
    masks = (
        [np.ones(len(v), dtype=bool) for v in own.raw_variables]
        if steady
        else _kept(own.raw_variables, keep)
    )

    def shifted(df: pd.DataFrame, mask: NDArray[np.bool_]) -> pd.DataFrame:
        df = df.loc[mask].copy()
        if steady:
            df.index = pd.Index([0.0] * len(df), dtype=float)
        df.index = df.index + offset
        return df

    rows = [
        (shifted(v, m), shifted(a, m), p)
        for v, a, p, m in zip(
            own.raw_variables, args, own.raw_parameters, masks, strict=True
        )
        if m.any()
    ]
    return Simulation(
        model=own.model,
        raw_variables=[v for v, _, _ in rows],
        raw_parameters=[p for _, _, p in rows],
        raw_args=[a for _, a, _ in rows],
        args_fn=sim.args_fn,
    )


@dataclass(kw_only=True, slots=True)
class _StageChain(Simulation):
    """A chain's stages as one `Simulation`, each segment with its stage's model.

    Stages may differ in structure (edits), so each segment's columns are
    those its own stage's model computes, and the concatenated results have
    the union of them, NaN where a stage doesn't compute a column as such
    (e.g. a variable it clamps to a parameter) — as `analysis.execute`
    concatenates the stages' frames. `model` is the first stage's.
    """

    segment_models: list[Any] = field(default_factory=list, repr=False)

    def _select_data(
        self,
        dependent: list[pd.DataFrame],
        *,
        include_variables: bool = False,
        include_parameters: bool = False,
        include_derived_parameters: bool = False,
        include_derived_variables: bool = False,
        include_reactions: bool = False,
        include_surrogate_variables: bool = False,
        include_surrogate_fluxes: bool = False,
        include_readouts: bool = False,
        include_terms: bool = False,
    ) -> list[pd.DataFrame]:
        return [
            i.loc[
                :,
                m.get_arg_names(
                    include_time=False,
                    include_variables=include_variables,
                    include_parameters=include_parameters,
                    include_derived_parameters=include_derived_parameters,
                    include_derived_variables=include_derived_variables,
                    include_reactions=include_reactions,
                    include_surrogate_variables=include_surrogate_variables,
                    include_surrogate_fluxes=include_surrogate_fluxes,
                    include_readouts=include_readouts,
                    include_terms=include_terms,
                ),
            ]
            for i, m in zip(dependent, self.segment_models, strict=True)
        ]

    def get_combined(self, *, include_terms: bool = False) -> pd.DataFrame:
        """Each segment's variables and fluxes (and terms), concatenated."""
        parts = [
            self.get_variables(concatenated=False),
            self.get_fluxes(concatenated=False),
        ]
        if include_terms and self.model.get_term_names():
            parts.append(
                cast(
                    list[pd.DataFrame], self.get_term_contributions(concatenated=False)
                )
            )
        return pd.concat(
            [pd.concat(segment, axis=1) for segment in zip(*parts, strict=True)]
        )


def _stage_chain(runs: list[Simulation], times: Array | None = None) -> Simulation:
    """A chain's stages as one `Simulation`, as `analysis.execute` concatenates them.

    A later stage's first row (at the earlier stage's end) is dropped: the
    earlier stage's end row wins. With `times`, only the rows at those output
    times are kept. Columns are those of `_StageChain`.
    """
    if len(runs) == 1 and times is None:
        return runs[0]
    variables: list[pd.DataFrame] = []
    args: list[pd.DataFrame] = []
    parameters: list[dict[str, float]] = []
    models: list[Any] = []
    for i, run in enumerate(runs):
        for j, (v, a, p) in enumerate(
            zip(run.raw_variables, run.raw_args, run.raw_parameters, strict=True)
        ):
            rows = np.ones(len(v), dtype=bool)
            if i > 0 and j == 0:
                rows[:1] = False
            if times is not None:
                rows &= _select_times(v.index.to_numpy(dtype=float), times)
            if rows.any():
                variables.append(v.loc[rows])
                args.append(a.loc[rows])
                parameters.append(p)
                models.append(run.model)
    return _StageChain(
        model=runs[0].model,
        raw_variables=variables,
        raw_parameters=parameters,
        raw_args=args,
        segment_models=models,
    )


def _forward_chain(
    recorded: list[ForwardSensitivities], times: Array | None = None
) -> ForwardSensitivities:
    """A chain's stages' sensitivities as one, with the rows of `_stage_chain`."""
    if len(recorded) == 1 and times is None:
        return recorded[0]
    first, *later = recorded

    def joined(head: pd.DataFrame, tails: list[pd.DataFrame]) -> pd.DataFrame:
        df = pd.concat([head, *(t.iloc[1:] for t in tails)])
        if times is None:
            return df
        return df.loc[_select_times(df.index.to_numpy(dtype=float), times)]

    return ForwardSensitivities(
        simulated=joined(first.simulated, [r.simulated for r in later]),
        derivatives={
            k: joined(d, [r.derivatives[k] for r in later])
            for k, d in first.derivatives.items()
        },
        method=first.method,
    )


def _stage_times(scenario: Scenario, times: Array | None) -> Array | None:
    """The output times a chain of `stages` keeps (None: all it records)."""
    if scenario.stages is None or times is None:
        return None
    return np.asarray(times, dtype=float)


def _failure(e: ScenarioFailed) -> Exception:
    return e.cause if isinstance(e.cause, Exception) else e


def protocol_sensitivities(
    model: DynamicModel,
    protocol: pd.DataFrame,
    times: Array,
    wrt: list[str],
    integrator: IntegratorType | None,
    *,
    y0: dict[str, float] | None = None,
) -> Result[ForwardSensitivities]:
    """Forward sensitivities of a protocol time course over the op tree (#288 Phase 2c).

    The protocol lowers to `SetValues` + `IntegrateTo` per step
    (`_ops.protocol_ops`, a fresh IVP per step) and runs with a
    `ForwardCarrier` on `model` itself (its parameter values are restored),
    from `y0` or the model's initial values (then differentiating their
    initial assignments). Values and sensitivities are at `times` (those
    within the protocol). Lifts "protocol fits don't support forward
    sensitivities yet" (`fit._gradient.GradientResidual._forward_problem`).
    Raises if a model with events can't run in C (fits then use finite
    differences).
    """
    times = np.asarray(times, dtype=float)
    ops = protocol_ops(protocol, times)
    setup = _setup(
        model,
        list(wrt),
        _output_names(model),
        y0_from_model=y0 is None,
        displacement=1e-3,
        also=[
            *(k for k in protocol.columns if k in model.get_parameter_names()),
            *event_parameters(model),
        ],
    )
    keep = tuple(float(t) for t in times)
    return run_sensitivities(
        model, [*ops, Emit("protocol", keep)], setup, wrt, integrator, y0=y0
    )


def run_sensitivities(
    model: DynamicModel,
    ops: list[Op],
    setup: _Setup,
    wrt: list[str],
    integrator: IntegratorType | None,
    *,
    y0: dict[str, float] | None = None,
    tolerance: float = 1e-6,
    rel_norm: bool = False,
) -> Result[ForwardSensitivities]:
    """Forward sensitivities of one run of `ops` (ending in an `Emit`) on `model` itself.

    From `y0` or the model's initial values; its parameter values are restored.
    """
    carrier = ForwardCarrier(
        setup=setup, wrt=list(wrt), tolerance=tolerance, rel_norm=rel_norm
    )
    integrator = integrator or DefaultIntegrator
    node = TreeNode(Scenario(name="run"), [Restart(), *ops])
    executor = Executor(model, lambda _: integrator, carrier=carrier, in_place=True)
    start = executor.initial()
    if y0 is not None:
        start = replace(start, variables={**start.variables, **y0})
    restore = dict(model.get_parameter_values())
    try:
        executor.run(node, start, None, record=True)
    except ScenarioFailed as e:
        return Result(_failure(e))
    finally:
        current = model.get_parameter_values()
        model.update_parameters({k: v for k, v in restore.items() if current[k] != v})
    return Result(carrier.recorded[-1])


def _runner_steady_state(runner: Any) -> dict[str, Any]:
    return {
        "tolerance": float(getattr(runner, "tolerance", 1e-6)),
        "rel_norm": bool(getattr(runner, "rel_norm", False)),
    }


def simulate(
    model: DynamicModel, scenario: Scenario, times: Array | None, runner: Any
) -> Result[Simulation]:
    """The condition's recorded run at the data's `times` (None: steady-state data).

    Times are output times of the analysis, counting on from the scenario's
    `from` chain (mxl-schemas ADR 0016). Each stage of a chain of `stages`
    keeps its duration and runs on its own clock from 0, its rows shifted by
    the previous stages' ends, so `times` are read on the chain's cumulative
    clock: a stage records those within it, and a time outside every stage
    raises a ValueError. Without `times` every stage records its own time
    points. A time on a stage boundary belongs to the earlier stage (its end
    row; the later stage's first row is dropped), as in `analysis.execute`.
    PEtab v2 differs: there it belongs to the later period.
    """
    carrier = _EveryRun(**_runner_steady_state(runner))
    try:
        _execute_on_executor(model, scenario, times, runner, carrier)
    except ScenarioFailed as e:
        return Result(_failure(e))
    steady = (
        scenario.simulate is not None and scenario.simulate["kind"] == "steadyState"
    )
    return Result(
        _stage_chain(
            [
                _on_output_clock(sim, offset, keep, steady=steady)
                for sim, offset, keep in carrier.runs
            ],
            _stage_times(scenario, times),
        )
    )


def sensitivities(
    model: DynamicModel,
    scenario: Scenario,
    times: Array | None,
    wrt: list[str],
    runner: Any,
    *,
    on_python: Callable[[str, str], None] | None = None,
) -> Result[ForwardSensitivities]:
    """Values and forward sensitivities of the condition's recorded run.

    A chain of `stages` returns the rows `simulate` does, at `times` on its
    cumulative clock (a boundary belongs to the earlier stage). Raises if
    they can't be carried (e.g. Native can't compile the augmented system);
    fits then fall back to finite differences. `on_python`: `Executor`'s.
    """
    setup = _setup(
        model,
        list(wrt),
        _output_names(model),
        y0_from_model=True,
        displacement=1e-3,
        also=[*_set_parameters(scenario, model), *event_parameters(model)],
    )
    carrier = ForwardCarrier(setup=setup, wrt=list(wrt), **_runner_steady_state(runner))
    try:
        _execute_on_executor(
            model, scenario, times, runner, carrier, on_python=on_python
        )
    except ScenarioFailed as e:
        return Result(_failure(e))
    return Result(_forward_chain(carrier.recorded, _stage_times(scenario, times)))
