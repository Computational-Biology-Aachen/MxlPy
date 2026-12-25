# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Staged training of hidden-state blocks (#229).

`augmented_time_course` starts at the fitted mechanistic optimum and trains a
model's hidden-state blocks (`KineticModelBuilder.add_hidden_states`) through
the regular joint fits:

1. scale the blocks along the mechanistic trajectory: inputs by their RMS,
   and the terms of additive blocks by the RMS of their target's mechanistic
   value (a rate for variable targets), so the weights are dimensionless
   (relative terms already are);
2. fit the weights only, with Normal(0, `weight_prior_scale`) priors and a
   smooth penalty on the corrections, so the mechanism keeps explaining as
   much as it can;
3. optionally refine the weights and the mechanistic parameters jointly.

The correction penalty is `correction_penalty * Σ (Δ / s)²` over the data
time points, Δ the contribution of a block to a target and s the RMS of the
target's mechanistic value: zero-valued pseudo-observations of the
contributions under the same Gaussian likelihood as the data
(`GaussianNll(noise)`).

Data sets measured in an analysis scenario (`fit.Condition(scenario=...)`)
run it with the scenario executor, for the scales as for the fits: their
`from` chain, `pre` runs and root edits included. Their fitted h(0)
belongs to the chain's root (see `augmented_time_course`).

References
----------
- Neural terms in mechanistic ODEs: Rackauckas et al. (2020). Universal differential
  equations for scientific machine learning. https://arxiv.org/abs/2001.04385
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from wadler_lindig import pformat

from mxlpy import fns
from mxlpy._computed_names import _check_not_computed
from mxlpy.analysis import _conditions
from mxlpy.analysis._model import apply_edits
from mxlpy.distributions import Normal
from mxlpy.fit._joint import _minimize_joint
from mxlpy.fit._problem import _joint, check_estimable, make_parts
from mxlpy.fit._single import _settings_for
from mxlpy.fit.abstract import Condition, as_conditions
from mxlpy.fit.callbacks import Callback, tagged
from mxlpy.fit.losses import GaussianNll, Noise, NoiseLike, _merge_noise, as_noise
from mxlpy.fit.penalties import PriorPenalty
from mxlpy.fit.residuals import predicted
from mxlpy.minimizers._scipy import LocalScipyMinimizer
from mxlpy.runners import default_runner
from mxlpy.simulation import _simulation_times
from mxlpy.simulator import Simulator
from mxlpy.types import InitialAssignment, Result

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy.analysis import Scenario
    from mxlpy.distributions import Prior
    from mxlpy.fit.abstract import JointFit
    from mxlpy.fit.penalties import Penalty
    from mxlpy.integrators import IntegratorType
    from mxlpy.minimizers.abstract import Bounds, LossFn, MinimizerProtocol
    from mxlpy.runners import DynamicRunner

__all__ = [
    "AugmentedFit",
    "augmented_protocol_time_course",
    "augmented_time_course",
]

from mxlpy.types import DynamicModel


@dataclass(kw_only=True)
class AugmentedFit:
    """Result of `augmented_time_course`.

    Attributes
    ----------
    model
        The augmented model with the fitted values. With `fit_h0` and several
        h(0) groups (data sets, or chain roots of scenario data sets), its
        hidden states start at the blocks' original `h0`; the data sets' own
        models are in `models`
    best_pars
        Fitted values by name: weights, the values of `p0` (refined or not,
        condition-specific names included), and the initial values of the
        hidden states if fitted (`{h}_0_{group}`, per data set or chain root)
    loss
        Negative log-likelihood of the data at the optimum, without the
        correction penalty and the priors
    stages
        The joint fits of the stages, `"weights"` and, if run, `"joint"`
    models
        The fitted model of every data set; for a scenario data set without
        its scenario's root edits (`analysis.execute` applies them)
    predictions
        Simulated data columns of every data set at its time points
    residuals
        Data minus predictions of every data set
    correction
        Contribution of every block to each of its targets over time, by
        data set (first index level) and time
    scales
        Scale of each block term: the RMS of its target's mechanistic value

    """

    model: DynamicModel
    best_pars: dict[str, float]
    loss: float
    stages: dict[str, JointFit]
    models: dict[str, DynamicModel]
    predictions: dict[str, pd.DataFrame]
    residuals: dict[str, pd.DataFrame]
    correction: pd.DataFrame
    scales: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


def _rms(values: Any) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    rms = math.sqrt(float(np.mean(arr**2))) if arr.size else 0.0
    return rms if rms > 0 else 1.0


def _simulate(
    model: DynamicModel,
    times: pd.Index,
    protocol: pd.DataFrame | None,
    integrator: IntegratorType | None,
) -> Any:
    """Simulation at the (sorted unique) data time points."""
    unique = _simulation_times(times)
    sim = Simulator(model, integrator=integrator)._one_row_per_time()  # noqa: SLF001
    if protocol is None:
        sim.simulate_time_course(unique)
    else:
        sim.simulate_protocol_time_course(protocol, unique)
    return sim.get_result().unwrap_or_err()


def _scenario_runner(
    model: DynamicModel,
    runner: DynamicRunner[Any, Any] | None,
    integrator: IntegratorType | None,
) -> Any:
    """Runner of scenario simulations: the fit's, with `integrator` if given."""
    base = default_runner(model) if runner is None else runner
    if integrator is None:
        return base
    if not is_dataclass(base) or "integrator" not in {f.name for f in fields(base)}:
        msg = (
            f"integrator= needs a runner with an `integrator` field, not "
            f"{type(base).__name__}: set the integrator in the runner instead"
        )
        raise TypeError(msg)
    return replace(cast(Any, base), integrator=integrator)


def _with_root_edits(model: DynamicModel, scenario: Scenario) -> DynamicModel:
    """`model` with the root edits of the scenario's chain (a copy if any).

    Unlike `fit._problem._edited`, edits the given model (e.g. with the h(0)
    parameters of a data set), not the problem's.
    """
    root = scenario.chain()[0]
    return apply_edits(model, root.edits, root.data)


def _run(
    model: DynamicModel,
    condition: Condition,
    protocol: pd.DataFrame | None,
    integrator: IntegratorType | None,
    runner: DynamicRunner[Any, Any] | None,
) -> Any:
    """Simulation of a data set at its (sorted unique) time points.

    A scenario data set runs its scenario (prefix, `pre` runs, root edits) on
    a copy of `model`; its times are output times of the analysis.
    """
    if (scenario := condition.scenario) is None:
        return _simulate(model, condition.data.index, protocol, integrator)
    return _conditions.simulate(
        _with_root_edits(deepcopy(model), scenario),
        scenario,
        _simulation_times(condition.data.index),
        _scenario_runner(model, runner, integrator),
    ).unwrap_or_err()


def _h0_groups(conditions: Mapping[str, Condition]) -> dict[str, str]:
    """The h(0) group of every data set: its scenario's chain root, else itself.

    Data sets continuing from the same root share the hidden states it
    starts with, so they share their fitted h(0).
    """
    roots: dict[str, Scenario] = {}
    out: dict[str, str] = {}
    for name, cond in conditions.items():
        if cond.scenario is None:
            out[name] = name
            continue
        root = cond.scenario.chain()[0]
        if roots.setdefault(root.name, root) is not root:
            msg = (
                f"Different scenarios named {root.name!r} start the chains of the "
                "data sets; their fitted h(0) would share a name"
            )
            raise ValueError(msg)
        out[name] = root.name
    plain = {k for k, c in conditions.items() if c.scenario is None}
    if clash := sorted(plain & set(roots)):
        msg = (
            f"Data sets {clash} are named like the root of a scenario chain; "
            "their fitted h(0) would share a name"
        )
        raise ValueError(msg)
    return out


def _block_terms(model: DynamicModel, blocks: Sequence[str]) -> list[str]:
    """Names of the target terms of `blocks`."""
    raw = model.get_raw_hidden_states(as_copy=False)
    return [f"{b}_{t}" for b in blocks for t in raw[b].targets]


def _condition_model(
    model: DynamicModel, condition: Condition, values: Mapping[str, float]
) -> DynamicModel:
    """A copy of the model with the settings of a condition.

    Its parameters, initial values and condition-specific names, which take
    their value from `values`.
    """
    part = deepcopy(model)
    if condition.parameters:
        part.update_addressable(dict(condition.parameters))
    if local := {k: values[v] for k, v in (condition.local or {}).items()}:
        part.update_addressable(local)
    if condition.y0:
        part.update_variables(dict(condition.y0))
    return part


def _scale_blocks(
    model: DynamicModel,
    blocks: Sequence[str],
    conditions: Mapping[str, Condition],
    protocols: Mapping[str, pd.DataFrame],
    integrator: IntegratorType | None,
    *,
    values: Mapping[str, float] | None = None,
    runner: DynamicRunner[Any, Any] | None = None,
) -> dict[str, float]:
    """Scales of the block terms along the mechanistic trajectory.

    Sets the input scales of `blocks` and the output scales of their additive
    targets. Returns the RMS of every target's mechanistic value. A scenario
    data set contributes its recorded run at the data's times.
    """
    raw = model.get_raw_hidden_states(as_copy=False)
    readouts = {w for b in blocks for w in raw[b].readout_names(b)}
    weights = model.get_weight_values()
    model.update_addressable(dict.fromkeys(readouts, 0.0))
    try:
        # Results are computed lazily with the parameters of the simulation,
        # so everything is read before the readout is restored
        args, rhs, fluxes = [], [], []
        for name, cond in conditions.items():
            sim = _run(
                _condition_model(model, cond, values or {}),
                cond,
                protocols.get(name),
                integrator,
                runner,
            )
            a = cast(
                pd.DataFrame,
                sim.get_args(
                    include_parameters=True,
                    include_derived_parameters=True,
                    include_readouts=True,
                    include_terms=True,
                ),
            )
            a["time"] = a.index.to_numpy(dtype=float)
            args.append(a)
            rhs.append(cast(pd.DataFrame, sim.get_right_hand_side()))
            if hasattr(sim, "get_fluxes"):
                fluxes.append(cast(pd.DataFrame, sim.get_fluxes()))
    finally:
        model.update_addressable({k: weights[k] for k in readouts})
    all_args = pd.concat(args)
    all_rhs = pd.concat(rhs)
    all_fluxes = pd.concat(fluxes) if fluxes else pd.DataFrame()
    scales: dict[str, float] = {}
    for b in blocks:
        block = raw[b]
        target_scales = {
            t: _rms(all_fluxes[t]) if t in all_fluxes else _rms(all_rhs[t])
            for t in block.targets
        }
        model.update_hidden_states(
            b,
            input_scales={
                i: _rms(all_args[i]) if i in all_args else 1.0 for i in block.inputs
            },
            output_scales=target_scales if block.mechanism.name == "additive" else None,
        )
        scales |= {f"{b}_{t}": s for t, s in target_scales.items()}
    return scales


def _local_h0(
    model: DynamicModel, blocks: Sequence[str], name: str
) -> dict[str, float]:
    """Make h(0) of `blocks` a parameter `{h}_0_{name}`, returns their values.

    `name` is a data set's, or the chain root's of scenario data sets.
    """
    out: dict[str, float] = {}
    raw = model.get_raw_hidden_states(as_copy=False)
    for b in blocks:
        for h in raw[b].state_names(b):
            par = f"{h}_0_{name}"
            out[par] = float(model.get_initial_conditions()[h])
            model.add_parameter(par, out[par])
            model.update_variable(h, InitialAssignment(fn=fns.constant, args=[par]))
    return out


def penalty_observations(
    data: pd.DataFrame,
    noise: Noise,
    scales: Mapping[str, float],
    correction_penalty: float,
) -> tuple[pd.DataFrame, Noise]:
    """The data with the correction penalty as pseudo observations, and their noise.

    Every block term (scale s, the RMS of its target's mechanistic value) is
    observed as zero at the data's time points with sigma s / sqrt(2
    penalty), so its Gaussian NLL is `penalty * Σ (Δ / s)²`.
    """
    observed = data.copy()
    for t in scales:
        observed[t] = 0.0
    merged = _merge_noise(
        noise,
        data,
        observed,
        {
            (slice(None), t): s / math.sqrt(2 * correction_penalty)
            for t, s in scales.items()
        },
    )
    return observed, merged


@dataclass(kw_only=True, eq=False)
class _Part:
    """One data set of the fits: its model, data with pseudo observations and loss.

    `model` is without the root edits of `scenario`, which every stage
    applies to its own copy.
    """

    name: str
    model: DynamicModel
    data: pd.DataFrame
    loss_fn: LossFn
    protocol: pd.DataFrame | None
    local: dict[str, str]
    scenario: Scenario | None = None


def _fit_stage(
    parts: Sequence[_Part],
    start: dict[str, float],
    *,
    runner: DynamicRunner[Any, Any] | None,
    minimizer: MinimizerProtocol,
    penalty: Penalty,
    bounds: Bounds | None,
    callback: Callback | None,
) -> Result[JointFit]:
    """Joint fit of `start` to all data sets.

    A condition-specific name (`Condition.local`) gives a model parameter of
    one data set the value of another fitted name.
    """
    residuals, sources = [], []
    for part in parts:
        model = deepcopy(part.model)
        if part.scenario is not None:
            model = _with_root_edits(model, part.scenario)
        names = set(model.get_addressable_names()) | set(model.get_variable_names())
        src = {k: k for k in start if k in names and k not in part.local} | {
            k: v for k, v in part.local.items() if v in start
        }
        sources.append(src)
        residuals.append(
            _settings_for(
                model,
                part.data,
                part.protocol,
                y0=None,
                scenario=part.scenario,
                runner=runner,
                loss_fn=part.loss_fn,
                postprocess_fn=None,
                standard_scale=False,
                names=list(src),
            )
        )
    return _minimize_joint(
        _joint(residuals, sources, start),
        parts=residuals,
        p0=start,
        minimizer=minimizer,
        bounds=bounds,
        prior=None,
        penalty=penalty,
        callback=callback,
    )


def _check_scenario_part(
    name: str,
    condition: Condition,
    model: DynamicModel,
    fitted: Sequence[str],
    hidden: Sequence[str],
    *,
    fit_h0: bool,
) -> None:
    """Raise if a data set's scenario sets or edits what the fits fit.

    The rule of the other scenario fits (`check_condition` with
    `differentiable`, #294): parameter values may be expressions over the
    fitted names (`p0`, weights, condition-specific names), whose derivatives
    follow by the chain rule; setting a fitted name to a value that doesn't
    depend on fitted names, or editing one, raises. With `fit_h0` it may not
    set or edit the hidden states whose h(0) is fitted. Root edits that can't
    be applied (e.g. clamping a block input) raise too.
    """
    scenario = cast("Scenario", condition.scenario)
    root = scenario.chain()[0]
    try:
        edited = _with_root_edits(model, scenario)
    except (KeyError, ValueError, TypeError) as e:
        msg = f"Condition {name!r}: the root edits of scenario {root.name!r} fail: {e}"
        raise ValueError(msg) from e
    names = set(edited.get_addressable_names()) | set(edited.get_variable_names())
    local = dict(condition.local or {})
    own = {k for k in fitted if k in names and k not in local}
    own |= {k for k, v in local.items() if v in fitted}
    _conditions.check_condition(name, scenario, edited, own, differentiable=True)
    if fit_h0:
        _conditions.check_hidden_states(name, scenario, edited, hidden)


def _noise_of(
    noise: NoiseLike | Mapping[str, Any], name: str, data_sets: Mapping[str, Any]
) -> Noise:
    """Noise of one data set: a mapping by data set name, or one for all."""
    if isinstance(noise, Mapping) and not isinstance(noise, pd.Series):
        if set(noise) <= set(data_sets):
            return as_noise(cast(NoiseLike, noise[name]))
        return as_noise(pd.Series(noise, dtype=float))
    return as_noise(cast(NoiseLike, noise))


def _augmented(
    model: DynamicModel,
    data: pd.DataFrame | Condition | Mapping[str, pd.DataFrame | Condition],
    protocol: pd.DataFrame | Mapping[str, pd.DataFrame] | None,
    *,
    p0: Mapping[str, float],
    noise: NoiseLike | Mapping[str, Any],
    blocks: Sequence[str] | None,
    weight_prior_scale: float,
    correction_penalty: float,
    joint_refinement: bool,
    fit_h0: bool,
    rescale: bool,
    minimizer: MinimizerProtocol | None,
    runner: DynamicRunner[Any, Any] | None,
    integrator: IntegratorType | None,
    bounds: Bounds | None,
    prior: Mapping[str, Prior] | None,
    callback: Callback | None,
) -> Result[AugmentedFit]:
    conditions = as_conditions(data)
    if not all(isinstance(c.data, pd.DataFrame) for c in conditions.values()):
        msg = "Hidden-state blocks are trained on time courses (DataFrames)"
        raise TypeError(msg)
    data_sets = {k: cast(pd.DataFrame, c.data) for k, c in conditions.items()}
    # scenario data sets run their scenario, the protocols are the others'
    plain = [k for k, c in conditions.items() if c.scenario is None]
    protocols = {k: c.protocol for k, c in conditions.items() if c.protocol is not None}
    if isinstance(protocol, pd.DataFrame):
        if not plain:
            msg = "The protocol is unused: every data set runs its scenario"
            raise ValueError(msg)
        protocols = dict.fromkeys(plain, protocol) | protocols
    elif protocol is not None:
        given = dict(protocol)
        if unknown := sorted(set(given) - set(data_sets)):
            msg = f"Protocols for unknown data sets {unknown}"
            raise KeyError(msg)
        if scenario := sorted(set(given) - set(plain)):
            msg = f"Data sets {scenario} run their scenario, they take no protocol"
            raise ValueError(msg)
        protocols = given | protocols
        if missing := sorted(set(plain) - set(protocols)):
            msg = f"No protocol for the data sets {missing}"
            raise KeyError(msg)
    if protocols and (missing := sorted(set(plain) - set(protocols))):
        msg = f"Some data sets have a protocol, but not {missing}"
        raise KeyError(msg)
    groups = _h0_groups(conditions) if fit_h0 else {}
    if refined := sorted(
        {k for c in conditions.values() for k in (c.parameters or {}) if k in p0}
    ):
        msg = f"Parameters set by a condition can't be refined: {refined}"
        raise ValueError(msg)
    # every data set's noise, so the shared checks of joint fits apply
    conditions = {
        k: replace(
            c,
            noise=_noise_of(noise, k, data_sets)
            if c.noise is None
            else as_noise(c.noise),
        )
        for k, c in conditions.items()
    }
    check_estimable(
        make_parts(model, conditions, None, y0=None, protocol=None), list(p0)
    )
    renamed = {v for c in conditions.values() for v in (c.local or {}).values()}
    model = deepcopy(model)
    raw = model.get_raw_hidden_states(as_copy=False)
    blocks = list(raw) if blocks is None else list(blocks)
    if not blocks:
        msg = "The model has no hidden-state blocks to train"
        raise ValueError(msg)
    if unknown := sorted(set(blocks) - set(raw)):
        msg = f"Unknown hidden-state blocks {unknown}"
        raise KeyError(msg)
    shared = {k: v for k, v in p0.items() if k not in renamed}
    _check_not_computed(model, shared)
    states = set(model.get_variable_names())
    if unknown := sorted(set(shared) - set(model.get_parameter_names()) - states):
        msg = (
            "p0 can only hold parameters, initial values and condition-specific "
            f"names, not {unknown}"
        )
        raise KeyError(msg)
    model.update_addressable({k: v for k, v in shared.items() if k not in states})
    model.update_variables({k: v for k, v in shared.items() if k in states})
    minimizer = (
        LocalScipyMinimizer(method="L-BFGS-B") if minimizer is None else minimizer
    )

    weights = [w for b in blocks for w in raw[b].weight_names(b)]
    hidden = [h for b in blocks for h in raw[b].state_names(b)]
    for name, cond in conditions.items():
        if cond.scenario is not None:
            _check_scenario_part(
                name,
                cond,
                _condition_model(model, cond, p0),
                [*p0, *weights],
                hidden,
                fit_h0=fit_h0,
            )

    terms = _block_terms(model, blocks)
    if rescale:
        scales = _scale_blocks(
            model, blocks, conditions, protocols, integrator, values=p0, runner=runner
        )
    else:
        scales = {
            f"{b}_{t}": float(s)
            for b in blocks
            for t, s in zip(raw[b].targets, raw[b].output_scales, strict=True)
        }

    parts: list[_Part] = []
    noises: dict[str, Noise] = {}
    local: dict[str, float] = {}
    # one model per chain root, so the data sets of a scenario chain share its
    # structure (and the cached state after their `from` prefix); a plain
    # data set's h(0) starts at its condition's y0
    roots: dict[str, DynamicModel] = {}
    for name, cond in conditions.items():
        if fit_h0 and cond.scenario is not None and groups[name] not in roots:
            roots[groups[name]] = deepcopy(model)
            local |= _local_h0(roots[groups[name]], blocks, groups[name])
    for name, df in data_sets.items():
        cond = conditions[name]
        if cond.scenario is not None and fit_h0:
            part = _condition_model(roots[groups[name]], cond, p0)
        else:
            part = _condition_model(model, cond, p0)
            if fit_h0:
                local |= _local_h0(part, blocks, name)
        observed = df.copy()
        data_noise = noises[name] = cast(Noise, cond.noise)
        if correction_penalty > 0:
            observed, data_noise = penalty_observations(
                df, data_noise, {t: scales[t] for t in terms}, correction_penalty
            )
        parts.append(
            _Part(
                name=name,
                model=part,
                data=observed,
                loss_fn=GaussianNll(data_noise),
                protocol=protocols.get(name),
                local=dict(cond.local or {}),
                scenario=cond.scenario,
            )
        )

    priors: dict[str, Prior] = dict(prior or {}) | {
        w: Normal(0.0, weight_prior_scale) for w in weights
    }
    values = (
        model.get_addressable_values()
        | model.get_initial_conditions()
        | {k: float(p0[k]) for k in renamed}
    )

    def stage(label: str, names: list[str]) -> Result[JointFit]:
        start = {k: float(values[k]) for k in names if k not in local} | {
            k: local[k] for k in names if k in local
        }
        return _fit_stage(
            parts,
            start,
            runner=runner,
            minimizer=minimizer,
            penalty=PriorPenalty({k: v for k, v in priors.items() if k in start}),
            bounds=bounds,
            callback=tagged(callback, label),
        )

    stages: dict[str, JointFit] = {}
    if isinstance(fit := stage("weights", weights + list(local)).value, Exception):
        return Result(fit)
    stages["weights"] = fit
    values |= {k: v for k, v in fit.best_pars.items() if k not in local}
    local |= {k: v for k, v in fit.best_pars.items() if k in local}
    if joint_refinement and p0:
        if isinstance(fit := stage("joint", [*p0, *weights, *local]).value, Exception):
            return Result(fit)
        stages["joint"] = fit
        values |= {k: v for k, v in fit.best_pars.items() if k not in local}
        local |= {k: v for k, v in fit.best_pars.items() if k in local}

    fitted = {k: float(values[k]) for k in [*p0, *weights]}
    model.update_addressable(
        {k: v for k, v in fitted.items() if k not in states and k not in renamed}
    )
    model.update_variables({k: v for k, v in fitted.items() if k in states})
    models: dict[str, DynamicModel] = {}
    predictions: dict[str, pd.DataFrame] = {}
    residuals: dict[str, pd.DataFrame] = {}
    corrections = []
    loss = 0.0
    for (name, df), s in zip(data_sets.items(), parts, strict=True):
        part = s.model
        names = set(part.get_addressable_names())
        part.update_addressable(
            {k: v for k, v in (fitted | local).items() if k in names}
            | {k: fitted[v] for k, v in s.local.items()}
        )
        part.update_variables({k: v for k, v in fitted.items() if k in states})
        models[name] = part
        sim = _run(part, conditions[name], protocols.get(name), integrator, runner)
        combined = predicted(sim, [*df.columns, *terms])
        prediction = combined.reindex(np.asarray(df.index, dtype=float)).loc[
            :, list(df.columns)
        ]
        prediction.index = df.index
        predictions[name] = prediction
        residuals[name] = df - prediction
        loss += GaussianNll(noises[name])(prediction, df)
        corrections.append(combined.loc[:, terms])
    correction = pd.concat(corrections, keys=list(data_sets), names=["data", "time"])
    if fit_h0 and len(set(groups.values())) == 1:
        # one h(0) group (data set or chain root): its h(0) is the model's
        group = next(iter(groups.values()))
        for b in blocks:
            block = model.get_raw_hidden_states(as_copy=False)[b]
            model.update_hidden_states(
                b, h0=[local[f"{h}_0_{group}"] for h in block.state_names(b)]
            )
    return Result(
        AugmentedFit(
            model=model,
            best_pars=fitted | local,
            loss=loss,
            stages=stages,
            models=models,
            predictions=predictions,
            residuals=residuals,
            correction=correction,
            scales=scales,
        )
    )


def augmented_time_course(
    model: DynamicModel,
    *,
    data: pd.DataFrame | Condition | Mapping[str, pd.DataFrame | Condition],
    p0: Mapping[str, float],
    noise: NoiseLike | Mapping[str, Any] = 1.0,
    blocks: Sequence[str] | None = None,
    weight_prior_scale: float = 0.1,
    correction_penalty: float = 1e-2,
    joint_refinement: bool = True,
    fit_h0: bool = False,
    rescale: bool = True,
    minimizer: MinimizerProtocol | None = None,
    runner: DynamicRunner[Any, Any] | None = None,
    integrator: IntegratorType | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    callback: Callback | None = None,
) -> Result[AugmentedFit]:
    """Train the hidden-state blocks of a model on time courses.

    See the module docstring for the stages. The model isn't modified.

    Examples
    --------
        >>> model.add_hidden_states("aug", n_hidden=1, targets=["S"],
        ...                         mechanism="additive")
        >>> res = fit.augmented_time_course(
        ...     model, data=data, p0=mechanistic_fit.best_pars, noise=0.05
        ... ).unwrap_or_err()
        >>> res.correction          # when and where dynamics were missing

    Parameters
    ----------
    model
        Model with hidden-state blocks
    data
        Time course, or time courses (or `fit.Condition`s with their own
        initial values, parameters, protocol, analysis scenario and noise)
        by data set name, all fitted jointly with the same weights.
        Parameters a condition sets can't be in `p0`. A condition's `local`
        names (e.g. `{"k1": "k1_mut"}`) give it its own value of a
        parameter. A scenario (timeCourse or protocol) runs its `from` chain,
        `pre` runs and root edits, for the scales as for the fits
    p0
        Fitted mechanistic parameters (and initial values), the start.
        Includes the values of the conditions' `local` names
    noise
        Measurement noise of the data: a `fit.Noise` or a standard deviation
        (scalar, per observable (Series or mapping) or per data point
        (DataFrame)), or a mapping of these by data set name. The noise of a
        `fit.Condition` takes precedence
    blocks
        Blocks to train, all by default; the weights of the others are fixed
    weight_prior_scale
        Standard deviation of the Normal(0, s) prior of every weight
    correction_penalty
        Weight of the penalty on the corrections, 0 for none
    joint_refinement
        Whether to refine weights and the values in `p0` jointly (skipped
        for an empty `p0`)
    fit_h0
        Whether to fit the initial values of the hidden states instead of
        starting at the blocks' `h0`: `{h}_0_{data set}` per data set, and
        `{h}_0_{root}` per chain root of scenario data sets, so data sets
        continuing from the same scenarios share it (the chain's scenarios
        may then not set or edit the hidden states)
    rescale
        Whether to set the blocks' input and output scales from the
        mechanistic trajectory first
    minimizer
        Minimizer, L-BFGS-B by default
    runner
        Runner of the fits, e.g. to choose the integrator and derivatives
    integrator
        Integrator of the simulations for the scales and the results (of a
        scenario data set: the runner's integrator replaced by it)
    bounds
        Bounds of the fitted values; weights default to signed bounds
    prior
        Priors of the values in `p0`, used in the joint refinement
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every stage, whose `start` is the stage, see `mxlpy.fit.callbacks`

    Returns
    -------
    Result[AugmentedFit]
        The fitted model, its values, the stages, the corrections and the
        per-data-set models, predictions and residuals

    """
    return _augmented(
        model,
        data,
        None,
        p0=p0,
        noise=noise,
        blocks=blocks,
        weight_prior_scale=weight_prior_scale,
        correction_penalty=correction_penalty,
        joint_refinement=joint_refinement,
        fit_h0=fit_h0,
        rescale=rescale,
        minimizer=minimizer,
        runner=runner,
        integrator=integrator,
        bounds=bounds,
        prior=prior,
        callback=callback,
    )


def augmented_protocol_time_course(
    model: DynamicModel,
    *,
    data: pd.DataFrame | Condition | Mapping[str, pd.DataFrame | Condition],
    protocol: pd.DataFrame | Mapping[str, pd.DataFrame],
    p0: Mapping[str, float],
    noise: NoiseLike | Mapping[str, Any] = 1.0,
    blocks: Sequence[str] | None = None,
    weight_prior_scale: float = 0.1,
    correction_penalty: float = 1e-2,
    joint_refinement: bool = True,
    fit_h0: bool = False,
    rescale: bool = True,
    minimizer: MinimizerProtocol | None = None,
    runner: DynamicRunner[Any, Any] | None = None,
    integrator: IntegratorType | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    callback: Callback | None = None,
) -> Result[AugmentedFit]:
    """Train the hidden-state blocks of a model on protocol time courses.

    Like `augmented_time_course`, with a protocol (one for all data sets or
    one per data set), see `mxlpy.Simulator.simulate_protocol_time_course`.

    Parameters
    ----------
    model
        Model with hidden-state blocks
    data
        Time course, or time courses (or `fit.Condition`s, also with `local`
        names or a scenario) by data set name
    protocol
        Protocol, or protocols by data set name, of the data sets without a
        scenario (a scenario data set runs its own)
    p0
        Fitted mechanistic parameters (and initial values), the start,
        including the values of the conditions' `local` names
    noise
        Measurement noise of the data, see `augmented_time_course`
    blocks
        Blocks to train, all by default
    weight_prior_scale
        Standard deviation of the Normal(0, s) prior of every weight
    correction_penalty
        Weight of the penalty on the corrections, 0 for none
    joint_refinement
        Whether to refine weights and the values in `p0` jointly
    fit_h0
        Whether to fit the initial values of the hidden states per data set
        (per chain root for scenario data sets), see `augmented_time_course`
    rescale
        Whether to set the blocks' input and output scales first
    minimizer
        Minimizer, L-BFGS-B by default
    runner
        Runner of the fits
    integrator
        Integrator of the simulations for the scales and the results (of a
        scenario data set: the runner's integrator replaced by it)
    bounds
        Bounds of the fitted values
    prior
        Priors of the values in `p0`, used in the joint refinement
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every stage, whose `start` is the stage, see `mxlpy.fit.callbacks`

    Returns
    -------
    Result[AugmentedFit]
        The fitted model, its values, the stages and the corrections

    """
    return _augmented(
        model,
        data,
        protocol,
        p0=p0,
        noise=noise,
        blocks=blocks,
        weight_prior_scale=weight_prior_scale,
        correction_penalty=correction_penalty,
        joint_refinement=joint_refinement,
        fit_h0=fit_h0,
        rescale=rescale,
        minimizer=minimizer,
        runner=runner,
        integrator=integrator,
        bounds=bounds,
        prior=prior,
        callback=callback,
    )
