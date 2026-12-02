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
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from wadler_lindig import pformat

from mxlpy import fns
from mxlpy._computed_names import _check_not_computed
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
from mxlpy.simulation import _simulation_times
from mxlpy.simulator import Simulator
from mxlpy.types import InitialAssignment, Result

if TYPE_CHECKING:
    from collections.abc import Sequence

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
        data sets, its hidden states start at the blocks' original `h0`; the
        data sets' own models are in `models`
    best_pars
        Fitted values by name: weights, the values of `p0` (refined or not,
        condition-specific names included), and the initial values of the hidden states per data set if fitted
    loss
        Negative log-likelihood of the data at the optimum, without the
        correction penalty and the priors
    stages
        The joint fits of the stages, `"weights"` and, if run, `"joint"`
    models
        The fitted model of every data set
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
    sim = Simulator(model, integrator=integrator)
    if protocol is None:
        sim.simulate_time_course(unique)
    else:
        sim.simulate_protocol_time_course(protocol, unique)
    return sim.get_result().unwrap_or_err()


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
) -> dict[str, float]:
    """Scales of the block terms along the mechanistic trajectory.

    Sets the input scales of `blocks` and the output scales of their additive
    targets. Returns the RMS of every target's mechanistic value.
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
            sim = _simulate(
                _condition_model(model, cond, values or {}),
                cond.data.index,
                protocols.get(name),
                integrator,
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
    """Make h(0) of `blocks` a parameter per data set, returns their values."""
    out: dict[str, float] = {}
    raw = model.get_raw_hidden_states(as_copy=False)
    for b in blocks:
        for h in raw[b].state_names(b):
            par = f"{h}_0_{name}"
            out[par] = float(model.get_initial_conditions()[h])
            model.add_parameter(par, out[par])
            model.update_variable(h, InitialAssignment(fn=fns.constant, args=[par]))
    return out


@dataclass(kw_only=True, eq=False)
class _Part:
    """One data set of the fits: its model, data with pseudo observations and loss."""

    model: DynamicModel
    data: pd.DataFrame
    loss_fn: LossFn
    protocol: pd.DataFrame | None
    local: dict[str, str]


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
    if any(c.scenario is not None for c in conditions.values()):
        msg = (
            "Augmented fits don't take analysis scenarios as conditions yet: their "
            "per-data-set h(0) parameters and the scaling of the blocks along the "
            "mechanistic trajectory don't follow scenario chains"
        )
        raise NotImplementedError(msg)
    if not all(isinstance(c.data, pd.DataFrame) for c in conditions.values()):
        msg = "Hidden-state blocks are trained on time courses (DataFrames)"
        raise TypeError(msg)
    data_sets = {k: cast(pd.DataFrame, c.data) for k, c in conditions.items()}
    protocols = {k: c.protocol for k, c in conditions.items() if c.protocol is not None}
    if isinstance(protocol, pd.DataFrame):
        protocols = dict.fromkeys(data_sets, protocol) | protocols
    elif protocol is not None:
        given = dict(protocol)
        if unknown := sorted(set(given) - set(data_sets)):
            msg = f"Protocols for unknown data sets {unknown}"
            raise KeyError(msg)
        protocols = given | protocols
        if missing := sorted(set(data_sets) - set(protocols)):
            msg = f"No protocol for the data sets {missing}"
            raise KeyError(msg)
    if protocols and (missing := sorted(set(data_sets) - set(protocols))):
        msg = f"Some data sets have a protocol, but not {missing}"
        raise KeyError(msg)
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

    terms = _block_terms(model, blocks)
    if rescale:
        scales = _scale_blocks(
            model, blocks, conditions, protocols, integrator, values=p0
        )
    else:
        scales = {
            f"{b}_{t}": float(s)
            for b in blocks
            for t, s in zip(raw[b].targets, raw[b].output_scales, strict=True)
        }
    weights = [w for b in blocks for w in raw[b].weight_names(b)]

    parts: list[_Part] = []
    noises: dict[str, Noise] = {}
    local: dict[str, float] = {}
    for name, df in data_sets.items():
        cond = conditions[name]
        part = _condition_model(model, cond, p0)
        if fit_h0:
            local |= _local_h0(part, blocks, name)
        observed = df.copy()
        data_noise = noises[name] = cast(Noise, cond.noise)
        if correction_penalty > 0:
            # the corrections as pseudo observations of zero
            for t in terms:
                observed[t] = 0.0
            data_noise = _merge_noise(
                data_noise,
                df,
                observed,
                {
                    (slice(None), t): scales[t] / math.sqrt(2 * correction_penalty)
                    for t in terms
                },
            )
        parts.append(
            _Part(
                model=part,
                data=observed,
                loss_fn=GaussianNll(data_noise),
                protocol=protocols.get(name),
                local=dict(cond.local or {}),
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
        sim = _simulate(part, df.index, protocols.get(name), integrator)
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
    if fit_h0 and len(data_sets) == 1:
        # one data set: its h(0) is the model's
        name = next(iter(data_sets))
        for b in blocks:
            block = model.get_raw_hidden_states(as_copy=False)[b]
            model.update_hidden_states(
                b, h0=[local[f"{h}_0_{name}"] for h in block.state_names(b)]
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
        initial values, parameters, protocol and noise) by data set name, all
        fitted jointly with the same weights. Parameters a condition sets
        can't be in `p0`. A condition's `local` names (e.g.
        `{"k1": "k1_mut"}`) give it its own value of a parameter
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
        Whether to fit the initial values of the hidden states, one per data
        set, instead of starting at the blocks' `h0`
    rescale
        Whether to set the blocks' input and output scales from the
        mechanistic trajectory first
    minimizer
        Minimizer, L-BFGS-B by default
    runner
        Runner of the fits, e.g. to choose the integrator and derivatives
    integrator
        Integrator of the simulations for the scales and the results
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
        names) by data set name
    protocol
        Protocol, or protocols by data set name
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
    rescale
        Whether to set the blocks' input and output scales first
    minimizer
        Minimizer, L-BFGS-B by default
    runner
        Runner of the fits
    integrator
        Integrator of the simulations for the scales and the results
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
