# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Step 6: which experiment to do next, and how much it is expected to help.

Every candidate experiment is judged by the Fisher information it would add
to that of the data (`mxlpy.design`): how much narrower the confidence
intervals of the parameters get. Parameters fixed in step 4, because the data
don't determine them, count too: an experiment that determines them is worth
the most. On request, chosen candidates are checked by simulating their
outcome and fitting and profiling again (`design.ExpectedShrinkage`), which
doesn't rely on the linearisation.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy import design, identify
from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.design._candidate import _require_fixed
from mxlpy.design._information import _aligned
from mxlpy.fit.losses import Noise, as_noise
from mxlpy.lab._core import (
    Current,
    LabState,
    Option,
    StepResult,
    condition_model,
    simulate_conditions,
    time_limit,
)
from mxlpy.parallel import Cancelled, _pool_scope, _serially

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mxlpy import fit
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.lab._core import LabConfig
    from mxlpy.types import DynamicModel

__all__ = ["ON_REQUEST", "apply", "check_candidates", "extend", "pending", "run"]

# Gate options computed on request (`extend`): they change no later step
ON_REQUEST = ("simulate",)

# Variations of the data sets compared at most (without candidates of the user)
_MAX_VARIATIONS = 40
# Parameters whose intervals are profiled in the simulated experiments
_MAX_TARGETS = 3
# Parameters named in a message
_MAX_NAMED = 3

_LOGGER = logging.getLogger(__name__)


###############################################################################
# Candidates
###############################################################################


def _unknown_names(
    candidate: design.Candidate, model: DynamicModel, known: Iterable[str] = ()
) -> list[str]:
    """Names a candidate measures or sets that are neither the model's nor `known`."""
    known = set(known)
    values = set(model.get_addressable_names()) | known
    variables = (
        set()
        if isinstance(model, SteadyStateModelBuilder)
        else set(model.get_variable_names())
    )
    return sorted(
        {o for o in candidate.observables if o not in set(model.ids) | known}
        | {k for k in (candidate.parameters or {}) if k not in values}
        | {k for k in (candidate.local or {}) if k not in values}
        | {k for k in (candidate.y0 or {}) if k not in variables}
    )


def check_candidates(
    candidates: Sequence[design.Candidate],
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
) -> None:
    """Raise for candidates step 6 couldn't judge, before the run starts."""
    if not candidates:
        msg = "candidates is empty: pass None for variations of the data sets"
        raise ValueError(msg)
    names = [c.name for c in candidates]
    if repeated := sorted({n for n in names if names.count(n) > 1}):
        msg = f"Several candidates are named {repeated}"
        raise ValueError(msg)
    measured = {str(k) for c in conditions.values() for k in _names_of(c.data)}
    for c in candidates:
        _require_fixed(c)
        # Step 0 adds the scales and offsets of the observables
        added = {f"{kind}_{k}" for kind in ("scale", "offset") for k in measured}
        if unknown := _unknown_names(c, model, measured | added):
            msg = f"Candidate {c.name!r} uses {unknown}, which the model doesn't have"
            raise ValueError(msg)
        if c.noise is None and (new := [o for o in c.observables if o not in measured]):
            msg = (
                f"Candidate {c.name!r} measures {new}, which no data set does, so "
                "their noise can't be taken from the data: give it a noise"
            )
            raise ValueError(msg)


def _names_of(data: pd.Series | pd.DataFrame) -> list[Any]:
    return list(data.index if isinstance(data, pd.Series) else data.columns)


@dataclass
class _DataSet:
    """What the variations of a data set start from.

    `predictions` are the model's at the sampling times, of the measured
    columns and the variables that weren't measured (`unmeasured`); `sigma`
    is the noise of one measurement per column, for `unmeasured` ones an
    assumed value; `replicates` the typical number of measurements per time.
    """

    name: str
    condition: fit.Condition
    times: np.ndarray
    columns: list[str]
    unmeasured: list[str]
    noise: Noise
    replicates: dict[str, int]
    sigma: dict[str, float]
    initial: dict[str, float]


def _entry(value: Any, column: str, *, default: float, rms: bool = True) -> float:
    """One number per column of a part of a `Noise` (typical over data points)."""
    if value is None:
        return default
    if isinstance(value, pd.Series):
        value = value.get(column, default)
    elif isinstance(value, pd.DataFrame):
        if column not in value:
            return default
        v = value[column].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if not v.size:
            return default
        value = math.sqrt(float(np.mean(v**2))) if rms else float(np.median(v))
    out = float(cast(float, value))
    return default if math.isnan(out) else out


def _per_column(noise: Noise, columns: Sequence[str]) -> Noise:
    """The noise with one value per column, so it applies to other sampling times."""

    def limit(value: Any, default: float) -> pd.Series | None:
        if value is None:
            return None
        return pd.Series(
            {k: _entry(value, k, default=default, rms=False) for k in columns}
        )

    return Noise(
        absolute=pd.Series(
            {k: _entry(noise.absolute, k, default=0.0) for k in columns}
        ),
        relative=pd.Series(
            {k: _entry(noise.relative, k, default=0.0) for k in columns}
        ),
        form=noise.form,
        lower_limit=limit(noise.lower_limit, -math.inf),
        upper_limit=limit(noise.upper_limit, math.inf),
    )


def _replicates(data: pd.DataFrame) -> dict[str, int]:
    """Typical (median) number of measurements per column and measured time point."""
    times = np.asarray(data.index, dtype=float)
    out = {}
    for k in data.columns:
        measured = np.isfinite(np.asarray(data[k], dtype=float))
        _, counts = np.unique(times[measured], return_counts=True)
        out[str(k)] = max(round(float(np.median(counts))), 1) if counts.size else 1
    return out


def _rms(values: Any) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return math.sqrt(float(np.mean(v**2))) if v.size else math.nan


def _data_sets(
    current: Current, values: Mapping[str, float], variables: Sequence[str]
) -> list[_DataSet]:
    """The data sets with the noise and start amounts their variations need.

    `variables` are those that could be measured in addition. Their noise is
    assumed to be the same fraction of the signal as the typical (median)
    one of the measured columns. Data sets that fail to simulate are left out.
    """
    planned: dict[str, fit.Condition] = {}
    for name, cond in current.conditions.items():
        data = cast(pd.DataFrame, cond.data)
        columns = [str(k) for k in data.columns]
        times = np.unique(np.asarray(data.index, dtype=float))
        planned[name] = replace(
            cond,
            data=pd.DataFrame(
                np.nan, index=times, columns=list(dict.fromkeys([*columns, *variables]))
            ),
        )
    predictions = simulate_conditions(
        replace(current, conditions=planned), dict(values)
    )
    out = []
    for name, cond in current.conditions.items():
        if (pred := predictions.get(name)) is None:
            continue
        data = cast(pd.DataFrame, cond.data)
        columns = [str(k) for k in data.columns]
        noise = _per_column(as_noise(cast("NoiseLike", cond.noise)), columns)
        spread = cast(pd.DataFrame, noise.sigma(pred.loc[:, columns]))
        sigma = {k: _rms(spread[k]) for k in columns}
        fractions = [
            sigma[k] / signal for k in columns if (signal := _rms(pred[k])) > 0
        ]
        unmeasured = []
        for k in variables:
            if k in columns or not fractions:
                continue
            assumed = float(np.median(fractions)) * _rms(pred[k])
            if assumed > 0:
                sigma[k] = assumed
                unmeasured.append(k)
        model = condition_model(current.model, cond, values)
        initial = (
            {}
            if isinstance(model, SteadyStateModelBuilder)
            else {
                k: float(v)
                for k, v in model.get_initial_conditions().items()
                if k in variables or k in columns
            }
        )
        out.append(
            _DataSet(
                name=name,
                condition=cond,
                times=pred.index.to_numpy(dtype=float),
                columns=columns,
                unmeasured=unmeasured,
                noise=noise,
                replicates=_replicates(data),
                sigma=sigma,
                initial=initial,
            )
        )
    return out


def _variation(
    ds: _DataSet,
    label: str,
    *,
    times: np.ndarray | None = None,
    extra: str | None = None,
    y0: Mapping[str, float] | None = None,
) -> design.Candidate:
    """The experiment of a data set with a change; one unit of cost per measured quantity.

    Replicates are measured as in the data: their mean, with the noise
    reduced by √n.
    """
    c = ds.condition
    columns = [*ds.columns, *([] if extra is None else [extra])]
    absolute = cast(pd.Series, ds.noise.absolute).copy()
    relative = cast(pd.Series, ds.noise.relative).copy()
    limits: dict[str, pd.Series | None] = {}
    for key, unlimited in (("lower_limit", -math.inf), ("upper_limit", math.inf)):
        limit = cast("pd.Series | None", getattr(ds.noise, key))
        limits[key] = (
            None if limit is None else limit.reindex(columns).fillna(unlimited)
        )
    if extra is not None:
        absolute[extra] = ds.sigma[extra]
        relative[extra] = 0.0
    # An additional quantity is measured as often as the others
    most = max(ds.replicates.values())
    scale = pd.Series({k: ds.replicates.get(k, most) for k in columns}) ** -0.5
    return design.Candidate(
        name=f"{ds.name}: {label}",
        observables=columns,
        times=ds.times if times is None else times,
        setup_cost=float(len(columns)),
        y0={**(c.y0 or {}), **(y0 or {})} or None,
        protocol=c.protocol,
        parameters=c.parameters,
        local=c.local,
        scenario=c.scenario,
        noise=Noise(
            absolute=absolute * scale,
            relative=relative * scale,
            form=ds.noise.form,
            **cast(Any, limits),
        ),
    )


def _variations(
    data_sets: Sequence[_DataSet], fitted: Iterable[str]
) -> tuple[dict[str, design.Candidate], dict[str, str], int]:
    """Experiments close to those already done, what they are, and how many were left out.

    Per data set: repeated; sampled over half or twice the time (not with a
    protocol or scenario, which fix the times); measuring one more variable;
    and with half or twice a start amount (not of `fitted` ones, whose
    value is an estimate, nor in a scenario, which sets them).
    """
    fitted = set(fitted)
    kinds: list[list[tuple[design.Candidate, str]]] = [[], [], [], []]
    for ds in data_sets:
        cond = ds.condition
        name = ds.name
        kinds[0].append(
            (_variation(ds, "repeat"), f"Repeat the experiment {name!r} as it was done")
        )
        if cond.protocol is None and cond.scenario is None:
            for factor, label, word in (
                (2.0, "twice as long", "twice"),
                (0.5, "half as long", "half"),
            ):
                times = ds.times * factor
                kinds[1].append(
                    (
                        _variation(ds, label, times=times),
                        (
                            f"Experiment {name!r}, as many samples over {word} the "
                            f"time (t = {times[0]:.4g} to {times[-1]:.4g})"
                        ),
                    )
                )
        kinds[2].extend(
            (
                _variation(ds, f"also measure {k}", extra=k),
                f"Experiment {name!r}, also measuring {k}",
            )
            for k in ds.unmeasured
        )
        if cond.scenario is not None:
            continue
        for k, amount in ds.initial.items():
            if k in fitted or not amount > 0:
                continue
            for factor, word in ((2.0, "twice"), (0.5, "half")):
                kinds[3].append(
                    (
                        _variation(
                            ds, f"{word} the {k} at the start", y0={k: factor * amount}
                        ),
                        (
                            f"Experiment {name!r}, starting with {word} as much {k} "
                            f"({factor * amount:.4g} instead of {amount:.4g})"
                        ),
                    )
                )
    # Kinds take turns, so a large model's variables don't crowd one out
    ordered: list[tuple[design.Candidate, str]] = list(kinds[0])
    rest = [list(k) for k in kinds[1:]]
    while any(rest):
        ordered.extend(k.pop(0) for k in rest if k)
    kept = ordered[:_MAX_VARIATIONS]
    return (
        {c.name: c for c, _ in kept},
        {c.name: text for c, text in kept},
        len(ordered) - len(kept),
    )


def _describe(c: design.Candidate) -> str:
    """The settings of a candidate of the user, in words (empty without any)."""
    parts = [f"{k} = {v:.4g} at the start" for k, v in (c.y0 or {}).items()]
    parts += [f"{k} = {v:.4g}" for k, v in (c.parameters or {}).items()]
    if c.protocol is not None:
        parts.append("a protocol")
    if c.scenario is not None:
        parts.append("a scenario")
    return f"An experiment with {', '.join(parts)}" if parts else ""


###############################################################################
# What an experiment would bring
###############################################################################


def _std_errors(fim: identify.FisherInformation) -> dict[str, float]:
    return {str(k): float(v) for k, v in fim.std_errors.to_dict().items()}


def _undetermined(fim: identify.FisherInformation) -> list[str]:
    return [k for k, se in _std_errors(fim).items() if not math.isfinite(se)]


def _with_rows(
    fim: identify.FisherInformation, rows: np.ndarray
) -> identify.FisherInformation:
    """The information of the data plus the weighted Jacobian rows of an experiment."""
    stacked = np.vstack([fim.design.to_numpy(dtype=float), rows])
    return replace(fim, design=pd.DataFrame(stacked, columns=fim.design.columns))


def _intervals(fim: identify.FisherInformation, alpha: float) -> dict[str, Any]:
    """Confidence interval per parameter, with None for an undetermined one."""
    ci = fim.wald_ci(alpha)
    out: dict[str, Any] = {}
    for name in ci.index:
        ok = math.isfinite(float(ci.loc[name, "std_error"]))
        out[str(name)] = {
            "lower": float(ci.loc[name, "lower"]) if ok else None,
            "upper": float(ci.loc[name, "upper"]) if ok else None,
        }
    return out


def _gains(
    before: identify.FisherInformation, after: identify.FisherInformation
) -> tuple[dict[str, float], list[str]]:
    """How much narrower each interval gets (fraction), and what is newly determined.

    Widths are compared on the scale the parameter is fitted on (log10 for
    positive ones).
    """
    errors = _std_errors(after)
    narrower: dict[str, float] = {}
    new: list[str] = []
    for k, now in _std_errors(before).items():
        if not math.isfinite(errors[k]):
            continue
        if math.isfinite(now):
            narrower[k] = 1 - errors[k] / now if now > 0 else 0.0
        else:
            new.append(k)
    return narrower, new


def _average(narrower: Mapping[str, float]) -> float | None:
    """Average narrowing of several intervals (geometric mean of the widths)."""
    if not narrower:
        return None
    logs = [math.log(max(1 - v, 1e-12)) for v in narrower.values()]
    return 1 - math.exp(float(np.mean(logs)))


def _unfixed(state: LabState) -> tuple[Current, dict[str, float]]:
    """Model and data before step 4 fixed estimates, and the final values of all of them."""
    before = state.current("identifiability")
    final = state.current("experiment")
    values = {
        k: float(final.estimates.get(k, final.fixed.get(k, v)))
        for k, v in before.estimates.items()
    }
    return replace(before, estimates=values), values


def _noise_of_columns(data_sets: Sequence[_DataSet]) -> Noise:
    """Noise of every measured column (the first data set with it), for candidates without one."""
    sigma: dict[str, float] = {}
    for ds in data_sets:
        for k in ds.columns:
            sigma.setdefault(k, ds.sigma[k])
    return Noise(absolute=pd.Series(sigma, dtype=float))


def _scope(config: LabConfig) -> AbstractContextManager[Any]:
    """Where the design's simulations and fits run: the lab's workers or this process."""
    if not config.parallel:
        return _serially()
    return _pool_scope(parallel=True, max_workers=config.max_workers)


def _percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def _listed(names: Sequence[str]) -> str:
    shown = ", ".join(names[:_MAX_NAMED])
    more = len(names) - _MAX_NAMED
    return shown if more <= 0 else f"{shown} and {more} more"


def _sampling(allocation: pd.DataFrame, candidate: design.Candidate) -> str:
    """What to measure when, e.g. `x, y at 20 time points (t = 0.25 to 8)`."""
    used = allocation.loc[
        (allocation > 0).any(axis=1).to_numpy(), (allocation > 0).any(axis=0).to_numpy()
    ]
    what = ", ".join(map(str, used.columns))
    if not len(np.asarray(candidate.times)):
        return f"{what} at steady state"
    times = used.index.to_numpy(dtype=float)
    if len(times) <= 6:  # noqa: PLR2004
        return f"{what} at t = {', '.join(f'{t:.4g}' for t in times)}"
    return f"{what} at {len(times)} time points (t = {times[0]:.4g} to {times[-1]:.4g})"


def _nothing(reason: str) -> StepResult:
    return StepResult(
        step="experiment", messages=[f"No experiment to propose: {reason}"]
    )


def run(state: LabState) -> StepResult:
    """Rank the candidate experiments by what they add to the data."""
    config = state.config
    current, values = _unfixed(state)
    if not values:
        return _nothing("nothing is estimated")
    transform = current.transform()
    names = list(values)
    fim = identify.fisher_information(
        current.model,
        current.conditions,
        values,
        variance_term=True,
        runner=current.runner,
        transform=transform,
    )
    own = (
        []
        if isinstance(state.model, SteadyStateModelBuilder)
        else list(state.model.get_variable_names())
    )
    known = (
        set()
        if isinstance(current.model, SteadyStateModelBuilder)
        else set(current.model.get_variable_names())
    )
    # Not the states that step 3 added: nobody can measure those
    variables = [k for k in own if k in known]
    data_sets = _data_sets(current, values, variables)
    skipped = 0
    if state.candidates is None:
        pool, what, skipped = _variations(data_sets, names)
    else:
        pool = {c.name: c for c in state.candidates}
        what = {k: _describe(c) for k, c in pool.items()}
    if not pool:
        return _nothing("no data set could be simulated")
    # The estimates and the model depend on the steps before: leave out what
    # they no longer have instead of giving up on the others
    unusable = [
        k
        for k, c in pool.items()
        if _unknown_names(c, current.model)
        or not set((c.local or {}).values())
        <= {*values, *current.model.get_addressable_names()}
    ]
    pool = {k: c for k, c in pool.items() if k not in unusable}
    if not pool:
        return _nothing(
            f"{_listed(unusable)} use names that aren't estimated or in the final model"
        )
    noise = _noise_of_columns(data_sets)
    # Choosing among samples only matters if they cost something
    select_samples = any(
        c.sample_cost > 0 or c.replicates > 1 or c.min_spacing for c in pool.values()
    )
    try:
        with _scope(config), warnings.catch_warnings():
            # The messages below say what the warnings (vague ridge, failed
            # candidates) do
            warnings.simplefilter("ignore")
            plan = design.next_experiment(
                current.model,
                values,
                list(pool.values()),
                criterion=design.DOptimal(),
                wrt=names,
                noise=noise,
                prior_information=fim,
                budget=config.experiment_budget,
                select_samples=select_samples,
                runner=current.runner,
                transform=transform,
            )
    except ValueError as e:
        return _nothing(str(e))
    info = cast(design.CandidateInformation, plan.information)

    alpha = 1 - config.significance
    undetermined = _undetermined(fim)
    ranking: dict[str, dict[str, Any]] = {}
    after: dict[str, dict[str, Any]] = {}
    outcomes: dict[str, pd.DataFrame] = {}
    predictions = info.predictions(sample=0)
    for name, allocation in plan.allocations.items():
        candidate = pool[name]
        samples = allocation.samples[name]
        n = _aligned(samples, candidate)
        rows = np.sqrt(n)[:, None] * info._jacobian_array("", 0, name)  # noqa: SLF001
        updated = _with_rows(fim, rows)
        narrower, new = _gains(fim, updated)
        row = plan.table.loc[name]
        ranking[name] = {
            "what": what[name],
            "measure": _sampling(samples, candidate),
            "cost": float(row["cost"]),
            "narrower": _average(narrower),
            "determines": new,
            "gain": float(row["gain"]),
        }
        after[name] = {
            k: ci | {"narrower": narrower.get(k), "new": k in new}
            for k, ci in _intervals(updated, alpha).items()
        }
        outcomes[name] = cast(pd.DataFrame, predictions.loc[name]).where(samples > 0)
    # The order the proposal is chosen in: gain per cost, but by gain within a
    # budget or if nothing has a cost
    by_gain = config.experiment_budget is not None or all(
        r["cost"] == 0 for r in ranking.values()
    )
    order = sorted(
        ranking,
        key=lambda k: (
            k != plan.best.name,
            -(ranking[k]["gain"] / (1 if by_gain else ranking[k]["cost"] or 1e-300)),
        ),
    )
    ranking = {k: ranking[k] for k in order}
    best = plan.best.name
    messages = _messages(best, ranking, after[best], undetermined, own=pool)
    if skipped:
        messages.append(
            f"{skipped} more variations of the data sets weren't compared: pass the "
            "experiments you can do as `candidates`"
        )
    if unusable:
        messages.append(
            "Left out, as they use names that aren't estimated or in the final "
            f"model: {_listed(unusable)}"
        )
    if info.failed:
        messages.append(
            f"Left out, as their simulation failed: {_listed(list(info.failed))}"
        )
    if beyond := [k for k in pool if k not in ranking and k not in info.failed]:
        messages.append(
            f"Left out, as they cost more than the budget: {_listed(beyond)}"
        )
    if state.candidates is None:
        messages.append(
            "The experiments are variations of your data sets, at a cost of 1 per "
            "measured quantity. Pass `candidates` to compare the ones you can do, "
            "with their real costs"
        )
        if any("also measure" in k for k in ranking):
            messages.append(
                "Quantities not measured yet are assumed to be as noisy, relative "
                "to their size, as the measured ones"
            )
        if any(
            not np.isfinite(c.data.to_numpy(dtype=float)).all()
            for c in current.conditions.values()
        ):
            messages.append(
                "Your data have gaps, the variations don't: they measure every "
                "quantity at every time point"
            )
    messages.append(
        "These are estimates near the current fit, for a correct model. To check an "
        "experiment by simulating its outcome and fitting again, select it under "
        "`simulate`"
    )
    now = _intervals(fim, alpha)
    return StepResult(
        step="experiment",
        summary={
            "ranking": ranking,
            "undetermined": undetermined,
            "intervals": {k: {"value": values[k]} | now[k] for k in names},
            "after": after,
            "confidence": alpha,
            "simulated": {},
        },
        proposal={"experiments": [best], "simulate": []},
        options={
            "experiments": Option(
                "subset", tuple(ranking), "Experiments to do next (shown in detail)"
            ),
            "simulate": Option(
                "subset",
                tuple(ranking),
                "Experiments to check by simulating their outcome and fitting again "
                "(computed when the run goes on)",
            ),
        },
        messages=messages,
        artifacts={
            "candidates": {k: pool[k] for k in ranking},
            "allocations": {k: plan.allocations[k] for k in ranking},
            "noise": noise,
            "outcomes": outcomes,
            "targets": _targets(fim),
        },
    )


def _messages(
    best: str,
    ranking: Mapping[str, dict[str, Any]],
    after: Mapping[str, dict[str, Any]],
    undetermined: Sequence[str],
    *,
    own: Mapping[str, design.Candidate],
) -> list[str]:
    """The proposal and its reasons in words."""
    r = ranking[best]
    out = [
        f"Do next: {best!r}" + (f". {r['what']}" if r["what"] else ""),
        f"Measure {r['measure']}; cost {r['cost']:.4g}",
    ]
    if undetermined:
        out.append(
            f"Your data don't determine {_listed(undetermined)} yet: "
            + (
                f"this experiment is expected to determine {_listed(r['determines'])}"
                if r["determines"]
                else "none of these experiments is expected to change that"
                if not any(v["determines"] for v in ranking.values())
                else "this experiment isn't expected to change that, but others are "
                "(see the table)"
            )
        )
    if r["narrower"] is not None:
        out.append(
            "The confidence intervals of the parameters are expected to get "
            f"{_percent(r['narrower'])} narrower on average"
        )
        gains = {k: v["narrower"] for k, v in after.items() if v["narrower"]}
        top = sorted(gains, key=lambda k: -gains[k])[:_MAX_NAMED]
        if len(after) > 1 and top:
            out.append(
                "It helps most with "
                + ", ".join(f"{k} ({_percent(gains[k])} narrower)" for k in top)
            )
    # What the same effort without a new idea would bring
    repeats = [k for k in ranking if k.endswith(": repeat") and k != best and k in own]
    repeats = [k for k in repeats if ranking[k]["narrower"] is not None]
    if repeats:
        k = max(repeats, key=lambda k: ranking[k]["narrower"])
        out.append(
            f"For comparison, {k!r}: {_percent(ranking[k]['narrower'])} narrower "
            f"at a cost of {ranking[k]['cost']:.4g}"
        )
    return out


###############################################################################
# On request: simulated experiments
###############################################################################


def _targets(fim: identify.FisherInformation) -> list[str]:
    """The least certain parameters, whose intervals the simulated experiments compare."""
    se = fim.std_errors
    return [str(k) for k in se.sort_values(ascending=False).index[:_MAX_TARGETS]]


def _several(conditions: Mapping[str, fit.Condition]) -> dict[str, fit.Condition]:
    """The same data as at least two data sets.

    `ExpectedShrinkage` takes a single data set only without settings. Two
    halves of it, in its settings, have the same likelihood (measurements are
    independent).
    """
    if len(conditions) > 1:
        return dict(conditions)
    ((name, cond),) = conditions.items()
    if not (
        cond.y0
        or cond.protocol is not None
        or cond.parameters
        or cond.local
        or cond.scenario
    ):
        return dict(conditions)
    data = cast(pd.DataFrame, cond.data)
    first = data.index.isin(data.index.unique()[::2])
    if first.all():
        return dict(conditions)
    noise = as_noise(cast("NoiseLike", cond.noise))

    def half(rows: np.ndarray) -> fit.Condition:
        # Noise per data point is split with its data
        parts = {
            f.name: part.loc[rows]
            for f in fields(noise)
            if isinstance(part := getattr(noise, f.name), pd.DataFrame)
            and part.index.equals(data.index)
        }
        return replace(cond, data=data.loc[rows], noise=replace(noise, **parts))

    return {f"{name}/{i}": half(rows) for i, rows in enumerate((first, ~first))}


def _simulated(
    state: LabState, result: StepResult, name: str
) -> tuple[float, float] | None:
    """Expected narrowing (and standard error) from simulated outcomes.

    None if it took longer than `config.timeout`.
    """
    config = state.config
    current, values = _unfixed(state)
    transform = current.transform()
    artifacts = result.artifacts
    with time_limit(config.timeout) as expired:
        try:
            with _scope(config):
                info = design.information(
                    current.model,
                    values,
                    [artifacts["candidates"][name]],
                    noise=artifacts["noise"],
                    runner=current.runner,
                    transform=transform,
                )
                criterion = design.ExpectedShrinkage(
                    data=_several(current.conditions),
                    targets=artifacts["targets"],
                    alpha=1 - config.significance,
                    n_draws=config.experiment_draws,
                    seed=config.seed,
                    bounds=current.bounds(config),
                    transform=transform,
                )
                score, se = criterion.score_se(info, artifacts["allocations"][name])
        except Cancelled:
            if not expired():
                raise
            return None
    # The score is the mean of log(width before / width after)
    width = math.exp(-score)
    return 1 - width, width * se


def pending(
    result: StepResult, decision: dict[str, Any], config: LabConfig
) -> list[str]:
    """Requested checks not computed yet.

    One stopped at the time limit counts as computed only under the same
    `config.timeout`, every one only with the same `config.experiment_draws`.
    """
    cache = result.summary.get("simulated", {})
    known = result.artifacts.get("candidates", {})
    return [
        name
        for name in dict.fromkeys(decision.get("simulate") or [])
        if name in known
        and (
            name not in cache
            or cache[name]["draws"] != config.experiment_draws
            or (
                cache[name]["status"] == "stopped"
                and cache[name]["timeout"] != config.timeout
            )
        )
    ]


def extend(
    result: StepResult,
    decision: dict[str, Any],
    state: LabState,
    save: Callable[[StepResult], None],
) -> None:
    """Check the requested experiments by simulation, each under `config.timeout`.

    `save` gets a new result after every experiment, so readers of the old
    one never see it change.
    """
    config = state.config
    for name in pending(result, decision, config):
        t0 = time.perf_counter()
        entry: dict[str, Any] = {
            "status": "done",
            "draws": config.experiment_draws,
            "timeout": config.timeout,
            "narrower": None,
            "std_error": None,
        }
        targets = _listed(result.artifacts["targets"])
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = _simulated(state, result, name)
        except Exception as e:
            _LOGGER.debug("Simulating %s failed", name, exc_info=True)
            entry["status"] = "failed"
            message = f"Simulating {name!r} failed: {e}"
        else:
            if res is None:
                entry["status"] = "stopped"
                message = (
                    f"Simulating {name!r}: stopped at the time limit "
                    f"({config.timeout:.0f} s)"
                )
            else:
                # A single value has no standard error
                se = res[1] if math.isfinite(res[1]) else None
                entry |= {"narrower": res[0], "std_error": se}
                error = "" if se is None else f" (± {_percent(se)})"
                entry["warnings"] = [str(w.message) for w in caught]
                message = (
                    f"Simulated {name!r} {config.experiment_draws} times: the "
                    f"confidence intervals of {targets} get "
                    f"{_percent(res[0])}{error} narrower on average"
                    if res[0] > 0
                    else f"Simulated {name!r} {config.experiment_draws} times: the "
                    f"confidence intervals of {targets} don't get narrower"
                )
        result = replace(
            result,
            summary=result.summary
            | {"simulated": result.summary.get("simulated", {}) | {name: entry}},
            messages=[*result.messages, message],
            duration=result.duration + time.perf_counter() - t0,
        )
        save(result)


def apply(
    current: Current | None,
    result: StepResult,
    decision: dict[str, Any],
    state: LabState,
) -> Current:
    """Nothing changes after the last step."""
    del result, decision, state
    assert current is not None  # noqa: S101
    return current
