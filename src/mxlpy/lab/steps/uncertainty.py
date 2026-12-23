# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Step 5: prediction bands of the observables and an optional posterior."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy import fit, identify
from mxlpy.distributions import LogUniform, Uniform
from mxlpy.lab._core import (
    Current,
    LabState,
    Option,
    StepResult,
    simulate_conditions,
    time_limit,
)
from mxlpy.parallel import Cancelled, _check_cancelled

if TYPE_CHECKING:
    from mxlpy.distributions import Prior
    from mxlpy.lab._core import LabConfig

__all__ = ["ON_REQUEST", "apply", "run"]

# Gate options that only change the charts: they change no later step
ON_REQUEST = ("corner",)

_LOGGER = logging.getLogger(__name__)

# Posterior draws simulated for the posterior predictive band
_PREDICTIVE_DRAWS = 100
# Quantiles of the posterior predictive band
_PREDICTIVE_QUANTILES = (0.05, 0.5, 0.95)


def _prediction(current: Current, condition: str, target: str) -> identify.Prediction:
    """The prediction of a target in the condition of a data set."""
    cond = current.conditions[condition]
    return identify.Prediction(
        target,
        parameters=dict(cond.parameters) if cond.parameters else None,
        y0=cond.y0,
        protocol=cond.protocol,
        local=dict(cond.local) if cond.local else None,
        scenario=cond.scenario,
    )


def _priors(current: Current) -> dict[str, Prior]:
    """Wide priors around the estimates: log-uniform over four decades."""
    out: dict[str, Prior] = {}
    for k, v in current.estimates.items():
        if v > 0:
            out[k] = LogUniform(v / 100, v * 100)
        else:
            width = max(abs(v), 1.0) * 100
            out[k] = Uniform(v - width, v + width)
    return out


def _predictive(
    current: Current,
    res: fit.McmcResult,
    grids: dict[str, np.ndarray],
    config: LabConfig,
) -> tuple[dict[str, Any], int, int]:
    """5 %, 50 % and 95 % quantiles of the outputs of seeded posterior draws.

    Simulates up to 100 draws (without replacement, seeded by
    `config.seed`) on the bands' time grids until `config.timeout`.
    Returns the quantiles per `data set/column`, the number of simulated
    and of planned draws.
    """
    names = list(res.parameter_names)
    flat = np.asarray(res.chains, dtype=float).reshape(-1, len(names))
    rng = np.random.default_rng(config.seed)
    picked = rng.choice(
        len(flat), size=min(_PREDICTIVE_DRAWS, len(flat)), replace=False
    )
    outputs: dict[str, list[pd.DataFrame]] = {}
    n = 0
    with time_limit(config.timeout) as expired:
        try:
            for k in picked:
                _check_cancelled()
                values = dict(current.estimates) | dict(
                    zip(names, flat[k], strict=True)
                )
                try:
                    sims = simulate_conditions(current, values, times=grids)
                except Exception:
                    _LOGGER.debug("A posterior draw failed to simulate", exc_info=True)
                    continue
                n += 1
                for name, df in sims.items():
                    if df is not None:
                        outputs.setdefault(name, []).append(df)
        except Cancelled:
            if not expired():
                raise
    out: dict[str, Any] = {}
    for name, frames in outputs.items():
        stack = np.stack([f.to_numpy(dtype=float) for f in frames])
        lower, median, upper = np.nanquantile(stack, _PREDICTIVE_QUANTILES, axis=0)
        for j, col in enumerate(frames[0].columns):
            out[f"{name}/{col}"] = {
                "time": np.asarray(frames[0].index, dtype=float),
                "lower": lower[:, j],
                "median": median[:, j],
                "upper": upper[:, j],
                "n_draws": len(frames),
            }
    return out, n, len(picked)


def run(state: LabState) -> StepResult:
    """Prediction bands per data set and observable."""
    config = state.config
    current = state.current("uncertainty")
    callback = state.callback("uncertainty")
    messages: list[str] = []
    bands: dict[str, dict[str, identify.PredictionBand]] = {}
    summary_bands: dict[str, Any] = {}
    grids: dict[str, np.ndarray] = {}
    for name, cond in current.conditions.items():
        data = cast(pd.DataFrame, cond.data)
        times = np.unique(np.asarray(data.index, dtype=float))
        grid = np.linspace(times.min(), times.max(), config.prediction_times)
        grids[name] = grid
        bands[name] = {}
        for col in data.columns:
            try:
                band = identify.prediction_band(
                    current.model,
                    current.conditions,
                    current.estimates,
                    prediction=_prediction(current, name, col),
                    times=grid,
                    alpha=1 - config.significance,
                    runner=current.runner,
                    bounds=current.bounds(config),
                    transform=current.transform(),
                    parallel=config.parallel,
                    max_workers=config.max_workers,
                    callback=callback,
                )
            except Exception as e:  # noqa: BLE001
                messages.append(f"Band of {col} in {name} failed: {e}")
                continue
            bands[name][col] = band
            width = (band.upper - band.lower).to_numpy(dtype=float)
            summary_bands[f"{name}/{col}"] = {
                "time": grid,
                "value": band.value,
                "lower": band.lower,
                "upper": band.upper,
                "max_width": float(np.nanmax(width)) if width.size else None,
            }
    n_bands = sum(len(v) for v in bands.values())
    messages.append(f"{n_bands} prediction band(s) at {1 - config.significance:.0%}")
    summary: dict[str, Any] = {
        "estimates": dict(current.estimates),
        "fixed": dict(current.fixed),
        "bands": summary_bands,
    }
    artifacts: dict[str, Any] = {"bands": bands}
    proposal: dict[str, Any] = {}
    options: dict[str, Option] = {}

    if config.mcmc:
        res = fit.mcmc(
            current.model,
            dict(current.conditions),
            prior=_priors(current),
            noise=1.0,
            n_samples=config.mcmc_samples,
            x0=dict(current.estimates),
            runner=current.runner,
            seed=config.seed,
            parallel=config.parallel,
            max_workers=config.max_workers,
        ).value
        if isinstance(res, Exception):
            messages.append(f"MCMC failed: {res}")
        else:
            artifacts["mcmc"] = res
            predictive, n, planned = _predictive(current, res, grids, config)
            summary["mcmc"] = {
                "n_chains": int(res.chains.shape[0]),
                "n_samples": int(res.chains.shape[1]),
                "r_hat": res.r_hat().to_dict(),
                "ess_bulk": res.ess().to_dict(),
                "acceptance": [float(a) for a in res.acceptance_rates],
                "predictive": predictive,
            }
            messages.append("Posterior sampled with MCMC")
            if n < planned:
                messages.append(
                    f"Posterior predictive band from {n} of {planned} draws "
                    "(time limit or failed simulations)"
                )
            proposal["corner"] = []
            options["corner"] = Option(
                "subset",
                tuple(res.parameter_names),
                "Parameters of the posterior's corner plot (default: the first six)",
            )
    return StepResult(
        step="uncertainty",
        passed=None,
        summary=summary,
        proposal=proposal,
        options=options,
        messages=messages,
        artifacts=artifacts,
    )


def apply(
    current: Current | None,
    result: StepResult,
    decision: dict[str, Any],
    state: LabState,
) -> Current:
    """The step only reports: nothing changes."""
    del result, decision, state
    assert current is not None  # noqa: S101
    return current
