# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Chart and table data of a lab run, for the web UI.

Everything here returns plain JSON-compatible dicts, so the frontend (the
web UI and the HTML report) only draws. Charts share one format::

    {"id": str, "title": str, "kind": "xy" | "category" | "grid",
     "x": {"label": str, "log": bool}, "y": {"label": str, "log": bool},
     "series": [{"label": str,
                 "type": "points" | "line" | "band" | "bar"
                         | "scatter" | "hist" | "path",
                 "x": [...], "y": [...],
                 "color": int, "dashed": bool,
                 # optional: "lower"/"upper" (band), "value" (scatter, the
                 # colour of each point), "marker" (points), "hollow"
                 }],
     "hlines": [{"y": float, "label": str}],
     "note": str,                                     # optional
     "cells": [[chart | None, ...], ...]}             # "grid" only

`scatter` points are coloured by their `value`, a `hist` has the bin edges as
`x` (one more than `y`), and a `path` is drawn in the given order (segments
and outlines). A `grid` chart is a matrix of charts (e.g. a corner plot).

Tables are `{"id", "title", "columns": [...], "rows": [[...], ...]}`, with
`"flagged": [[row, column], ...]` marking cells that need attention.
`Progress` aggregates the progress stream (`events.jsonl`) of a run into
loss traces and multi-start waterfalls while it runs.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy.fit._mcmc import _ESS_MIN, _R_HAT_MAX
from mxlpy.lab._core import STEPS, TITLES, Current, simulate_conditions, step_status
from mxlpy.lab.store import to_json

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mxlpy.fit import McmcResult
    from mxlpy.identify import ProfileLikelihood2D
    from mxlpy.lab._core import StepResult
    from mxlpy.lab._lab import FittingLab

__all__ = [
    "Progress",
    "StepProgress",
    "fit_charts",
    "mcmc",
    "overview",
    "profile_likelihood_2d",
    "step_view",
]

# Points per series of a progress trace (older points are thinned out)
_MAX_TRACE = 400
# Points per chain of an MCMC trace
_MAX_TRACE_DRAWS = 500
# Draws of an MCMC corner plot
_MAX_CORNER_DRAWS = 1000
# Parameters of an MCMC corner plot unless chosen
_CORNER_DEFAULT = 6
# Experiments in the bar chart of step 6
_MAX_EXPERIMENTS = 12
# Bins of MCMC marginal histograms
_BINS = 30


###############################################################################
# Building blocks
###############################################################################


def _floats(values: Iterable[Any]) -> list[float | None]:
    out: list[float | None] = []
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            out.append(None)
            continue
        out.append(f if math.isfinite(f) else None)
    return out


def chart(
    chart_id: str,
    title: str,
    series: list[dict[str, Any]],
    *,
    x: str = "",
    y: str = "",
    kind: str = "xy",
    x_log: bool = False,
    y_log: bool = False,
    hlines: list[dict[str, Any]] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """A chart in the format of this module."""
    out: dict[str, Any] = {
        "id": chart_id,
        "title": title,
        "kind": kind,
        "x": {"label": x, "log": x_log},
        "y": {"label": y, "log": y_log},
        "series": series,
        "hlines": hlines or [],
    }
    if note:
        out["note"] = note
    return out


def grid_chart(
    chart_id: str,
    title: str,
    cells: list[list[dict[str, Any] | None]],
    *,
    note: str | None = None,
) -> dict[str, Any]:
    """A matrix of charts, None for empty cells (e.g. a corner plot)."""
    out = chart(chart_id, title, [], kind="grid", note=note)
    out["cells"] = cells
    return out


def series(
    label: str,
    x: Iterable[Any],
    y: Iterable[Any],
    *,
    kind: str = "line",
    color: int = 0,
    dashed: bool = False,
    marker: str | None = None,
    hollow: bool = False,
    **extra: Iterable[Any],
) -> dict[str, Any]:
    """A series of a chart (`lower`/`upper` for bands, `value` for scatters).

    `marker` is a matplotlib marker code of points (`o` by default), `hollow`
    draws them unfilled (e.g. open boundary points).
    """
    out: dict[str, Any] = {
        "label": label,
        "type": kind,
        "x": list(x) if kind == "bar" else _floats(x),
        "y": _floats(y),
        "color": color,
        "dashed": dashed,
    }
    if marker is not None:
        out["marker"] = marker
    if hollow:
        out["hollow"] = True
    out |= {k: _floats(v) for k, v in extra.items()}
    return out


def table(
    table_id: str,
    title: str,
    obj: Any,
    *,
    flagged: Iterable[tuple[int, int]] = (),
) -> dict[str, Any] | None:
    """A table of a DataFrame, Series, dict of dicts or list of records.

    `flagged` marks cells (row, column; columns counting the index column)
    that need attention.
    """
    if obj is None:
        return None
    if isinstance(obj, pd.Series):
        df = obj.to_frame()
    elif isinstance(obj, pd.DataFrame):
        df = obj
    elif isinstance(obj, list):
        df = pd.DataFrame(obj)
    elif (
        isinstance(obj, dict) and obj and all(isinstance(v, dict) for v in obj.values())
    ):
        df = pd.DataFrame.from_dict(obj, orient="index")
    elif isinstance(obj, dict):
        df = pd.Series(obj, dtype=object).to_frame("value")
    else:
        return None
    if df.empty:
        return None
    index_name = (
        " / ".join(str(n) for n in df.index.names if n is not None)
        if any(n is not None for n in df.index.names)
        else ""
    )
    # a bare 0..n index is a row number; a named one (e.g. "chain") is data
    keep_index = not isinstance(df.index, pd.RangeIndex) or df.index.name is not None
    columns = ([index_name] if keep_index else []) + [str(c) for c in df.columns]
    rows = []
    for idx, row in zip(df.index, df.itertuples(index=False), strict=True):
        label = " / ".join(map(str, idx)) if isinstance(idx, tuple) else str(idx)
        rows.append(([label] if keep_index else []) + [to_json(v) for v in row])
    out = {"id": table_id, "title": title, "columns": columns, "rows": rows}
    if flags := [[int(i), int(j)] for i, j in flagged]:
        out["flagged"] = flags
    return out


def _histogram(
    label: str, values: np.ndarray, *, color: int = 0
) -> tuple[dict[str, Any], bool]:
    """Density histogram of finite values; log-spaced bins over decades.

    Returns the series and whether its x axis is logarithmic.
    """
    v = values[np.isfinite(values)]
    log = bool(v.size and v.min() > 0 and v.max() / v.min() >= 10)  # noqa: PLR2004
    if v.size == 0:
        return series(label, [], [], kind="hist", color=color), False
    edges = (
        np.geomspace(v.min(), v.max(), _BINS + 1)
        if log
        else np.histogram_bin_edges(v, _BINS)
    )
    density, edges = np.histogram(v, bins=edges, density=True)
    return series(label, edges, density, kind="hist", color=color), log


def _digits(values: np.ndarray, n: int = 4) -> list[float]:
    """Values rounded to `n` significant digits (keeps draws in the views small)."""
    return [float(f"{v:.{n}g}") for v in np.asarray(values, dtype=float).ravel()]


def _positive(values: np.ndarray) -> bool:
    v = values[np.isfinite(values)]
    return bool(v.size and v.min() > 0)


###############################################################################
# Steps
###############################################################################


def fit_charts(
    current: Current,
    predictions: Mapping[str, pd.DataFrame | None],
    *,
    prefix: str = "fit",
    dashed: Mapping[str, pd.DataFrame | None] | None = None,
) -> list[dict[str, Any]]:
    """Data (points) and predictions (lines) per data set."""
    out = []
    for name, cond in current.conditions.items():
        data = cast(pd.DataFrame, cond.data)
        pred = predictions.get(name)
        alt = None if dashed is None else dashed.get(name)
        lines = []
        for i, col in enumerate(data.columns):
            t = np.asarray(data.index, dtype=float)
            lines.append(series(col, t, data[col], kind="points", color=i))
            if pred is not None and col in pred:
                lines.append(series(col, pred.index, pred[col], color=i))
            if alt is not None and col in alt:
                lines.append(series(col, alt.index, alt[col], color=i, dashed=True))
        out.append(chart(f"{prefix}/{name}", name, lines, x="time", y="value"))
    return out


def _setup(result: StepResult) -> tuple[list, list]:
    s = result.summary
    current = cast(Current | None, result.artifacts.get("current"))
    charts = [] if current is None else fit_charts(current, {}, prefix="data")
    targets = {
        col: {"target": target, "sigma": _sigma_of(s.get("sigma", {}), col)}
        for col, target in s.get("targets", {}).items()
    }
    return charts, [
        table("targets", "Observables", targets),
        table("n_data", "Data points", s.get("n_data")),
    ]


def _sigma_of(sigma: Mapping[str, Any], column: str) -> str:
    values = []
    for name, v in sigma.items():
        if isinstance(v, dict):
            if column in v:
                values.append(f"{name}: {v[column]:.3g}")
        elif isinstance(v, float | int):
            values.append(f"{name}: {v:.3g}")
        else:
            values.append(f"{name}: {v}")
    return ", ".join(values)


def _parameters(result: StepResult, chosen: list[str]) -> tuple[list, list]:
    s = result.summary
    params = cast(dict[str, dict[str, Any]], s.get("parameters", {}))
    names = list(params)
    picked = [k for k in names if k in chosen]
    other = [k for k in names if k not in chosen]
    bars = [
        series(
            "estimated",
            picked,
            [params[k]["importance"] for k in picked],
            kind="bar",
            color=0,
        ),
        series(
            "fixed",
            other,
            [params[k]["importance"] for k in other],
            kind="bar",
            color=7,
        ),
    ]
    charts = [
        chart(
            "importance",
            "Sensitivity of the candidates",
            [b for b in bars if b["x"]],
            kind="category",
            y="RMS scaled sensitivity",
            y_log=True,
        )
    ]
    return charts, [
        table("parameters", "Candidates", params),
        table("limits", "Limits of the number of parameters", s.get("limits")),
    ]


def waterfall(
    objectives: Iterable[float], chart_id: str, title: str
) -> dict[str, Any] | None:
    """Sorted final objectives of the starts of a multi-start fit."""
    values = sorted(v for v in objectives if v is not None and math.isfinite(v))
    if not values:
        return None
    return chart(
        chart_id,
        title,
        [series("starts", range(1, len(values) + 1), values, kind="points")],
        x="start (sorted)",
        y="objective",
        y_log=values[0] > 0,
    )


def _fit(result: StepResult) -> tuple[list, list]:
    s = result.summary
    ev = result.artifacts.get("evaluation")
    local = result.artifacts.get("local")
    charts = []
    current = cast(Current | None, result.artifacts.get("current"))
    if ev is not None and current is not None:
        dashed = None if local is None else local[2].predictions
        charts.extend(fit_charts(current, ev.predictions, dashed=dashed))
    charts.append(waterfall(s.get("objectives", []), "waterfall", "Multi-start"))
    joint = s.get("joint", {})
    tables = [
        table("estimates", "Estimates", s.get("estimates")),
        table(
            "gof",
            "Goodness of fit",
            {k: joint.get(k) for k in ("nll", "chi2", "dof", "chi2_p", "passed")},
        ),
        table("residuals", "Residual checks", joint.get("residuals")),
        table("nrmse", "Normalised RMSE", joint.get("nrmse")),
    ]
    if "local" in s:
        tables.append(
            table("local", "Condition-specific estimates", s["local"]["estimates"])
        )
    return charts, tables


def _diagnose(result: StepResult) -> tuple[list, list]:
    s = result.summary
    charts: list[dict[str, Any] | None] = []
    hidden = cast(dict[str, dict[str, Any]], s.get("hidden", {}))
    if hidden:
        losses = {k: v.get("loss") for k, v in hidden.items() if "loss" in v}
        charts.append(
            chart(
                "hidden",
                "Loss by number of hidden states",
                [series("loss", list(losses), list(losses.values()), kind="bar")],
                kind="category",
                y="loss",
            )
        )
    chosen = s.get("chosen_hidden")
    augmented = result.artifacts.get("augmented", {})
    if chosen is not None and chosen in augmented:
        res = augmented[chosen]
        correction = cast(pd.DataFrame, res.correction)
        for i, col in enumerate(correction.columns):
            scale = res.scales.get(col, 1.0) or 1.0
            lines = []
            for j, (name, frame) in enumerate(correction[col].groupby(level=0)):
                t = frame.index.get_level_values(-1)
                lines.append(series(str(name), t, frame.to_numpy() / scale, color=j))
            charts.append(
                chart(
                    f"correction/{i}",
                    f"Correction of {col}",
                    lines,
                    x="time",
                    y="relative correction",
                )
            )
    return charts, [
        table("hidden", "Hidden states", hidden),
        table("correction", "RMS correction", s.get("correction")),
        table("variants", "Structural variants", s.get("variants")),
    ]


def _identifiability(result: StepResult) -> tuple[list, list]:
    s = result.summary
    charts = []
    profiles = result.artifacts.get("profiles")
    if profiles is not None:
        for name, profile in profiles.profiles.items():
            delta = profile.delta
            charts.append(
                chart(
                    f"profile/{name}",
                    name,
                    [series("Δ objective", delta.index, delta.to_numpy())],
                    x=name,
                    y="Δ objective",
                    x_log=bool(profile.log),
                    hlines=[{"y": float(profile.threshold), "label": "threshold"}],
                )
            )
    for label, entry in dict(result.artifacts.get("profiles_2d", {})).items():
        if entry is None or entry["profile"] is None:
            continue
        charts.append(
            profile_likelihood_2d(
                entry["profile"],
                x_bounds=entry.get("x_bounds"),
                chart_id=f"profile_2d/{label}",
            )
        )
    fisher = s.get("fisher", {})
    pulling = s.get("pulling", {})
    tables = [
        table("profile_ci", "Profile likelihood CIs", s.get("profiles", {}).get("ci")),
        table("wald_ci", "Wald CIs (Fisher information)", fisher.get("wald_ci")),
        table("displacement", "Pulling test displacement", pulling.get("displacement")),
        table("related", "Identifiable combinations", s.get("related")),
    ]
    return charts, tables


def _band_chart(
    lab: FittingLab, chart_id: str, key: str, band: Mapping[str, Any], label: str
) -> dict[str, Any]:
    """A band (`time`, `value`, `lower`, `upper`) of `data set/column` with its data."""
    name, _, col = key.partition("/")
    lines = [
        series(
            label,
            band["time"],
            band["value"],
            kind="band",
            lower=band["lower"],
            upper=band["upper"],
        )
    ]
    cond = lab.conditions.get(name)
    if cond is not None and col in cond.data:
        data = cast(pd.DataFrame, cond.data)
        lines.append(
            series(
                "data",
                np.asarray(data.index, dtype=float),
                data[col],
                kind="points",
                color=1,
            )
        )
    return chart(chart_id, f"{name}: {col}", lines, x="time", y=col)


def _uncertainty(
    lab: FittingLab, result: StepResult, decision: Mapping[str, Any]
) -> tuple[list, list]:
    charts = [
        _band_chart(lab, f"band/{key}", key, band, "band")
        for key, band in result.summary.get("bands", {}).items()
    ]
    tables = [
        table("estimates", "Estimates", result.summary.get("estimates")),
        table("fixed", "Fixed values", result.summary.get("fixed") or None),
    ]
    posterior = result.artifacts.get("mcmc")
    if posterior is not None:
        mcmc_charts, mcmc_tables = mcmc(
            result, parameters=list(decision.get("corner") or [])
        )
        for key, band in result.summary.get("mcmc", {}).get("predictive", {}).items():
            mcmc_charts.append(
                _band_chart(
                    lab,
                    f"mcmc/predictive/{key}",
                    key,
                    {**band, "value": band["median"]},
                    "posterior 5-95 %",
                )
            )
        charts.extend(mcmc_charts)
        tables.extend(mcmc_tables)
    return charts, tables


def _interval(ci: Mapping[str, Any]) -> str:
    """An interval as text, as an undetermined one has no numbers."""
    if ci.get("lower") is None or ci.get("upper") is None:
        return "not determined"
    return f"{ci['lower']:.3g} to {ci['upper']:.3g}"


def _rounded_percent(value: float | None) -> float | None:
    return None if value is None else round(100 * value, 1)


def _experiment(result: StepResult, decision: Mapping[str, Any]) -> tuple[list, list]:
    """Ranking of the experiments, and what the chosen ones would bring."""
    s = result.summary
    ranking = cast(dict[str, dict[str, Any]], s.get("ranking", {}))
    if not ranking:
        return [], []
    chosen = [k for k in decision.get("experiments") or [] if k in ranking]
    # The chosen ones and the best others, in the order of the ranking
    others = [k for k in ranking if k not in chosen]
    shown = {*chosen, *others[: max(_MAX_EXPERIMENTS - len(chosen), 0)]}
    note = (
        f"showing {len(shown)} of {len(ranking)} experiments, all are in the table"
        if len(shown) < len(ranking)
        else None
    )
    bars = [
        series(
            label,
            names,
            [_rounded_percent(ranking[k]["narrower"]) for k in names],
            kind="bar",
            color=color,
        )
        for label, color, names in (
            ("chosen", 0, [k for k in ranking if k in chosen]),
            ("other", 7, [k for k in ranking if k in shown and k not in chosen]),
        )
        if names
    ]
    charts = []
    # No interval to compare with if the data determine no parameter yet
    if any(r["narrower"] is not None for r in ranking.values()):
        charts.append(
            chart(
                "ranking",
                "How much narrower the confidence intervals get",
                bars,
                kind="category",
                y="average narrowing / %",
                note=note,
            )
        )
    simulated = cast(dict[str, dict[str, Any]], s.get("simulated", {}))
    rows = {}
    for name, r in ranking.items():
        row = {
            "measure": r["measure"],
            "cost": r["cost"],
            "intervals narrower / %": _rounded_percent(r["narrower"]),
        }
        if s.get("undetermined"):
            row["newly determines"] = ", ".join(r["determines"])
        if simulated:
            entry = simulated.get(name, {})
            value, se = entry.get("narrower"), entry.get("std_error")
            row["simulated / %"] = (
                entry.get("status")
                if value is None
                else f"{100 * value:.0f}" + ("" if se is None else f" ± {100 * se:.0f}")
            )
        rows[name] = row
    tables = [table("ranking", "Experiments, most useful first", rows)]
    now = cast(dict[str, dict[str, Any]], s.get("intervals", {}))
    level = f"{s.get('confidence', 0.95):.0%}"
    outcomes = result.artifacts.get("outcomes", {})
    for name in chosen:
        after = s["after"][name]
        width = {
            k: _rounded_percent(1 - v["narrower"])
            for k, v in after.items()
            if v["narrower"] is not None
        }
        if width:
            charts.append(
                chart(
                    f"intervals/{name}",
                    f"Confidence intervals after {name}",
                    [series("width left", list(width), width.values(), kind="bar")],
                    kind="category",
                    y="width / % of now",
                    note=_without_width(after),
                )
            )
        tables.append(
            table(
                f"intervals/{name}",
                f"{level} confidence intervals after {name}",
                {
                    k: {
                        "value": now[k]["value"],
                        "now": _interval(now[k]),
                        "expected": _interval(after[k]),
                        "narrower / %": _rounded_percent(after[k]["narrower"]),
                    }
                    for k in after
                },
            )
        )
        outcome = cast("pd.DataFrame | None", outcomes.get(name))
        if outcome is not None and np.isfinite(outcome.index.to_numpy(float)).all():
            charts.append(
                chart(
                    f"outcome/{name}",
                    f"What to measure: {name}",
                    [
                        line
                        for i, col in enumerate(outcome.columns)
                        if len(v := outcome[col].dropna())
                        for line in (
                            series(str(col), v.index, v, kind="points", color=i),
                            series(str(col), v.index, v, color=i),
                        )
                    ],
                    x="time",
                    y="predicted value",
                )
            )
    return charts, tables


def _without_width(after: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Why some parameters have no bar: they have no interval to compare with."""
    new = [k for k, v in after.items() if v["new"]]
    never = [k for k, v in after.items() if v["narrower"] is None and not v["new"]]
    notes = []
    if new:
        notes.append(f"newly determined: {', '.join(new)}")
    if never:
        notes.append(f"still not determined: {', '.join(never)}")
    return "; ".join(notes) or None


###############################################################################
# MCMC
###############################################################################


def _thin(n: int, cap: int) -> np.ndarray:
    """Indices of at most `cap` of `n` items, evenly spaced, the last included."""
    if n <= cap:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, cap).round().astype(int))


def mcmc(
    result: StepResult, *, parameters: Iterable[str] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Charts and tables of the posterior of a step (`artifacts["mcmc"]`).

    - trace per parameter: all chains, thinned to at most 500 draws each
    - marginal histogram per parameter
    - corner plot of at most 1000 evenly thinned draws of `parameters`, by
      default the first six (with a note when there are more)
    - diagnostics: rank-normalised split R-hat and bulk ESS per parameter,
      flagged at R-hat ≥ 1.01 or ESS < 400, and the acceptance per chain

    The chains stay in the step's artifact: the views carry only thinned
    draws. Posterior predictive bands are simulated by the step and read
    from its summary (see `step_view`).

    Parameters
    ----------
    result
        Result of a step with an `McmcResult` in `artifacts["mcmc"]`
    parameters
        Parameters of the corner plot

    """
    res = cast("McmcResult | None", result.artifacts.get("mcmc"))
    if res is None:
        return [], []
    names = list(res.parameter_names)
    chains = np.asarray(res.chains, dtype=float)
    n_chains, n_draws, _ = chains.shape
    charts: list[dict[str, Any]] = []

    draws = _thin(n_draws, _MAX_TRACE_DRAWS)
    for i, name in enumerate(names):
        values = chains[:, :, i]
        charts.append(
            chart(
                f"mcmc/trace/{name}",
                f"Trace of {name}",
                [
                    series(f"chain {c}", draws, _digits(values[c, draws]), color=c)
                    for c in range(n_chains)
                ],
                x="draw",
                y=name,
                y_log=_positive(values),
            )
        )
    flat = chains.reshape(n_chains * n_draws, len(names))
    for i, name in enumerate(names):
        hist, log = _histogram(name, flat[:, i])
        charts.append(
            chart(
                f"mcmc/marginal/{name}",
                f"Posterior of {name}",
                [hist],
                x=name,
                y="density",
                x_log=log,
            )
        )

    chosen = [k for k in dict.fromkeys(parameters or []) if k in names]
    note = None
    if not chosen:
        chosen = names[:_CORNER_DEFAULT]
        if len(names) > len(chosen):
            note = f"showing {len(chosen)} of {len(names)} parameters"
    if len(chosen) >= 2:  # noqa: PLR2004
        rows = flat[_thin(len(flat), _MAX_CORNER_DRAWS)]
        cells: list[list[dict[str, Any] | None]] = []
        for i, yname in enumerate(chosen):
            row: list[dict[str, Any] | None] = []
            yv = rows[:, names.index(yname)]
            for j, xname in enumerate(chosen):
                xv = rows[:, names.index(xname)]
                if j > i:
                    row.append(None)
                elif j == i:
                    hist, log = _histogram(xname, xv)
                    row.append(
                        chart(
                            f"mcmc/corner/{xname}",
                            xname,
                            [hist],
                            x=xname,
                            y="density",
                            x_log=log,
                        )
                    )
                else:
                    row.append(
                        chart(
                            f"mcmc/corner/{xname}/{yname}",
                            f"{xname} vs {yname}",
                            [series("draws", _digits(xv), _digits(yv), kind="points")],
                            x=xname,
                            y=yname,
                            x_log=_positive(xv),
                            y_log=_positive(yv),
                        )
                    )
            cells.append(row)
        charts.append(grid_chart("mcmc/corner", "Posterior draws", cells, note=note))

    s = result.summary.get("mcmc", {})
    r_hat = s.get("r_hat") or res.r_hat().to_dict()
    ess = s.get("ess_bulk") or res.ess().to_dict()
    diagnostics = [{"R-hat": r_hat.get(k), "bulk ESS": ess.get(k)} for k in names]
    flagged = []
    for i, k in enumerate(names):
        rh, n_eff = r_hat.get(k), ess.get(k)
        if rh is None or not math.isfinite(rh) or rh >= _R_HAT_MAX:
            flagged.append((i, 1))
        if n_eff is None or not math.isfinite(n_eff) or n_eff < _ESS_MIN:
            flagged.append((i, 2))
    tables = [
        table(
            "mcmc/diagnostics",
            f"Convergence (flagged: R-hat ≥ {_R_HAT_MAX}, bulk ESS < {_ESS_MIN})",
            pd.DataFrame(diagnostics, index=pd.Index(names, name="parameter")),
            flagged=flagged,
        ),
        table(
            "mcmc/acceptance",
            "Acceptance per chain",
            pd.DataFrame(
                {"acceptance": np.asarray(res.acceptance_rates, dtype=float)},
                index=pd.Index(range(n_chains), name="chain"),
            ),
        ),
    ]
    return charts, [t for t in tables if t is not None]


###############################################################################
# 2D profiles
###############################################################################


def _on_bound(value: float, bound: float | None) -> bool:
    return bound is not None and math.isclose(value, bound, rel_tol=1e-6, abs_tol=1e-12)


def profile_likelihood_2d(
    profile: ProfileLikelihood2D,
    *,
    x_bounds: tuple[float | None, float | None] | None = None,
    chart_id: str = "profile_2d",
) -> dict[str, Any]:
    """Chart of a 2D profile (`identify.profile_likelihood_2d`, slices).

    Shows the evaluated points coloured by their Δ objective, the boundary
    of the joint confidence region per slice (filled markers where the
    profile crossed the threshold, hollow where it stopped at a parameter
    bound or before the threshold: the region is open there), a segment per
    slice and the optimum. A closed outline is drawn only when the region is
    verifiably closed: every slice crossed the threshold on both sides, and
    the profile of `x` crossed it beyond the outermost slices (its
    `x_status`; unknown counts as open), which aren't on a bound of `x`.

    Parameters
    ----------
    profile
        The 2D profile
    x_bounds
        Bounds of the x parameter (None: unbounded), to tell an x profile
        that stopped at a bound
    chart_id
        Id of the chart

    """
    x, y = profile.x, profile.y_name
    points = profile.points
    lower_bound, upper_bound = x_bounds or (None, None)
    out: list[dict[str, Any]] = [
        series(
            "Δ objective",
            points["x"],
            points["y"],
            kind="scatter",
            value=points["delta"],
        )
    ]
    region = profile.region() if not points.empty else pd.DataFrame()
    closed_x: list[float] = []
    closed_y: list[float] = []
    open_x: list[float] = []
    open_y: list[float] = []
    lower_line: list[tuple[float, float]] = []
    upper_line: list[tuple[float, float]] = []
    closed = len(region) >= 2  # noqa: PLR2004
    ends = region.to_dict("index")
    slices = profile.slices
    # The outermost slices close the region in x only where the profile of x
    # crossed the threshold beyond them
    x_lower, x_upper = profile.x_status or ("unknown", "unknown")
    xs = slices["x"].to_numpy(dtype=float) if not slices.empty else np.array([])
    x_min = float(xs.min()) if xs.size else math.nan
    x_max = float(xs.max()) if xs.size else math.nan
    for i, info in zip(slices.index, slices.to_dict("records"), strict=True):
        xv = float(info["x"])
        ys = points.loc[points["slice"] == i, "y"].to_numpy(dtype=float)
        if xv not in ends or ys.size == 0:
            closed = False
            continue
        x_open = (
            _on_bound(xv, lower_bound)
            or _on_bound(xv, upper_bound)
            or (xv == x_min and x_lower != "threshold")
            or (xv == x_max and x_upper != "threshold")
        )
        segment = []
        for side, status in (("lower", "lower_status"), ("upper", "upper_status")):
            bound = float(ends[xv][side])
            crossed = bool(info[status] == "threshold") and math.isfinite(bound)
            if not crossed:
                bound = float(ys.min() if side == "lower" else ys.max())
            if crossed and not x_open:
                closed_x.append(xv)
                closed_y.append(bound)
            else:
                open_x.append(xv)
                open_y.append(bound)
                closed = False
            segment.append(bound)
            (lower_line if side == "lower" else upper_line).append((xv, bound))
        out.append(
            series("slices", [xv, xv], segment, kind="path", color=7, dashed=True)
        )
    if closed_x:
        out.append(
            series("boundary", closed_x, closed_y, kind="points", color=3, marker="o")
        )
    if open_x:
        out.append(
            series(
                "boundary (open)",
                open_x,
                open_y,
                kind="points",
                color=3,
                marker="o",
                hollow=True,
            )
        )
    if closed:
        lower_line.sort()
        upper_line.sort(reverse=True)
        ring = [*lower_line, *upper_line, lower_line[0]]
        out.append(
            series(
                "region",
                [p[0] for p in ring],
                [p[1] for p in ring],
                kind="path",
                color=3,
            )
        )
    out.append(
        series(
            "optimum",
            [profile.optimum[x]],
            [profile.optimum.get(y, math.nan)],
            kind="points",
            color=0,
            marker="*",
        )
    )
    return chart(
        chart_id,
        f"{x} vs {y}",
        out,
        x=x,
        y=y,
        x_log=profile.log_x,
        y_log=profile.log_y,
        note=None if closed else "region not closed: open where markers are hollow",
    )


def overview(lab: FittingLab) -> dict[str, Any]:
    """Steps, their status and gates, and the state of the run."""
    decisions = lab.decisions()
    steps = []
    open_gate: str | None = None
    for i, step in enumerate(STEPS):
        result = lab.results.get(step)
        decision = decisions.get(step)
        steps.append(
            {
                "step": step,
                "number": i,
                "title": TITLES[step],
                "status": step_status(lab.results.get(step)),
                "current": result is not None and lab.is_current(step),
                "duration": None if result is None else result.duration,
                "messages": [] if result is None else list(result.messages),
                "gate": None if decision is None else decision.get("source"),
                "has_options": result is not None and bool(result.options),
            }
        )
        if open_gate is None and result is not None and decision is None:
            open_gate = step
    finished = all(
        step in lab.results and step in decisions and lab.is_current(step)
        for step in STEPS
    )
    return to_json(
        {
            "run_dir": str(lab.store.root),
            "steps": steps,
            "open_gate": open_gate,
            "finished": finished,
            "paused": lab.paused,
            "driven": lab.store.is_driven(),
            "active_time": lab.active_time,
            "time_budget": lab.config.time_budget,
            "config": lab.config.to_dict(),
        }
    )


def step_view(lab: FittingLab, step: str) -> dict[str, Any]:
    """Result, gate and charts of a step."""
    result = lab.results.get(step)
    entry = lab.decisions().get(step)
    out: dict[str, Any] = {
        "step": step,
        "number": STEPS.index(step),  # type: ignore[arg-type]
        "title": TITLES[step],
        "status": step_status(lab.results.get(step)),
        "current": result is not None and lab.is_current(step),
        "result": None if result is None else result.to_dict(),
        "decision": entry,
        "charts": [],
        "tables": [],
    }
    if result is None or result.skipped:
        return to_json(out)
    decision = (entry or {}).get("values", result.proposal)
    if step == "setup":
        charts, tables = _setup(result)
    elif step == "parameters":
        charts, tables = _parameters(result, list(decision.get("parameters", [])))
    elif step == "fit":
        charts, tables = _fit(_with_current(lab, result))
    elif step == "diagnose":
        charts, tables = _diagnose(result)
    elif step == "identifiability":
        charts, tables = _identifiability(result)
    elif step == "uncertainty":
        charts, tables = _uncertainty(lab, result, decision)
    else:
        charts, tables = _experiment(result, decision)
    out["charts"] = [c for c in charts if c is not None]
    out["tables"] = [t for t in tables if t is not None]
    return to_json(out)


def _with_current(lab: FittingLab, result: StepResult) -> StepResult:
    """The fit result with the data it was fitted to (for its charts)."""
    setup = lab.results.get("setup")
    if setup is None or "current" not in setup.artifacts:
        return result
    current = cast(Current, setup.artifacts["current"])
    return replace(result, artifacts={**result.artifacts, "current": current})


###############################################################################
# Progress
###############################################################################


def _group(start: str | None) -> str:
    """The fit a start belongs to: its label without trailing numbers.

    `start/3` → `start`, `a/start/0` → `a/start`, `refit-4711-2` → `refit`;
    numbers that are part of a name stay (`hidden1`).
    """
    if start is None:
        return "fit"
    return re.sub(r"([/_-]\d+)+$", "", start) or start


@dataclass
class StepProgress:
    """Progress of one step.

    Attributes
    ----------
    step
        The step
    started
        Wall-clock time the step started
    finished
        Wall-clock time it finished, None while running
    expected
        Planned runtime (low, typical, high) in seconds, if known
    traces
        Best objective over time per fit group: `[[seconds, best], ...]`
    final
        Final objective of every finished start per group (None: failed)
    best_parameters
        Values of the best evaluation so far per group
    n_evaluations
        Evaluations per start

    """

    step: str
    started: float
    finished: float | None = None
    expected: list[float] | None = None
    passed: bool | None = None
    traces: dict[str, list[list[float]]] = field(default_factory=dict)
    final: dict[str, dict[str, float | None]] = field(default_factory=dict)
    best: dict[str, float] = field(default_factory=dict)
    best_parameters: dict[str, dict[str, float]] = field(default_factory=dict)
    n_evaluations: dict[str, int] = field(default_factory=dict)
    version: int = 0

    def feed(self, ev: Mapping[str, Any]) -> None:
        """Add a fit event."""
        start = ev.get("start")
        group = _group(start)
        key = str(start)
        if (n := ev.get("n_evaluations")) is not None:
            self.n_evaluations[key] = max(self.n_evaluations.get(key, 0), int(n))
        kind = ev.get("kind")
        if kind in ("finished", "failed"):
            value = ev.get("value") if kind == "finished" else None
            self.final.setdefault(group, {})[key] = value
        best = ev.get("best")
        if best is None or not math.isfinite(best):
            return
        if best < self.best.get(group, math.inf):
            self.best[group] = float(best)
            trace = self.traces.setdefault(group, [])
            trace.append([float(ev.get("time", time.time())) - self.started, best])
            if len(trace) > _MAX_TRACE:
                del trace[1:-1:2]
            if ev.get("parameters"):
                self.best_parameters[group] = dict(ev["parameters"])
        self.version += 1

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dict, with the waterfall of every group."""
        now = time.time()
        elapsed = (self.finished or now) - self.started
        eta = None
        if self.expected is not None and self.finished is None:
            eta = [
                max(self.expected[0] - elapsed, 0.0),
                max(self.expected[2] - elapsed, 0.0),
            ]
        return to_json(
            {
                "step": self.step,
                "started": self.started,
                "finished": self.finished,
                "elapsed": elapsed,
                "expected": self.expected,
                "eta": eta,
                "passed": self.passed,
                "n_evaluations": sum(self.n_evaluations.values()),
                "n_finished": sum(len(v) for v in self.final.values()),
                "best": self.best,
                "traces": self.traces,
                "waterfalls": {
                    g: sorted(v for v in f.values() if v is not None)
                    for g, f in self.final.items()
                },
                "n_failed": {
                    g: sum(v is None for v in f.values()) for g, f in self.final.items()
                },
                "version": self.version,
            }
        )


class Progress:
    """Live progress of a run, aggregated from its events.

    Feed it the events of `events.jsonl` (all of them, in order); it keeps
    the progress of the latest run of every step and the run's state.
    """

    def __init__(self) -> None:
        self.steps: dict[str, StepProgress] = {}
        self.running: str | None = None
        self.gate: str | None = None
        self.error: dict[str, Any] | None = None
        self.finished = False

    def feed(self, events: Iterable[Mapping[str, Any]]) -> None:
        """Add events."""
        for ev in events:
            step = ev.get("step")
            if ev.get("source") != "lab":
                if isinstance(step, str) and step in self.steps:
                    self.steps[step].feed(ev)
                continue
            kind = ev.get("kind")
            t = float(ev.get("time", time.time()))
            if kind == "step_started" and isinstance(step, str):
                self.steps[step] = StepProgress(
                    step, started=t, expected=ev.get("expected")
                )
                self.running = step
                self.gate = None
                self.error = None
                self.finished = False
            elif kind == "step_finished" and isinstance(step, str):
                if step in self.steps:
                    self.steps[step].finished = t
                    self.steps[step].passed = ev.get("passed")
                if self.running == step:
                    self.running = None
            elif kind == "step_stopped" and isinstance(step, str):
                if step in self.steps:
                    self.steps[step].finished = t
                if self.running == step:
                    self.running = None
            elif kind == "step_failed":
                self.error = {"step": step, "message": ev.get("message")}
                if self.running == step:
                    self.running = None
            elif kind == "gate_open":
                self.gate = step
            elif kind == "decision" and step == self.gate:
                self.gate = None
            elif kind == "run_finished":
                self.finished = True
                self.gate = None

    def state(self) -> dict[str, Any]:
        """The running step (with ETA), the open gate and errors."""
        running = self.steps.get(self.running) if self.running else None
        return to_json(
            {
                "running": None if running is None else running.to_dict(),
                "gate": self.gate,
                "error": self.error,
                "finished": self.finished,
            }
        )


def live_fit(
    current: Current, parameters: Mapping[str, float]
) -> list[dict[str, Any]] | None:
    """Charts of the data and the model at `parameters`, None if they don't fit."""
    if set(parameters) != set(current.estimates):
        return None
    predictions = simulate_conditions(
        replace(current, estimates=dict(parameters)), dict(parameters)
    )
    return to_json(fit_charts(current, predictions, prefix="live"))
