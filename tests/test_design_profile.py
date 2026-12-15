# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Profile-likelihood design criteria (#263)."""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Simulator, design, fit, fns, identify
from mxlpy.design._information import _cell_hash
from mxlpy.design._profile import (
    _OPEN,
    _band_failed,
    _capped_ratio,
    _draws,
    _target_predictions,
    _width,
)
from mxlpy.identify._profile import Profile

if TYPE_CHECKING:
    from mxlpy.design._information import CandidateInformation

A = 2.0
K = 0.7
SIGMA = 0.05
T_DATA = np.linspace(0.5, 3.0, 6)


def _decay() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": K})
        .add_variables({"x": A})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


@cache
def _setup() -> tuple[fit.Condition, dict[str, float]]:
    res = Simulator(_decay()).simulate_time_course(T_DATA).get_result().unwrap_or_err()
    df = res.variables.loc[T_DATA, ["x"]]
    df = df + np.random.default_rng(3).normal(scale=SIGMA, size=df.shape)
    fitted = fit.time_course(
        _decay(),
        p0={"k": 0.5},
        data=df,
        loss_fn=fit.GaussianNll(SIGMA),
        minimizer=fit.LeastSquaresMinimizer(),
    ).unwrap_or_err()
    return fit.Condition(df, noise=SIGMA), {"k": float(fitted.best_pars["k"])}


def _candidates() -> list[design.Candidate]:
    return [
        design.Candidate(name="early", observables=["x"], times=[0.25, 0.5]),
        design.Candidate(name="late", observables=["x"], times=[4.0, 6.0]),
    ]


def _info(cands: list[design.Candidate] | None = None) -> CandidateInformation:
    _, pars = _setup()
    return design.information(
        _decay(), pars, cands or _candidates(), noise=SIGMA, transform=None
    )


def _cell_information(cand: design.Candidate) -> tuple[float, np.ndarray]:
    """Fisher information of the data and of each cell (one-parameter linearisation)."""
    data, pars = _setup()
    f0 = float(identify.fisher_information(_decay(), data, pars).matrix.iloc[0, 0])
    t = np.asarray(cand.times, dtype=float)
    return f0, (t * A * np.exp(-pars["k"] * t) / SIGMA) ** 2


def _linear_gain(cand: design.Candidate) -> float:
    """½ log((F0 + F1) / F0): the information gain of the whole candidate."""
    f0, cells = _cell_information(cand)
    return 0.5 * math.log((f0 + cells.sum()) / f0)


def _linear_width(cand: design.Candidate) -> float:
    """Σ ½ log(1 + F_cell / F0): `PredictionWidth` in the linear limit (additive)."""
    f0, cells = _cell_information(cand)
    return float(np.sum(0.5 * np.log1p(cells / f0)))


###############################################################################
# PredictionWidth
###############################################################################


def test_prediction_width_is_the_summed_log_ratio_of_the_bands() -> None:
    data, pars = _setup()
    info = _info()
    pw = design.PredictionWidth(data=data)
    late = info.candidates[1]
    value = pw.score(info, design.Allocation.whole([late]))
    band = identify.prediction_band(
        _decay(), data, pars, prediction="x", times=[4.0, 6.0], parallel=False
    )
    s = (band.upper - band.lower) / (2 * math.sqrt(3.841458820694124))
    expected = float(np.sum(0.5 * np.log1p((s / SIGMA) ** 2)))
    assert value == pytest.approx(expected, rel=1e-6)
    # One parameter, nearly linear: s/sigma is the linearised one
    for c in info.candidates:
        assert pw.score(info, design.Allocation.whole([c])) == pytest.approx(
            _linear_width(c), rel=0.02
        )


def test_prediction_width_replicates_and_cache() -> None:
    data, _ = _setup()
    info = _info()
    pw = design.PredictionWidth(data=data)
    early = info.candidates[0]
    one = design.Allocation.whole([early])
    two = one.add(one)
    s1, s2 = pw.score(info, one), pw.score(info, two)
    assert 0 < s1 < s2 < 2 * s1
    assert pw.score(info, design.Allocation(samples={}, cost=0.0)) == 0.0
    keys = [k for k in info._cache if k[0] == "prediction-width"]
    assert len(keys) == 1
    # Another criterion (or a new information) doesn't reuse the bands
    pw.score(info, design.Allocation.whole(info.candidates))
    assert len([k for k in info._cache if k[0] == "prediction-width"]) == 2
    other = design.PredictionWidth(data=data, alpha=0.9)
    assert other.score(info, one) == pytest.approx(s1, rel=0.05)
    assert len([k for k in info._cache if k[0] == "prediction-width"]) == 3


def test_prediction_width_failed_and_open_cells() -> None:
    data, _ = _setup()
    info = _info()
    pw = design.PredictionWidth(data=data)
    early = info.candidates[0]
    index = pd.Index([0.25, 0.5], name="time", dtype=float)
    key = ("prediction-width", id(pw), "", "early", "x")
    info._cache[key] = (
        pw,
        pd.DataFrame(
            {"lower": [1.0, -np.inf], "upper": [1.2, 1.5], "failed": [False, False]},
            index=index,
        ),
    )
    only_first = design.Allocation(
        samples={"early": pd.DataFrame({"x": [1.0, 0.0]}, index=index)}, cost=0.0
    )
    whole = design.Allocation.whole([early])
    # The open cell ranks first: s/sigma capped
    assert pw.score(info, whole) == pytest.approx(
        pw.score(info, only_first) + 0.5 * math.log1p(_OPEN**2)
    )
    # A failed cell adds nothing: it ranks last without poisoning the score
    # of an allocation (e.g. the scheduled base) that already holds it
    info._cache[key][1].loc[0.5, "failed"] = True
    assert pw.score(info, whole) == pytest.approx(pw.score(info, only_first))
    # A candidate whose simulation failed adds nothing either
    info.failed.append("early")
    assert pw.score(info, whole) == 0.0
    es = design.ExpectedShrinkage(data=data, targets="k")
    assert es.targets == ["k"]
    assert es.score_se(info, whole) == (0.0, 0.0)


def test_free_candidates_and_sample_views_are_rejected() -> None:
    data, _ = _setup()
    free = design.Candidate(
        name="free",
        observables=["x"],
        times=[1.0],
        y0={"x": design.Free(2.0, (1.0, 3.0))},
    )
    with pytest.raises(ValueError, match="Free design variables"):
        _target_predictions(free)
    info = _info()
    alloc = design.Allocation.whole(info.candidates[:1])
    with pytest.raises(ValueError, match="don't average it over samples"):
        design.Expected(criterion=design.PredictionWidth(data=data)).score(info, alloc)


def test_capped_ratio() -> None:
    s = np.array([1.0, np.inf, 0.0, 2.0, 1e9])
    sigma = np.array([2.0, 1.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(_capped_ratio(s, sigma), [0.5, _OPEN, 0.0, _OPEN, _OPEN])


def test_profile_criteria_checks() -> None:
    data, _ = _setup()
    plain = fit.Condition(data.data)
    for make in (
        design.PredictionWidth,
        lambda **kw: design.ExpectedShrinkage(targets=["k"], **kw),
    ):
        with pytest.raises(ValueError, match="noise for every condition"):
            make(data=plain)
        with pytest.raises(ValueError, match="needs a likelihood"):
            make(data=plain, loss_fn=fit.rmse)
        make(data=plain, loss_fn=fit.GaussianNll(SIGMA))
        with pytest.raises(ValueError, match="alpha"):
            make(data=data, alpha=1.0)
        with pytest.raises(ValueError, match="single data set with settings"):
            make(data=fit.Condition(data.data, noise=SIGMA, parameters={"k": K}))
        # Several data sets keep their own settings
        make(data={"a": data, "b": fit.Condition(data.data, noise=SIGMA, y0={"x": A})})
    with pytest.raises(ValueError, match="at least one target"):
        design.ExpectedShrinkage(data=data, targets=[])
    with pytest.raises(ValueError, match="n_draws"):
        design.ExpectedShrinkage(data=data, targets=["k"], n_draws=0)
    # Several parameter samples: a local criterion
    samples = pd.DataFrame({"k": [0.6, 0.8]})
    info = design.information(_decay(), samples, _candidates(), noise=SIGMA)
    alloc = design.Allocation.whole(info.candidates[:1])
    with pytest.raises(ValueError, match="several parameter samples"):
        design.PredictionWidth(data=data).score(info, alloc)
    with pytest.raises(ValueError, match="several parameter samples"):
        design.ExpectedShrinkage(data=data, targets=["k"]).score(info, alloc)
    with pytest.raises(ValueError, match="aren't fitted"):
        design.ExpectedShrinkage(data=data, targets=["kk"]).score(_info(), alloc)


###############################################################################
# ExpectedShrinkage
###############################################################################


def test_expected_shrinkage_matches_the_linearisation() -> None:
    data, _ = _setup()
    info = _info()
    es = design.ExpectedShrinkage(data=data, targets=["k"], seed=1, n_draws=8)
    late = info.candidates[1]
    alloc = design.Allocation.whole([late])
    value, se = es.score_se(info, alloc)
    assert 0 < se < 0.2 * value
    assert value == pytest.approx(_linear_gain(late), abs=4 * se)
    # Cached per allocation, and the same seed gives the same draws
    assert es.score_se(info, alloc) == (value, se)
    again = design.ExpectedShrinkage(data=data, targets=["k"], seed=1, n_draws=8)
    assert again.score_se(_info(), alloc) == pytest.approx((value, se), rel=1e-6)
    # Nothing measured: no shrinkage
    assert es.score_se(info, design.Allocation(samples={}, cost=0.0)) == (0.0, 0.0)


def test_expected_shrinkage_prediction_target_and_seed() -> None:
    data, _ = _setup()
    info = _info()
    target = identify.Prediction("x", 8.0)
    assert isinstance(design.ExpectedShrinkage(data=data, targets=target).seed, int)
    # seeded: 4 se of 6 draws is exceeded by 1 % of the seeds (t with 5 df)
    es = design.ExpectedShrinkage(data=data, targets=target, n_draws=6, seed=0)
    assert es.targets == [target]
    early = design.Allocation.whole(info.candidates[:1])
    value, se = es.score_se(info, early)
    # x(8) is a monotone function of k only: in the linear limit the same
    # relative shrinkage as k
    assert value == pytest.approx(_linear_gain(info.candidates[0]), abs=4 * se)


def test_width_closes_open_sides_and_draws_follow_the_profile() -> None:
    x = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    delta = pd.Series([1.0, 0.0, 0.5, 1.0, 1.5], index=x)
    p = Profile(
        name="k",
        value=1.0,
        log=False,
        threshold=1.92,
        delta=delta,
        parameters=pd.DataFrame({"k": x, "other": 10 * x}, index=x),
        lower_status="bound",
        upper_status="max_steps",
    )
    # Neither side crossed: closed at the extreme points within the threshold
    assert _width(p) == pytest.approx(3.0 - 0.5)
    p.log = True
    assert _width(p) == pytest.approx(math.log10(3.0) - math.log10(0.5))
    p.log = False
    start = pd.Series({"k": 1.0, "other": 10.0, "extra": 5.0})
    draws = _draws(p, start, 4000, seed=7, target=0)
    assert all(d["extra"] == 5.0 for d in draws)
    assert all(d["other"] == pytest.approx(10 * d["k"]) for d in draws)
    ks = pd.Series([d["k"] for d in draws]).value_counts(normalize=True)
    dx = np.array([0.25, 0.5, 0.5, 0.75, 0.5])
    w = np.exp(-delta.to_numpy()) * dx
    np.testing.assert_allclose(ks.reindex(x).to_numpy(), w / w.sum(), atol=0.03)
    # Same (seed, target): same draws
    again = _draws(p, start, 4000, seed=7, target=0)
    assert [d["k"] for d in again] == [d["k"] for d in draws]


def test_cell_hash_is_stable() -> None:
    assert _cell_hash("a", 1.0, "x") == _cell_hash("a", 1.0, "x")
    assert _cell_hash("a", 1.0, "x") != _cell_hash("a", 2.0, "x")
    assert (
        _cell_hash("a", 1.0, "x") == 7665261535883957667
    )  # fixed across processes and runs


def test_next_experiment_with_profile_criteria() -> None:
    data, pars = _setup()
    cands = [
        *_candidates(),
        design.Candidate(name="mid", observables=["x"], times=[1.0, 1.5]),
    ]
    width = design.next_experiment(
        _decay(),
        pars,
        cands,
        criterion=design.PredictionWidth(data=data),
        noise=SIGMA,
        transform=None,
    )
    # The widest bands relative to the noise are where dx/dk = -t x peaks
    # (t = 1/k); additive over cells, so above the joint information gain
    assert str(width.table["gain"].idxmax()) == "mid"
    for c in cands:
        gain = width.table.loc[c.name, "gain"]
        assert gain == pytest.approx(_linear_width(c), rel=0.02)
    assert float(width.table.loc["mid", "gain"]) > 1.05 * _linear_gain(cands[2])
    shrink = design.next_experiment(
        _decay(),
        pars,
        cands,
        criterion=design.ExpectedShrinkage(data=data, targets=["k"], n_draws=3, seed=0),
        prefilter=(design.PredictionWidth(data=data), 2),
        select_samples=False,
        noise=SIGMA,
        transform=None,
    )
    table = shrink.table
    assert bool(table.loc["late", "prefiltered"])
    assert (table.loc[["early", "mid"], "se"] > 0).all()
    assert shrink.best.name in {"early", "mid"}


def test_band_failed_flags() -> None:
    assert not _band_failed(0.0, 1.0, ("threshold", "threshold"))
    assert not _band_failed(-math.inf, 1.0, ("max_steps", "threshold"))
    assert not _band_failed(0.0, math.inf, ("threshold", "bound"))
    assert _band_failed(0.0, 1.0, ("threshold", "failed"))
    # An infinite bound that claims to have crossed the threshold
    assert _band_failed(0.0, math.inf, ("threshold", "threshold"))
