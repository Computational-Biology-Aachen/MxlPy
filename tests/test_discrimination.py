# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Frequentist model-discrimination designs (`mxlpy.design`, #261)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mxlpy import (
    KineticModelBuilder,
    Simulator,
    design,
    distributions,
    fit,
    fns,
    select,
)
from mxlpy.design._discrimination import (
    _bf_dof,
    _confidence_region_worst,
    _difference,
    _region,
)
from mxlpy.design._select import _model_priors

T = np.linspace(0.5, 6.0, 12)
A = 2.0
K = 0.4
C = 0.25
LN10 = math.log(10)


def _decay(k: float = K) -> KineticModelBuilder:
    """x(t) = A exp(-k t)."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": k})
        .add_variables({"x": A})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


def _zero_order(c: float = C) -> KineticModelBuilder:
    """x(t) = A - c t."""
    return (
        KineticModelBuilder()
        .add_parameters({"c": c})
        .add_variables({"x": A})
        .add_reaction("v", fns.constant, args=["c"], stoichiometry={"x": -1})
    )


def _rivals(k: float = K, c: float = C) -> dict[str, tuple[Any, fit.Fit]]:
    out: dict[str, tuple[Any, fit.Fit]] = {}
    for name, model, pars in (
        ("decay", _decay(k), {"k": k}),
        ("zero", _zero_order(c), {"c": c}),
    ):
        out[name] = (model, fit.Fit(model=model, best_pars=pars, loss=0.0))
    return out


def _x(t: np.ndarray, *, k: float = K, c: float = C) -> tuple[np.ndarray, np.ndarray]:
    return A * np.exp(-k * t), A - c * t


def _candidate(
    name: str = "x", times: np.ndarray = T, **kwargs: Any
) -> design.Candidate:
    return design.Candidate(name=name, observables=["x"], times=times, **kwargs)


def _info(
    candidates: list[design.Candidate],
    *,
    noise: Any = 0.1,
    prior: dict[str, Any] | None = None,
    ridge: float = 0.0,
) -> design.CandidateInformation:
    """Information as `batch` sets it up (per-model prior information)."""
    info = design.information(_rivals(), None, candidates, noise=noise)
    info.model_prior = _model_priors(info, prior, ridge=ridge)
    return info


def _quiet(fn: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


PRIOR = {
    "decay": pd.DataFrame([[40.0]], index=["k"], columns=["k"]),
    "zero": pd.DataFrame([[25.0]], index=["c"], columns=["c"]),
}


###############################################################################
# Criteria values against hand-computed formulas
###############################################################################


def test_hunter_reiner_and_kl_with_constant_noise() -> None:
    c = _candidate()
    info = _info([c])
    alloc = design.Allocation.whole([c])
    xa, xb = _x(T)
    hr = design.HunterReiner().pair(info, alloc, "decay", "zero")
    assert hr == pytest.approx(np.sum((xa - xb) ** 2) / 0.01, rel=1e-5)
    # Constant noise: the Jeffreys divergence is the squared difference
    kl = design.KullbackLeibler().pair(info, alloc, "decay", "zero")
    assert kl == pytest.approx(hr, rel=1e-10)
    # Equal model weights 1/2: score = 1/4 pair
    assert design.HunterReiner().score(info, alloc) == pytest.approx(hr / 4)


def test_replicates_scale_the_modular_criteria() -> None:
    c = _candidate()
    info = _info([c], noise=fit.Noise(0.02, 0.1))
    once = design.Allocation.whole([c])
    twice = once.add(once)
    for crit in (design.HunterReiner(), design.KullbackLeibler()):
        assert crit.pair(info, twice, "decay", "zero") == pytest.approx(
            2 * crit.pair(info, once, "decay", "zero"), rel=1e-12
        )


def test_kullback_leibler_with_relative_noise() -> None:
    c = _candidate()
    noise = fit.Noise(0.02, 0.1)
    info = _info([c], noise=noise)
    alloc = design.Allocation.whole([c])
    xa, xb = _x(T)
    va, vb = 0.02**2 + (0.1 * xa) ** 2, 0.02**2 + (0.1 * xb) ** 2
    expected = np.sum(
        0.5 * (va / vb + vb / va) - 1 + 0.5 * (xa - xb) ** 2 * (1 / va + 1 / vb)
    )
    kl = design.KullbackLeibler().pair(info, alloc, "decay", "zero")
    assert kl == pytest.approx(expected, rel=1e-5)
    hr = design.HunterReiner().pair(info, alloc, "decay", "zero")
    assert hr == pytest.approx(np.sum((xa - xb) ** 2 / (0.5 * (va + vb))), rel=1e-5)
    # The variance term separates the models too
    assert kl > np.sum(0.5 * (xa - xb) ** 2 * (1 / va + 1 / vb))


def _raw_jacobians(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dx/dlog10 θ of both rivals (log units)."""
    xa, _ = _x(t)
    return (-t * xa * K * LN10)[:, None], (-t * C * LN10)[:, None]


def test_buzzi_ferraris_matches_the_covariance_formula() -> None:
    c = _candidate()
    info = _info([c], prior=PRIOR)
    alloc = design.Allocation.whole([c])
    xa, xb = _x(T)
    ja, jb = _raw_jacobians(T)
    cov = (
        2 * 0.01 * np.eye(len(T))
        + ja @ np.linalg.inv(PRIOR["decay"].to_numpy()) @ ja.T
        + jb @ np.linalg.inv(PRIOR["zero"].to_numpy()) @ jb.T
    )
    d = xa - xb
    expected = float(d @ np.linalg.solve(cov, d))
    bf = design.BuzziFerraris().pair(info, alloc, "decay", "zero")
    assert bf == pytest.approx(expected, rel=1e-4)
    # Parameter uncertainty lowers the separation below the noise-only value
    assert bf < design.HunterReiner().pair(info, alloc, "decay", "zero") / 2


def test_buzzi_ferraris_without_prior_is_the_limit_of_a_vanishing_prior() -> None:
    c = _candidate()
    alloc = design.Allocation.whole([c])
    none = design.BuzziFerraris().pair(_info([c]), alloc, "decay", "zero")
    tiny = design.BuzziFerraris().pair(_info([c], ridge=1e-9), alloc, "decay", "zero")
    assert none == pytest.approx(tiny, rel=1e-5)
    # It is the misfit both models can't absorb by refitting: the residual of
    # the scaled difference after least squares on both sensitivities
    xa, xb = _x(T)
    ja, jb = _raw_jacobians(T)
    g = np.hstack([ja, jb]) / math.sqrt(2 * 0.01)
    rhs = (xa - xb) / math.sqrt(2 * 0.01)
    delta = np.linalg.lstsq(g, rhs, rcond=None)[0]
    assert none == pytest.approx(float(np.sum((rhs - g @ delta) ** 2)), rel=1e-4)


def test_buzzi_ferraris_without_prior_scores_zero_for_small_designs() -> None:
    # Two samples, one free parameter per model: refits absorb any difference
    c = _candidate(times=np.array([1.0, 3.0]))
    info = _info([c])
    alloc = design.Allocation.whole([c])
    assert design.BuzziFerraris().pair(info, alloc, "decay", "zero") == pytest.approx(
        0.0, abs=1e-8
    )
    rows = _difference(info, alloc, "decay", "zero", jacobian=True)
    assert _bf_dof(info, rows, "decay", "zero") == 0
    rows_p = _difference(_info([c], prior=PRIOR), alloc, "decay", "zero", jacobian=True)
    assert _bf_dof(_info([c], prior=PRIOR), rows_p, "decay", "zero") == 2


def test_box_hill_is_the_jeffreys_divergence_over_every_replicate() -> None:
    times = np.array([1.0, 3.0, 5.0])
    c = _candidate(times=times, replicates=2)
    noise = fit.Noise(0.02, 0.1)
    info = _info([c], noise=noise, prior=PRIOR)
    samples = pd.DataFrame(
        {"x": [2.0, 1.0, 2.0]}, index=pd.Index(times, name="time", dtype=float)
    )
    alloc = design.Allocation(samples={"x": samples}, cost=0.0)
    # Every replicate as its own measurement: noise per replicate, the
    # parameter-induced covariance shared by all replicates
    reps = np.repeat(np.arange(3), [2, 1, 2])
    xa, xb = _x(times)
    ja, jb = _raw_jacobians(times)
    va, vb = 0.02**2 + (0.1 * xa) ** 2, 0.02**2 + (0.1 * xb) ** 2
    sa = np.diag(va[reps]) + (ja @ ja.T / 40.0)[np.ix_(reps, reps)]
    sb = np.diag(vb[reps]) + (jb @ jb.T / 25.0)[np.ix_(reps, reps)]
    d = (xa - xb)[reps]
    ia, ib = np.linalg.inv(sa), np.linalg.inv(sb)
    expected = 0.5 * np.trace(ib @ sa + ia @ sb) - len(d) + 0.5 * d @ (ia + ib) @ d
    bh = design.BoxHill().pair(info, alloc, "decay", "zero")
    assert bh == pytest.approx(expected, rel=1e-4)
    # Without parameter uncertainty it is the Kullback-Leibler criterion
    sharp = {k: v * 1e12 for k, v in PRIOR.items()}
    info_sharp = _info([c], noise=noise, prior=sharp)
    assert design.BoxHill().pair(info_sharp, alloc, "decay", "zero") == pytest.approx(
        design.KullbackLeibler().pair(info_sharp, alloc, "decay", "zero"), rel=1e-6
    )


def test_box_hill_needs_prior_information() -> None:
    c = _candidate()
    with pytest.raises(ValueError, match="positive-definite prior information"):
        design.BoxHill().pair(_info([c]), design.Allocation.whole([c]), "decay", "zero")


###############################################################################
# Weights, tables, checks
###############################################################################


def test_model_weights_and_pair_columns() -> None:
    third = (
        _decay(2 * K),
        fit.Fit(model=_decay(2 * K), best_pars={"k": 2 * K}, loss=0.0),
    )
    models = _rivals() | {"fast": third}
    weights = {"decay": 0.5, "zero": 0.3, "fast": 0.2}
    cands = [_candidate("early", T[:4]), _candidate("late", T[6:])]
    d = design.batch(
        models,
        None,
        cands,
        k=1,
        criterion=design.HunterReiner(),
        model_weights=weights,
        noise=0.1,
        select_samples=False,
    )
    pairs = ["decay vs zero", "decay vs fast", "zero vs fast"]
    assert set(pairs) <= set(d.table.columns)
    np.testing.assert_allclose(d.table[pairs].sum(axis=1), d.table["score"], rtol=1e-12)
    info = design.information(models, None, cands, noise=0.1, model_weights=weights)
    alloc = design.Allocation.whole([cands[1]])
    crit = design.HunterReiner()
    expected = sum(
        weights[a] * weights[b] * crit.pair(info, alloc, a, b)
        for a, b in (("decay", "zero"), ("decay", "fast"), ("zero", "fast"))
    )
    assert crit.score(info, alloc) == pytest.approx(expected, rel=1e-12)
    # A zero weight drops the model's pairs
    info.model_weights = pd.Series({"decay": 0.5, "zero": 0.5, "fast": 0.0})
    assert set(crit._terms(info, alloc)) == {"decay vs zero"}


def test_needs_two_models_and_one_sample() -> None:
    c = _candidate()
    single = design.information(_decay(), {"k": K}, [c], noise=0.1)
    with pytest.raises(ValueError, match="at least two rival models"):
        design.HunterReiner().score(single, design.Allocation.whole([c]))
    samples = design.information(
        _decay(), pd.DataFrame({"k": [K, 1.1 * K]}), [c], noise=0.1
    )
    with pytest.raises(ValueError, match="local criterion"):
        design.HunterReiner().score(samples, design.Allocation.whole([c]))


def test_candidates_must_suit_every_rival() -> None:
    bad = design.Candidate(
        name="bad", observables=["x"], times=T, parameters={"k": 1.0}
    )
    with pytest.raises(
        ValueError, match=r"model 'zero' lacks \['k'\] of candidate 'bad'"
    ):
        design.information(_rivals(), None, [bad])


@pytest.mark.filterwarnings("ignore:No pair of models")
def test_prior_information_per_model() -> None:
    c = _candidate()
    with pytest.raises(TypeError, match="per model"):
        _quiet(design.discriminate, _rivals(), [c], prior_information=PRIOR["decay"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown models"):
        _quiet(
            design.discriminate,
            _rivals(),
            [c],
            prior_information={"other": PRIOR["decay"]},
        )
    with pytest.warns(
        UserWarning, match=r"No prior information for the models \['zero'\]"
    ):
        design.discriminate(
            _rivals(), [c], noise=0.1, prior_information={"decay": PRIOR["decay"]}
        )
    # Units: a FisherInformation-like matrix in natural units is converted per model
    info = _info([c], prior=PRIOR)
    assert set(info.model_prior) == {"decay", "zero"}
    assert info.prior is None


def test_scheduled_experiments_are_new_data_not_prior() -> None:
    # The scheduled experiment's rows enter the difference, P stays the prior
    early, late = _candidate("early", T[:6]), _candidate("late", T[6:])
    d = _quiet(
        design.discriminate,
        _rivals(),
        [late],
        noise=0.1,
        prior_information=PRIOR,
        scheduled=[early],
    )
    info = _info([late, early], prior=PRIOR)
    both = design.Allocation.whole([early]).add(d.allocation)
    crit = design.BuzziFerraris()
    assert d.table.loc["late", "score"] == pytest.approx(
        crit.score(info, both), rel=1e-8
    )
    assert info.model_prior["decay"].to_numpy() == pytest.approx(40.0)


def test_discriminate_chooses_where_the_models_differ() -> None:
    # The rivals agree early (both start at A with similar slopes) and
    # diverge late
    cands = [_candidate("early", T[:3]), _candidate("late", T[-3:])]
    d = design.discriminate(_rivals(), cands, noise=0.05, prior_information=PRIOR)
    assert d.best.name == "late"
    assert d.table.loc["late", "score"] > d.table.loc["early", "score"]


def test_buzzi_ferraris_warns_when_nothing_discriminates() -> None:
    # Nearly identical rivals within large noise
    rivals = {
        "a": (_decay(), fit.Fit(model=_decay(), best_pars={"k": K}, loss=0.0)),
        "b": (
            _decay(1.001 * K),
            fit.Fit(model=_decay(1.001 * K), best_pars={"k": 1.001 * K}, loss=0.0),
        ),
    }
    prior = {"a": PRIOR["decay"], "b": PRIOR["decay"]}
    with pytest.warns(UserWarning, match="can't discriminate"):
        design.discriminate(rivals, [_candidate()], noise=0.5, prior_information=prior)


###############################################################################
# RobustMaxMin
###############################################################################


def _data(noise: float = 0.05) -> dict[str, fit.Condition]:
    t = np.linspace(0.5, 3.0, 6)
    res = Simulator(_decay()).simulate_time_course(t).get_result().unwrap_or_err()
    rng = np.random.default_rng(3)
    df = res.variables.loc[t, ["x"]]
    df = df + rng.normal(scale=noise, size=df.shape)
    return {"first": fit.Condition(df, noise=noise)}


def _fitted(data: dict[str, fit.Condition]) -> select.Selection:
    return select.compare(
        {"decay": _decay(), "zero": _zero_order()},
        data,
        {"k": K, "c": C},
        n_starts=2,
        parallel=False,
    )


def test_robust_max_min_stays_in_the_confidence_regions() -> None:
    data = _data()
    models = _fitted(data)
    c = _candidate(times=np.array([2.0, 4.0, 6.0]))
    info = design.information(models, None, [c], noise=0.05)
    alloc = design.Allocation.whole([c])
    robust = design.RobustMaxMin(data=data, criterion=design.HunterReiner())
    worst_a, worst_b = _confidence_region_worst(robust, info, alloc, "decay", "zero")
    for name, worst in (("decay", worst_a), ("zero", worst_b)):
        region = _region(robust, info, name)
        rise = region.nll({str(k): float(v) for k, v in worst.items()}) - region.nll0
        assert rise <= region.threshold * (1 + 1e-6)
        assert region.threshold == pytest.approx(stats.chi2.ppf(0.95, df=1) / 2)
    nominal = design.HunterReiner().pair(info, alloc, "decay", "zero")
    value = robust.pair(info, alloc, "decay", "zero")
    assert value < nominal
    # The worst case moves the rivals towards each other: the separation at
    # the worst parameters is the robust value
    view = info._view({"decay": worst_a, "zero": worst_b})
    assert value == pytest.approx(
        design.HunterReiner().pair(view, alloc, "decay", "zero")
    )
    # A tiny region keeps the nominal separation
    tight = design.RobustMaxMin(data=data, alpha=1e-6, criterion=design.HunterReiner())
    assert tight.pair(info, alloc, "decay", "zero") == pytest.approx(nominal, rel=1e-3)


def test_robust_max_min_bounds_and_prior() -> None:
    data = _data()
    models = _fitted(data)
    c = _candidate(times=np.array([2.0, 4.0, 6.0]))
    info = design.information(models, None, [c], noise=0.05)
    alloc = design.Allocation.whole([c])
    free = design.RobustMaxMin(data=data, criterion=design.HunterReiner())
    worst, _ = _confidence_region_worst(free, info, alloc, "decay", "zero")
    k_hat = float(info.parameters("decay").iloc[0]["k"])
    k_free = worst.to_dict()["k"]
    assert abs(k_free - k_hat) > 1e-3 * k_hat
    # bounds halfway to the free worst case keep the worst case inside them
    half = abs(k_free - k_hat) / 2
    bounds: dict[str, tuple[float | None, float | None]] = {
        "k": (k_hat - half, k_hat + half)
    }
    bounded = design.RobustMaxMin(
        data=data, criterion=design.HunterReiner(), bounds=bounds
    )
    worst_b, _ = _confidence_region_worst(bounded, info, alloc, "decay", "zero")
    assert k_hat - half - 1e-9 <= worst_b.to_dict()["k"] <= k_hat + half + 1e-9
    assert bounded.pair(info, alloc, "decay", "zero") >= free.pair(
        info, alloc, "decay", "zero"
    ) * (1 - 1e-6)
    # a prior enters the region's objective
    prior = {"k": distributions.Normal(k_hat, 1e-3 * k_hat)}
    tight = design.RobustMaxMin(data=data, criterion=design.HunterReiner(), prior=prior)
    region, free_region = _region(tight, info, "decay"), _region(free, info, "decay")
    far = {"k": k_free}
    assert region.nll(far) - region.nll0 > free_region.nll(far) - free_region.nll0
    worst_p, _ = _confidence_region_worst(tight, info, alloc, "decay", "zero")
    assert abs(worst_p.to_dict()["k"] - k_hat) < abs(k_free - k_hat)
    # linear coordinates by transform
    linear = design.RobustMaxMin(data=data, transform="linear")
    assert not _region(linear, info, "decay").log.any()
    assert _region(free, info, "decay").log.all()


def test_robust_max_min_table_gap_and_checks() -> None:
    data = _data()
    models = _fitted(data)
    cands = [_candidate("early", T[:3]), _candidate("late", T[-3:])]
    robust = design.RobustMaxMin(data=data, criterion=design.HunterReiner())
    d = design.discriminate(models, cands, criterion=robust, noise=0.05)
    assert bool((d.table["gap"] >= -1e-9).all())
    np.testing.assert_allclose(d.table["decay vs zero"], d.table["score"], rtol=1e-12)
    with pytest.raises(ValueError, match="noise for every condition"):
        design.RobustMaxMin(data={"a": fit.Condition(data["first"].data)})
    with pytest.raises(ValueError, match="alpha"):
        design.RobustMaxMin(data=data, alpha=1.0)
