# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Bayesian design criteria: nested-MC EIG, model EIG, predictive divergence (#266)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, design, fns
from mxlpy.design._bayesian import _cells, _nmc_eig
from mxlpy.design._information import _cell_hash
from mxlpy.fit._problem import Prediction

SIGMA = 0.2
PRIOR_MEAN = 1.0
PRIOR_SD = 0.3
TIMES = [0.5, 1.0, 2.0]


def _rate(k: float) -> float:
    return k


def _linear() -> KineticModelBuilder:
    """x(t) = x0 + k t: linear in k."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": PRIOR_MEAN})
        .add_variables({"x": 0.1})
        .add_reaction("v", _rate, args=["k"], stoichiometry={"x": 1})
    )


def _growth() -> KineticModelBuilder:
    """x(t) = x0 exp(k t): a rival of `_linear`."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": PRIOR_MEAN})
        .add_variables({"x": 0.1})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": 1})
    )


def _decay() -> KineticModelBuilder:
    """x(t) = 2 exp(-k t): mildly nonlinear in k."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": 0.7})
        .add_variables({"x": 2.0})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


class _Posterior:
    """Minimal `fit.Posterior`: weighted samples."""

    def __init__(self, samples: pd.DataFrame, weights: pd.Series | None = None) -> None:
        self._samples = samples
        self._weights = (
            pd.Series(np.full(len(samples), 1 / len(samples)))
            if weights is None
            else weights
        )

    def samples(self) -> pd.DataFrame:
        return self._samples

    def weights(self) -> pd.Series:
        return self._weights


def _cloud(n: int, seed: int = 0, sd: float = PRIOR_SD) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"k": PRIOR_MEAN + sd * rng.standard_normal(n)})


def _candidates() -> list[design.Candidate]:
    return [design.Candidate(name=f"t{t}", observables=["x"], times=[t]) for t in TIMES]


def _info(samples: pd.DataFrame, **kwargs: Any) -> design.CandidateInformation:
    kwargs.setdefault("noise", SIGMA)
    return design.information(
        _linear(), samples, _candidates(), transform="linear", **kwargs
    )


def _whole(info: design.CandidateInformation, name: str) -> design.Allocation:
    return design.Allocation.whole([info._candidate(name)])


def _exact(var: float, t: float, n: float = 1.0) -> float:
    """EIG of n replicates at t of x0 + k t with a Gaussian prior of variance var."""
    return 0.5 * math.log1p(var * n * t * t / SIGMA**2)


def test_eig_matches_linear_gaussian() -> None:
    samples = _cloud(1000)
    info = _info(samples)
    var = float(np.var(samples["k"].to_numpy()))
    criterion = design.Eig(n_outer=3000, seed=1)
    for t in TIMES:
        value, se = criterion.score_se(info, _whole(info, f"t{t}"))
        exact = _exact(var, t)
        # Upward O(1/n_inner) bias of nested MC, well below 1% here
        assert abs(value - exact) < 3 * se + 0.01 * exact, (t, value, exact, se)


def test_eig_target_is_exact_on_a_linear_model() -> None:
    samples = _cloud(1000)
    info = _info(samples)
    var = float(np.var(samples["k"].to_numpy()))
    # z = x(3) = x0 + 3k is linear in k: the EIG about z is the one about k
    criterion = design.Eig(
        n_outer=2000, n_inner=1000, seed=2, target=Prediction("x", 3.0)
    )
    for t in TIMES:
        value, se = criterion.score_se(info, _whole(info, f"t{t}"))
        assert abs(value - _exact(var, t)) < 3 * se + 0.02, (t, value)
        assert not criterion._saturated(info, _whole(info, f"t{t}"))


def test_target_predictions() -> None:
    samples = _cloud(5)
    info = _info(samples)
    target = Prediction("x", 3.0)
    z = info.target_predictions(target)
    assert list(z.columns) == ["x"]
    np.testing.assert_allclose(z["x"], 0.1 + 3 * samples["k"], rtol=1e-6)
    one = info.target_predictions([target], sample=2)
    np.testing.assert_allclose(one.to_numpy().ravel(), z.to_numpy()[2])


def test_eig_saturates_beyond_log_ess() -> None:
    # 20 samples and tiny noise: the true EIG (~4.4 nats) is above log 20
    samples = _cloud(20, seed=3)
    with pytest.warns(UserWarning, match="saturated"):
        d = design.next_experiment(
            _linear(),
            samples,
            _candidates(),
            criterion=design.Eig(n_outer=200, seed=0),
            noise=0.005,
            transform="linear",
        )
    assert d.table["saturated"].to_numpy().all()
    assert _exact(
        float(np.var(samples["k"].to_numpy())) * (SIGMA / 0.005) ** 2, 2.0
    ) > math.log(20)


def test_eig_saturation_counts_distinct_rows() -> None:
    # 40 draws of 10 distinct rows: log ESS of the rows (~log 10), not of the draws
    rng = np.random.default_rng(40)
    rows = _cloud(10, seed=41)
    cloud = rows.iloc[rng.integers(0, 10, 40)].reset_index(drop=True)
    info = _info(cloud, noise=0.01)
    criterion = design.Eig(n_outer=200, seed=0)
    a = _whole(info, "t2.0")
    assert criterion._saturated(info, a)
    _, log_ess = _nmc_eig(criterion, info, a)
    assert log_ess is not None
    assert log_ess <= math.log(10) + 1e-9


def test_eig_with_duplicated_samples() -> None:
    # SMC resampling: drawing S of S distinct rows leaves ~37% duplicates
    distinct = _cloud(600, seed=4)
    rng = np.random.default_rng(5)
    resampled = distinct.iloc[rng.integers(0, len(distinct), len(distinct))]
    resampled = resampled.reset_index(drop=True)
    assert 0.3 < 1 - resampled["k"].nunique() / len(resampled) < 0.45
    info = _info(resampled)
    var = float(np.var(resampled["k"].to_numpy()))
    value, se = design.Eig(n_outer=3000, seed=6).score_se(info, _whole(info, "t2.0"))
    exact = _exact(var, 2.0)
    # Leaving out only the own index would leak the duplicates' terms back (+~0.3 nats)
    assert abs(value - exact) < 3 * se + 0.02 * exact, (value, exact)


def test_eig_is_smooth_in_fractional_replicates() -> None:
    info = _info(_cloud(400))
    criterion = design.Eig(n_outer=500, seed=7)

    def score(n: float) -> float:
        cand = info._candidate("t1.0")
        grid = pd.DataFrame({"x": [n]}, index=pd.Index([1.0], name="time"))
        return criterion.score(
            info, design.Allocation(samples={cand.name: grid}, cost=0.0)
        )

    h = 1e-4
    f0, fm, fp = score(1.0), score(1.0 - h), score(1.0 + h)
    slope = (fp - fm) / (2 * h)
    assert slope > 0
    # Common random numbers: the score is a smooth function of n
    assert abs(fp - 2 * f0 + fm) < 1e-6
    assert abs((fp - f0) / h - slope) < 1e-3 * abs(slope) + 1e-6


def test_eig_se_matches_the_seed_to_seed_spread() -> None:
    info = _info(_cloud(300))
    allocation = _whole(info, "t1.0")
    results = [
        design.Eig(n_outer=300, seed=s).score_se(info, allocation) for s in range(30)
    ]
    values = np.array([v for v, _ in results])
    ses = np.array([se for _, se in results])
    ratio = values.std(ddof=1) / ses.mean()
    assert 0.6 < ratio < 1.5, ratio


def test_eig_validation_and_seed() -> None:
    criterion = design.Eig()
    assert isinstance(criterion.seed, int)
    assert f"seed={criterion.seed}" in repr(criterion)
    with pytest.raises(ValueError, match="n_outer"):
        design.Eig(n_outer=1)
    with pytest.raises(ValueError, match="n_inner"):
        design.Eig(n_inner=0)
    info = _info(_cloud(30))
    with pytest.raises(ValueError, match="n_inner"):
        design.Eig(reuse=False, n_inner=30).score(info, _whole(info, "t1.0"))
    single = _info(_cloud(1))
    with pytest.raises(ValueError, match="cloud of parameter samples"):
        design.Eig().score(single, _whole(single, "t1.0"))
    # Nothing allocated: no information
    assert design.Eig(seed=1).score_se(
        info, design.Allocation(samples={}, cost=0.0)
    ) == (
        0.0,
        0.0,
    )


def test_eig_degenerate_cloud() -> None:
    # Nearly all weight on one distinct row: leaving it out leaves no weight
    samples = pd.DataFrame({"k": [1.0, 1.0, 2.0]})
    weights = pd.Series([0.5, 0.5, 1e-15])
    info = _info(_Posterior(samples, weights))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="degenerate"):
        design.Eig(seed=0).score(info, _whole(info, "t1.0"))


def test_eig_without_reuse_and_with_an_inner_subset() -> None:
    samples = _cloud(1500)
    info = _info(samples)
    exact = _exact(float(np.var(samples["k"].to_numpy())), 1.0)
    for criterion in (
        design.Eig(reuse=False, n_inner=1000, n_outer=2000, seed=8),
        design.Eig(n_inner=800, n_outer=2000, seed=8),
    ):
        value, se = criterion.score_se(info, _whole(info, "t1.0"))
        assert abs(value - exact) < 3 * se + 0.02 * exact, (criterion, value, exact)


def test_eig_common_random_numbers() -> None:
    info = _info(_cloud(200))
    criterion = design.Eig(n_outer=100, seed=9)
    a = _whole(info, "t1.0")
    both = a.add(_whole(info, "t2.0"))
    cells = _cells(info, "", both)
    assert cells is not None
    assert cells.hashes == [_cell_hash("t1.0", 1.0, "x"), _cell_hash("t2.0", 2.0, "x")]
    # Same seed: same value, on a fresh information as well
    assert criterion.score(info, a) == criterion.score(_info(_cloud(200)), a)
    # The cached terms are those of this criterion only
    other = design.Eig(n_outer=100, seed=10)
    assert (
        _nmc_eig(other, info, a)[0][0][1].tolist()
        != _nmc_eig(criterion, info, a)[0][0][1].tolist()
    )


def test_eig_detection_limit_censors() -> None:
    samples = _cloud(400)
    free = _info(samples)
    # Everything below the limit: the outcome only says "below", no information
    hidden = _info(samples, noise=_limited(lower=100.0))
    a = _whole(free, "t1.0")
    value, se = design.Eig(seed=11).score_se(hidden, a)
    assert abs(value) < 3 * se + 1e-9
    # A limit in the middle of the predictive keeps part of the information
    mid = _info(samples, noise=_limited(lower=0.1 + PRIOR_MEAN))
    partial, _ = design.Eig(seed=11).score_se(mid, a)
    full, _ = design.Eig(seed=11).score_se(free, a)
    assert 0 < partial < full


def _limited(lower: float) -> Any:
    from mxlpy import fit  # noqa: PLC0415

    return fit.Noise(SIGMA, lower_limit=lower)


def test_eig_agrees_with_the_laplace_eig_near_gaussian() -> None:
    rng = np.random.default_rng(12)
    sd = 0.02
    samples = pd.DataFrame({"k": 0.7 + sd * rng.standard_normal(1500)})
    candidates = [
        design.Candidate(name="early", observables=["x"], times=[0.5]),
        design.Candidate(name="late", observables=["x"], times=[1.5, 3.0]),
    ]
    info = design.information(
        _decay(), samples, candidates, noise=0.02, transform="linear"
    )
    prior = np.array([[1 / float(np.var(samples["k"].to_numpy()))]])
    criterion = design.Eig(n_outer=2000, seed=13)
    for c in candidates:
        a = design.Allocation.whole([c])
        laplace = design.DOptimal()(info._fisher(a, 0), prior)
        value, se = criterion.score_se(info, a)
        assert abs(value - laplace) < 3 * se + 0.05 * laplace, (c.name, value, laplace)


###############################################################################
# Model axis
###############################################################################


def _rivals(weights: dict[str, float]) -> design.CandidateInformation:
    models = {
        "linear": (_linear(), _Posterior(_cloud(200, seed=20, sd=0.1))),
        "growth": (_growth(), _Posterior(_cloud(200, seed=21, sd=0.1))),
    }
    return design.information(
        models,  # type: ignore[arg-type]
        None,
        _candidates(),
        model_weights=weights,
        noise=0.1,
        transform="linear",
    )


def test_model_eig_equals_the_pair_divergence_of_two_models() -> None:
    weights = {"linear": 0.8, "growth": 0.2}
    info = _rivals(weights)
    entropy = -sum(w * math.log(w) for w in weights.values())
    model_eig = design.ModelEig(seed=14)
    divergence = design.PredictiveDivergence(seed=14)
    for t in TIMES:
        a = _whole(info, f"t{t}")
        value, se = model_eig.score_se(info, a)
        pair = divergence.pair(info, a, "linear", "growth")
        assert pair == pytest.approx(value, rel=1e-12)
        assert divergence.score(info, a) == pytest.approx(0.8 * 0.2 * pair)
        assert value <= entropy + 3 * se <= math.log(2) + 3 * se
        assert se > 0


def test_model_eig_separates_and_ranks() -> None:
    info = _rivals({"linear": 0.5, "growth": 0.5})
    model_eig = design.ModelEig(seed=15)
    early = model_eig.score(info, _whole(info, "t0.5"))
    late = model_eig.score(info, _whole(info, "t2.0"))
    # At t = 2 x0 + k t and x0 exp(k t) are far apart, at t = 0.5 barely
    assert late > early
    assert late == pytest.approx(math.log(2), abs=0.02)


def test_model_axis_point_estimates_and_errors() -> None:
    # One parameter vector per model: a point mass, its own sample is kept
    point = {
        "linear": (_linear(), _Posterior(pd.DataFrame({"k": [1.0]}))),
        "growth": (_growth(), _Posterior(pd.DataFrame({"k": [1.0]}))),
    }
    info = design.information(
        point,  # type: ignore[arg-type]
        None,
        _candidates(),
        noise=0.1,
        transform="linear",
    )
    value = design.ModelEig(seed=1).score(info, _whole(info, "t2.0"))
    assert value == pytest.approx(math.log(2), abs=0.02)
    info = _rivals({"linear": 1.0, "growth": 0.0})
    for criterion in (design.ModelEig(), design.PredictiveDivergence()):
        with pytest.raises(ValueError, match="at least two rival models"):
            criterion.score(info, _whole(info, "t1.0"))
    with pytest.raises(ValueError, match="metric"):
        design.PredictiveDivergence(metric="kl")  # type: ignore[arg-type]


def test_predictive_divergence_se_over_three_models() -> None:
    models = {
        "linear": (_linear(), _Posterior(_cloud(100, seed=30, sd=0.1))),
        "growth": (_growth(), _Posterior(_cloud(100, seed=31, sd=0.1))),
        "slow": (_linear(), _Posterior(_cloud(100, seed=32, sd=0.1) * 0.5)),
    }
    info = design.information(
        models,  # type: ignore[arg-type]
        None,
        _candidates(),
        noise=0.1,
        transform="linear",
    )
    divergence = design.PredictiveDivergence(seed=16)
    a = _whole(info, "t1.0")
    value, se = divergence.score_se(info, a)
    assert value == pytest.approx(divergence.score(info, a), rel=1e-12)
    assert 0 < se < value
    w = 1 / 3
    assert value <= 3 * w * w * math.log(2) + 3 * se
    # pair needs the two models only (and positive weights)
    full = divergence._terms(info, a)
    assert full["linear vs growth"] == pytest.approx(
        w * w * divergence.pair(info, a, "linear", "growth"), rel=1e-12
    )
    zero = design.information(
        models,  # type: ignore[arg-type]
        None,
        _candidates(),
        model_weights={"linear": 0.5, "growth": 0.5, "slow": 0.0},
        noise=0.1,
        transform="linear",
    )
    with pytest.raises(ValueError, match="positive weights"):
        divergence.pair(zero, a, "linear", "slow")


def test_discriminate_with_model_eig_has_ties_and_se() -> None:
    models = {
        "linear": (_linear(), _Posterior(_cloud(200, seed=20, sd=0.1))),
        "growth": (_growth(), _Posterior(_cloud(200, seed=21, sd=0.1))),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = design.discriminate(
            models,  # type: ignore[arg-type]
            _candidates(),
            criterion=design.ModelEig(seed=17),
            noise=0.1,
        )
    table = d.table
    assert {"se", "tied"} <= set(table.columns)
    assert not table["tied"].to_dict()[d.best.name]
    assert table["tied"].dtype == bool


def test_next_experiment_warns_about_ties() -> None:
    # Two candidates with the same information (independent noise): tied at this seed
    candidates = [
        design.Candidate(name="a", observables=["x"], times=[1.0]),
        design.Candidate(name="b", observables=["x"], times=[1.0]),
    ]
    with pytest.warns(UserWarning, match="tied"):
        d = design.next_experiment(
            _linear(),
            _cloud(200),
            candidates,
            criterion=design.Eig(n_outer=200, seed=0),
            noise=SIGMA,
            transform="linear",
        )
    assert int(d.table["tied"].to_numpy().sum()) == 1


def test_mark_ties_paired_and_unpaired() -> None:
    from mxlpy.design._select import _mark_ties  # noqa: PLC0415

    rng = np.random.default_rng(0)
    common = rng.standard_normal(100)
    rows: dict[str, dict[str, Any]] = {
        "best": {"score": 1.0, "se": 0.1},
        # Paired: the shared part cancels, the difference 0.05 is resolved
        "close": {"score": 0.95, "se": 0.1},
        # Unpaired (no terms): |0.05| < 2 sqrt(0.1² + 0.1²)
        "loose": {"score": 0.95, "se": 0.1},
        "unscored": {"score": math.nan},
    }
    terms = {
        "best": [(1.0, 1.0 + common)],
        "close": [(1.0, 0.95 + common + 1e-3 * rng.standard_normal(100))],
    }
    _mark_ties(rows, terms, "best")
    assert rows["best"]["tied"] is False
    assert rows["close"]["tied"] is False
    assert rows["loose"]["tied"] is True
    assert "tied" not in rows["unscored"]
