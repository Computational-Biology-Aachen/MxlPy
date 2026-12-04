# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Robust / pseudo-Bayesian design criteria (#262)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Simulator, design, fit, fns, identify
from mxlpy.design._information import CandidateInformation
from mxlpy.design._robust import _aggregate, _at_sample
from mxlpy.design._select import _weighted_median

T = np.linspace(0.5, 6.0, 12)
A = 2.0
K = 0.7
SIGMA = 0.1
NOISE = fit.Noise(0.02, 0.05)
PARS = {"k1": 1.0, "k2": 0.5}
KS = [0.4, 0.7, 1.1]


def _decay(k: float = K) -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": k})
        .add_variables({"x": A})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


def _inhibited(k1: float, i: float) -> float:
    return k1 / (1 + i)


def _chain() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 1.0, "k2": 0.5, "I": 0.0})
        .add_variables({"x": 1.0, "y": 0.0})
        .add_derived("k1e", fn=_inhibited, args=["k1", "I"])
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1e"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


def _candidates() -> list[design.Candidate]:
    return [
        design.Candidate(
            name="y", observables=["y"], times=T, setup_cost=1.0, sample_cost=0.05
        ),
        design.Candidate(
            name="x", observables=["x"], times=T, setup_cost=1.0, sample_cost=0.05
        ),
        design.Candidate(
            name="xy_inhibited",
            observables=["x", "y"],
            times=T,
            parameters={"I": 2.0},
            setup_cost=3.0,
            sample_cost=0.05,
        ),
    ]


def _early_late() -> list[design.Candidate]:
    return [
        design.Candidate(name="early", observables=["x"], times=T[:3]),
        design.Candidate(name="late", observables=["x"], times=T[-3:]),
    ]


def _quiet(fn: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


###############################################################################
# _aggregate
###############################################################################


def test_aggregate_mean_and_cvar() -> None:
    v = np.array([3.0, 1.0, 2.0, 4.0])
    w = np.array([0.1, 0.2, 0.3, 0.4])
    assert _aggregate(v, w, "mean") == pytest.approx(float(v @ w))
    assert _aggregate(v, w, 1.0) == pytest.approx(float(v @ w))
    assert _aggregate(v, w, 0.0) == 1.0
    # Worst 0.4 of the mass: all of 1.0 (0.2), then 0.2 of the 0.3 at 2.0
    assert _aggregate(v, w, 0.4) == pytest.approx((0.2 * 1.0 + 0.2 * 2.0) / 0.4)
    # Exactly at a boundary
    assert _aggregate(v, w, 0.5) == pytest.approx((0.2 * 1.0 + 0.3 * 2.0) / 0.5)
    # Unnormalised weights
    assert _aggregate(v, 10 * w, 0.4) == pytest.approx(_aggregate(v, w, 0.4))
    # CVaR is continuous in q (no inverse-CDF jumps)
    qs = np.linspace(0.01, 1.0, 100)
    cvar = np.array([_aggregate(v, w, float(q)) for q in qs])
    assert (np.diff(cvar) >= -1e-12).all()
    assert np.abs(np.diff(cvar)).max() < 0.1


def test_aggregate_bad_values() -> None:
    w = np.array([0.0, 0.5, 0.5])
    # Weight-0 samples are skipped, even at -inf / NaN (no 0 * -inf = NaN)
    assert _aggregate(np.array([-math.inf, 1.0, 3.0]), w, "mean") == 2.0
    assert _aggregate(np.array([math.nan, 1.0, 3.0]), w, 0.0) == 1.0
    # NaN counts as -inf, -inf propagates
    assert _aggregate(np.array([0.0, math.nan, 3.0]), w, "mean") == -math.inf
    assert _aggregate(np.array([0.0, -math.inf, 3.0]), w, 0.3) == -math.inf
    assert _aggregate(np.array([0.0, -math.inf, 3.0]), w, 0.0) == -math.inf
    with pytest.raises(ValueError, match="positive weight"):
        _aggregate(np.array([1.0]), np.array([0.0]), "mean")


def test_expected_validation() -> None:
    with pytest.raises(ValueError, match="'mean' or a float"):
        design.Expected(criterion=design.DOptimal(), aggregate="mean_log")  # type: ignore[arg-type]
    for q in (-0.1, 1.5, math.nan):
        with pytest.raises(ValueError, match="'mean' or a float"):
            design.Expected(criterion=design.DOptimal(), aggregate=q)
    with pytest.raises(TypeError, match="'mean' or a float"):
        design.Expected(criterion=design.DOptimal(), aggregate=True)
    with pytest.raises(TypeError, match="already uses the parameter samples"):
        design.Expected(criterion=design.Expected(criterion=design.DOptimal()))
    e = design.Expected(criterion=design.AOptimal(), aggregate=0)
    assert e.uses_samples
    assert e.requires == design.AOptimal().requires


###############################################################################
# Expected over samples, per-sample views
###############################################################################


def test_expected_matches_per_sample_scores() -> None:
    cands = _early_late()
    weights = pd.Series([0.2, 0.5, 0.3])
    posterior = _Posterior(pd.DataFrame({"k": KS}), weights)
    info = design.information(_decay(), posterior, cands, noise=SIGMA)
    alloc = design.Allocation.whole(cands[:1])
    single = np.array(
        [
            design.DOptimal().score(
                design.information(_decay(), {"k": k}, cands, noise=SIGMA), alloc
            )
            for k in KS
        ]
    )
    w = weights.to_numpy()
    mean = design.Expected(criterion=design.DOptimal()).score(info, alloc)
    assert mean == pytest.approx(float(single @ w), rel=1e-10)
    worst = design.Expected(criterion=design.DOptimal(), aggregate=0.0).score(
        info, alloc
    )
    assert worst == pytest.approx(single.min(), rel=1e-10)
    cvar = design.Expected(criterion=design.DOptimal(), aggregate=0.3).score(
        info, alloc
    )
    order = np.argsort(single)
    take = np.clip(0.3 - (np.cumsum(w[order]) - w[order]), 0, w[order])
    assert cvar == pytest.approx(float(take @ single[order] / 0.3), rel=1e-10)


def test_views_share_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    cands = _early_late()
    info = design.information(_decay(), pd.DataFrame({"k": KS}), cands, noise=SIGMA)
    crit = design.Expected(criterion=design.AOptimal())
    alloc = design.Allocation.whole(cands)
    # Lazy computations in a view are written back to the parent, translated
    crit.score(info, alloc)
    assert set(info._jacobians) == {("", i, c.name) for i in range(3) for c in cands}
    view = _at_sample(info, 2)
    assert view is _at_sample(info, 2)
    assert view._jacobians is info._jacobians
    assert view.failed is info.failed
    assert view._targets is info._targets
    assert view.parameters()["k"].tolist() == [KS[2]]
    np.testing.assert_allclose(
        view.jacobian().to_numpy(), info.jacobian(sample=2).to_numpy()
    )
    # A score after that is FIM algebra only
    calls: list[Any] = []
    original = CandidateInformation._compute

    def counted(self: CandidateInformation, *args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CandidateInformation, "_compute", counted)
    crit.score(info, alloc)
    info.prefetch(frozenset({"jacobian"}))
    assert calls == []
    # Target Jacobians are cached by the parent's row too
    target = identify.Prediction(target="x", time=1.0)
    c_view = view.target_jacobian(target)
    c_parent = info.target_jacobian(target, sample=2)
    assert c_parent is c_view
    # A changed prior rebuilds the view (it copies the prior)
    info.prior = pd.DataFrame([[1.0]], index=["k"], columns=["k"])
    rebuilt = _at_sample(info, 2)
    assert rebuilt is not view
    assert rebuilt.prior is info.prior
    with pytest.raises(IndexError):
        _at_sample(info, 3)


def test_view_of_a_view_composes() -> None:
    cands = _early_late()
    info = design.information(_decay(), pd.DataFrame({"k": KS}), cands, noise=SIGMA)
    view = _at_sample(info, 1)
    # New parameter values drop the translation of the replaced model
    other = view._view({"": pd.Series({"k": 2.0})})
    assert other._sample_rows == {}
    fresh = design.information(_decay(), {"k": 2.0}, cands, noise=SIGMA)
    np.testing.assert_allclose(other.jacobian().to_numpy(), fresh.jacobian().to_numpy())
    # and doesn't overwrite the parent's row 0
    np.testing.assert_allclose(
        info.jacobian(sample=0).to_numpy(),
        design.information(_decay(), {"k": KS[0]}, cands, noise=SIGMA)
        .jacobian()
        .to_numpy(),
    )


def _rivals(n_b: int = 3) -> CandidateInformation:
    fitted = fit.Fit(model=_decay(), best_pars={"k": K}, loss=0.0)
    info = design.information(
        {"a": (_decay(), fitted), "b": (_decay(2 * K), fitted)},
        None,
        _early_late(),
        noise=SIGMA,
    )
    # Several samples of b (the private sample axis of a selection)
    ks = np.linspace(1.0, 2.0, n_b)
    info._samples["b"] = pd.DataFrame({"k": ks})
    info.sample_weights["b"] = pd.Series(np.full(n_b, 1 / n_b))
    return info


def test_expected_over_rivals_broadcasts_and_pairs() -> None:
    info = _rivals()
    alloc = design.Allocation.whole(_early_late()[1:])
    crit = design.HunterReiner()
    per_sample = [
        crit.score(info._view({"b": info._samples["b"].iloc[i]}), alloc)
        for i in range(3)
    ]
    value = design.Expected(criterion=crit).score(info, alloc)
    assert value == pytest.approx(float(np.mean(per_sample)), rel=1e-10)
    # Kept models keep their translation in a view of a view
    view = _at_sample(info, 2)
    assert view._sample_rows == {"a": 0, "b": 2}
    assert view._view({"a": pd.Series({"k": 0.1})})._sample_rows == {"b": 2}
    # Unequal counts aren't truncated
    info._samples["a"] = pd.DataFrame({"k": [0.6, 0.8]})
    info.sample_weights["a"] = pd.Series([0.5, 0.5])
    with pytest.raises(ValueError, match="same number"):
        design.Expected(criterion=crit).score(info, alloc)


###############################################################################
# SigmaPoints
###############################################################################


def _unscented_covariance(sp: design.SigmaPoints, log: set[str]) -> np.ndarray:
    s = sp.samples()
    u = np.column_stack(
        [np.log10(s[c]) if c in log else s[c].to_numpy() for c in s.columns]
    )
    w = sp.weights().to_numpy()
    d = u - u[0]
    return (d.T * w) @ d


def test_sigma_points_from_a_covariance() -> None:
    names = ["a", "b", "c"]
    cov = pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.25]],
        index=names,
        columns=names,
    )
    centre = pd.Series({"a": 2.0, "b": 0.5, "c": -1.0})
    for kappa in (0.0, 1.0):
        sp = design.SigmaPoints(cov, parameters=centre, kappa=kappa, log=["a", "b"])
        s, w = sp.samples(), sp.weights()
        assert s.shape == (7, 3)
        assert list(s.columns) == names
        pd.testing.assert_series_equal(s.iloc[0], centre, check_names=False)
        assert w.sum() == pytest.approx(1.0)
        assert w.iloc[0] == pytest.approx(kappa / (3 + kappa))
        assert (w.iloc[1:] == 1 / (2 * (3 + kappa))).all()
        assert bool((s[["a", "b"]].to_numpy() > 0).all())
        np.testing.assert_allclose(
            _unscented_covariance(sp, {"a", "b"}), cov.to_numpy(), atol=1e-14
        )
    # Order of the covariance doesn't matter, the centre's order wins
    shuffled = cov.loc[["c", "a", "b"], ["b", "c", "a"]]
    np.testing.assert_allclose(
        design.SigmaPoints(shuffled, parameters=centre).samples().to_numpy(),
        design.SigmaPoints(cov, parameters=centre).samples().to_numpy(),
    )
    # A singular covariance works (zero spread along its null space)
    singular = pd.DataFrame(np.ones((2, 2)), index=["a", "b"], columns=["a", "b"])
    sp = design.SigmaPoints(singular, parameters=pd.Series({"a": 1.0, "b": 1.0}))
    d = sp.samples().to_numpy() - 1.0
    np.testing.assert_allclose(d[:, 0], d[:, 1], atol=1e-12)


def test_sigma_points_validation() -> None:
    cov = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["a", "b"], columns=["a", "b"])
    centre = pd.Series({"a": 1.0, "b": -1.0})
    with pytest.raises(ValueError, match="needs parameters"):
        design.SigmaPoints(cov)
    with pytest.raises(ValueError, match="kappa"):
        design.SigmaPoints(cov, parameters=centre, kappa=-1.0)
    with pytest.raises(ValueError, match="index and columns"):
        design.SigmaPoints(cov, parameters=pd.Series({"a": 1.0, "c": 1.0}))
    with pytest.raises(ValueError, match="positive centre"):
        design.SigmaPoints(cov, parameters=centre, log=["b"])
    with pytest.raises(ValueError, match="aren't parameters"):
        design.SigmaPoints(cov, parameters=centre, log=["z"])
    with pytest.raises(ValueError, match="symmetric"):
        design.SigmaPoints(cov + np.array([[0, 0.5], [0, 0]]), parameters=centre)
    with pytest.raises(ValueError, match="positive semi-definite"):
        design.SigmaPoints(-cov, parameters=centre)
    with pytest.raises(ValueError, match="at least one parameter"):
        design.SigmaPoints(pd.DataFrame(), parameters=pd.Series(dtype=float))


def _data() -> pd.DataFrame:
    return (
        Simulator(_chain())
        .simulate_time_course(T)
        .get_result()
        .unwrap_or_err()
        .variables
    ).loc[T, ["x", "y"]]


def test_sigma_points_from_a_fim() -> None:
    fim = identify.fisher_information(
        _chain(), _data(), PARS, noise=NOISE, transform="log"
    )
    sp = design.SigmaPoints(fim)
    assert sp.samples().shape == (5, 2)
    pd.testing.assert_series_equal(
        sp.samples().iloc[0], fim.parameters, check_names=False
    )
    np.testing.assert_allclose(
        _unscented_covariance(sp, fim.log_parameters),
        fim.covariance.to_numpy(),
        rtol=1e-10,
        atol=1e-16,
    )
    with pytest.raises(ValueError, match="log= is only for a covariance"):
        design.SigmaPoints(fim, log=["k1"])
    # A rank-deficient FIM warns and names the remedy
    deficient = identify.FisherInformation(
        parameters=pd.Series({"a": 1.0, "b": 2.0}),
        design=pd.DataFrame([[1.0, 1.0], [2.0, 2.0]], columns=["a", "b"]),
        residuals=pd.Series([0.0, 0.0]),
        residual_variance=1.0,
        sigma_estimated=False,
        rtol=1e-10,
    )
    with pytest.warns(UserWarning, match=r"rank 1 < 2.*parameters="):
        design.SigmaPoints(deficient)


###############################################################################
# Selection over samples: vague ridge, prefilter, the parameter-design flow
###############################################################################


def test_vague_ridge_uses_the_weighted_median_over_samples() -> None:
    samples = pd.DataFrame({"k1": [0.5, 1.0, 2.0], "k2": [0.5, 0.5, 0.5]})
    weights = pd.Series([0.0, 0.5, 0.5])
    posterior = _Posterior(samples, weights)
    with pytest.warns(UserWarning, match="vague ridge"):
        d = design.next_experiment(
            _chain(),
            posterior,
            _candidates(),
            criterion=design.Expected(criterion=design.DOptimal()),
            noise=NOISE,
        )
    info = design.information(_chain(), posterior, _candidates(), noise=NOISE)
    total = design.Allocation.whole(_candidates())
    largest = np.array([np.linalg.eigvalsh(info._fisher(total, i))[-1] for i in (1, 2)])
    assert d.ridge == pytest.approx(1e-6 * largest.min(), rel=1e-8)
    assert np.isfinite(d.table["score"].to_numpy(dtype=float)).any()


def test_weighted_median() -> None:
    v = np.array([3.0, 1.0, 2.0])
    assert _weighted_median(v, np.array([1.0, 1.0, 1.0])) == 2.0
    assert _weighted_median(v, np.array([0.1, 0.1, 0.8])) == 2.0
    assert _weighted_median(v, np.array([0.6, 0.2, 0.2])) == 3.0
    assert _weighted_median(v, np.array([0.25, 0.25, 0.5])) == 2.0


def test_parameter_design_flow() -> None:
    """The `_flow_parameter_design` steps up to the robust batch (#262)."""
    data = _data()
    cands = _candidates()
    fim = identify.fisher_information(_chain(), data, PARS, noise=NOISE)
    first = design.next_experiment(
        _chain(),
        PARS,
        cands,
        criterion=design.DOptimal(),
        noise=NOISE,
        prior_information=fim,
    )
    robust = _quiet(
        design.batch,
        _chain(),
        design.SigmaPoints(fim),
        cands,
        k=2,
        criterion=design.Expected(criterion=design.AOptimal()),
        noise=NOISE,
        scheduled=first,
        prefilter=(design.DOptimal(), 2),
    )
    assert int(robust.table["prefiltered"].to_numpy().sum()) == 1
    assert int(robust.table["chosen"].to_numpy().sum()) >= 1
    # The local prefilter criterion is averaged over the samples: same ranking
    # as an explicit Expected
    explicit = _quiet(
        design.batch,
        _chain(),
        design.SigmaPoints(fim),
        cands,
        k=2,
        criterion=design.Expected(criterion=design.AOptimal()),
        noise=NOISE,
        scheduled=first,
        prefilter=(design.Expected(criterion=design.DOptimal()), 2),
    )
    pd.testing.assert_frame_equal(robust.table, explicit.table)


class _Posterior:
    def __init__(self, samples: pd.DataFrame, weights: pd.Series) -> None:
        self._s, self._w = samples, weights

    def samples(self) -> pd.DataFrame:
        return self._s

    def weights(self) -> pd.Series:
        return self._w


def test_expected_discrimination_keeps_warnings_and_table_columns() -> None:
    fitted = fit.Fit(model=_decay(), best_pars={"k": K}, loss=0.0)
    rivals = {"a": (_decay(), fitted), "b": (_decay(2 * K), fitted)}
    designs = []
    for crit in (
        design.BuzziFerraris(),
        design.Expected(criterion=design.BuzziFerraris()),
    ):
        with pytest.warns(UserWarning, match="No prior information"):
            designs.append(
                design.next_experiment(
                    rivals, None, _early_late(), criterion=crit, noise=SIGMA
                )
            )
    pd.testing.assert_frame_equal(designs[0].table, designs[1].table)
