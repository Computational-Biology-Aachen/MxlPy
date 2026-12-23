# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Candidate experiments and local FIM design (`mxlpy.design`, #260)."""

from __future__ import annotations

import itertools as it
import math
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from mxlpy import (
    KineticModelBuilder,
    Simulator,
    design,
    distributions,
    fit,
    fns,
    identify,
    plot,
)
from mxlpy.design._criteria import _marginal, _prior_matrix
from mxlpy.design._information import STEADY, _allocation_rows
from mxlpy.design._select import _brute_force, _greedy, _key, _score

T = np.linspace(0.5, 6.0, 12)
A = 2.0
K = 0.7
SIGMA = 0.1


def _decay(k: float = K) -> KineticModelBuilder:
    """x(t) = A exp(-k t), so dx/dk = -t x."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": k})
        .add_variables({"x": A})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


def _inhibited(k1: float, i: float) -> float:
    return k1 / (1 + i)


def _chain() -> KineticModelBuilder:
    """x -> y -> ∅ with an inhibitor I of the first step."""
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


PARS = {"k1": 1.0, "k2": 0.5}
NOISE = fit.Noise(0.02, 0.05)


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


def _quiet(fn: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


###############################################################################
# Candidate, Allocation
###############################################################################


def test_candidate_validation() -> None:
    c = design.Candidate(name="a", observables=["x"], times=[0.0, 1.0])
    assert isinstance(c, fit.Setting)
    assert c.observables == ("x",)
    np.testing.assert_array_equal(c.times, [0.0, 1.0])
    with pytest.raises(TypeError, match="sequence of names"):
        design.Candidate(name="a", observables="x")
    with pytest.raises(ValueError, match="strictly increasing"):
        design.Candidate(name="a", observables=["x"], times=[1.0, 1.0])
    with pytest.raises(ValueError, match="non-negative"):
        design.Candidate(name="a", observables=["x"], times=[-1.0])
    with pytest.raises(ValueError, match="at least 1"):
        design.Candidate(name="a", observables=["x"], replicates=0)
    with pytest.raises(ValueError, match="setup_cost"):
        design.Candidate(name="a", observables=["x"], setup_cost=-1.0)
    with pytest.raises(ValueError, match="at least 1"):
        design.Candidate(name="a", observables=["x"], min_samples=0)
    with pytest.raises(TypeError, match="min_samples"):
        design.Candidate(name="a", observables=["x"], min_samples=True)
    with pytest.raises(TypeError, match="min_samples"):
        design.Candidate(name="a", observables=["x"], min_samples=1.5)
    with pytest.raises(ValueError, match="exceeds its 2 samples"):
        design.Candidate(name="a", observables=["x", "y"], min_samples=3)
    # Three times, but only two at least min_spacing apart
    with pytest.raises(ValueError, match="exceeds its 2 samples"):
        design.Candidate(
            name="a",
            observables=["x"],
            times=[0.0, 0.5, 1.0],
            min_spacing=0.6,
            min_samples=3,
        )
    design.Candidate(name="a", observables=["x"], times=[0.0, 0.5, 1.0], min_samples=3)
    with pytest.raises(ValueError, match="needs times"):
        design.Candidate(
            name="a", observables=["x"], protocol=pd.DataFrame({"k": [1.0]})
        )


def test_candidate_to_condition() -> None:
    c = design.Candidate(
        name="a", observables=["x"], times=[1.0], parameters={"k": 2.0}, noise=0.1
    )
    data = pd.DataFrame({"x": [1.0]}, index=[1.0])
    cond = c.to_condition(data)
    assert isinstance(cond, fit.Condition)
    assert cond.parameters == {"k": 2.0}
    assert isinstance(cond.noise, float)
    assert cond.noise == pytest.approx(0.1)
    assert cond.data is data
    with pytest.raises(TypeError, match="DataFrame"):
        c.to_condition(pd.Series({"x": 1.0}))
    steady = design.Candidate(name="s", observables=["x"])
    assert isinstance(steady.to_condition(pd.Series({"x": 1.0})).data, pd.Series)


def test_allocation_whole_and_add() -> None:
    a, b = _candidates()[:2]
    whole = design.Allocation.whole([a, b])
    assert whole.cost == pytest.approx(2 * (1.0 + 0.05 * len(T)))
    assert whole.samples["y"].to_numpy().sum() == len(T)
    again = whole.add(design.Allocation.whole([a]))
    # A second run: replicates add up, the setup cost is paid again
    assert again.samples["y"].to_numpy().max() == 2
    assert again.cost == pytest.approx(whole.cost + 1.0 + 0.05 * len(T))
    steady = design.Allocation.whole([design.Candidate(name="s", observables=["x"])])
    assert list(steady.samples["s"].index) == [STEADY]


###############################################################################
# Information rows
###############################################################################


@pytest.mark.parametrize("transform", ["log", None])
def test_jacobian_rows_are_analytic(transform: Literal["log"] | None) -> None:
    c = design.Candidate(name="a", observables=["x"], times=T)
    info = design.information(_decay(), {"k": K}, [c], noise=SIGMA, transform=transform)
    jac = info.jacobian(sample=0)
    x = A * np.exp(-K * T)
    expected = -T * x / SIGMA
    if transform == "log":
        expected = expected * K * math.log(10)
        assert info.log_parameters == {"k"}
    np.testing.assert_allclose(jac["k"].to_numpy(), expected, rtol=1e-5)
    assert list(jac.index.names) == ["candidate", "time", "observable"]
    np.testing.assert_allclose(
        info.predictions(sample=0)["x"].to_numpy(), x, rtol=1e-5, atol=1e-6
    )
    # The information of every sample is J^T J
    fim = info.fisher(design.Allocation.whole([c]))
    np.testing.assert_allclose(fim.to_numpy(), [[np.sum(expected**2)]], rtol=1e-5)


def test_jacobian_matches_fisher_information_of_data() -> None:
    # Same rows as identify.fisher_information for data at the candidate times
    model = _chain()
    c = design.Candidate(name="a", observables=["x", "y"], times=T)
    info = design.information(model, PARS, [c], noise=NOISE, variance_term=True)
    data = (
        Simulator(model).simulate_time_course(T).get_result().unwrap_or_err().variables
    ).loc[T, ["x", "y"]]
    fi = identify.fisher_information(
        model, data, PARS, noise=NOISE, variance_term=True, transform="log"
    )
    np.testing.assert_allclose(
        info.fisher(design.Allocation.whole([c])).to_numpy(),
        fi.matrix.to_numpy(),
        rtol=1e-5,
    )


def test_relative_noise_variance_term() -> None:
    c = design.Candidate(name="a", observables=["x"], times=T)
    noise = fit.Noise(relative=0.1)
    with_term = design.information(_decay(), {"k": K}, [c], noise=noise)
    without = design.information(
        _decay(), {"k": K}, [c], noise=noise, variance_term=False
    )
    alloc = design.Allocation.whole([c])
    # w = 1/sigma² + 2 (sigma'/sigma)² = (1 + 2 b²) / (b ŷ)²
    ratio = with_term.fisher(alloc).iloc[0, 0] / without.fisher(alloc).iloc[0, 0]
    assert ratio == pytest.approx(1 + 2 * 0.1**2, rel=1e-6)


def test_steady_state_and_condition_parameters() -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"kin": 2.0, "kout": 0.5})
        .add_variables({"x": 1.0})
        .add_reaction("vin", fns.constant, args=["kin"], stoichiometry={"x": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["x", "kout"], stoichiometry={"x": -1}
        )
    )
    # x* = kin / kout, the candidate sets kin
    c = design.Candidate(name="ss", observables=["x"], parameters={"kin": 4.0})
    info = design.information(
        model, {"kin": 2.0, "kout": 0.5}, [c], noise=0.1, transform=None
    )
    jac = info.jacobian(sample=0)
    assert list(jac.index) == [("ss", STEADY, "x")]
    # kin is set by the candidate, so its column is 0
    np.testing.assert_allclose(
        jac.loc[("ss", STEADY, "x")].to_numpy(), [0.0, -4.0 / 0.5**2 / 0.1], rtol=1e-4
    )


def test_local_names_of_a_candidate() -> None:
    c = design.Candidate(name="mut", observables=["x"], times=T, local={"k": "k_mut"})
    info = design.information(
        _decay(), {"k": K, "k_mut": 2 * K}, [c], noise=SIGMA, transform=None
    )
    jac = info.jacobian(sample=0)
    x = A * np.exp(-2 * K * T)
    np.testing.assert_allclose(jac["k_mut"].to_numpy(), -T * x / SIGMA, rtol=1e-5)
    np.testing.assert_allclose(jac["k"].to_numpy(), 0.0, atol=1e-12)


def test_wrt_names_and_non_positive_values_stay_linear() -> None:
    c = design.Candidate(name="a", observables=["x"], times=T)
    info = design.information(_decay(), {"k": K}, [c], noise=SIGMA, wrt=["k", "x"])
    assert info.log_parameters == {"k", "x"}
    model = _decay().add_parameters({"offset": 0.0})
    info = design.information(model, {"k": K, "offset": 0.0}, [c], noise=SIGMA)
    assert info.log_parameters == {"k"}
    with pytest.raises(ValueError, match="positive"):
        design.information(
            model, {"k": K, "offset": 0.0}, [c], transform={"offset": "log"}
        )
    with pytest.raises(ValueError, match="neither"):
        design.information(_decay(), {"k": K}, [c], wrt=["nope"])


def test_samples_and_model_axis() -> None:
    c = design.Candidate(name="a", observables=["x"], times=T)
    samples = pd.DataFrame({"k": [0.5, 0.7, 0.9]})
    info = design.information(_decay(), samples, [c], noise=SIGMA)
    assert len(info.sample_weights[""]) == 3
    assert info.jacobian().index.names[0] == "sample"
    with pytest.raises(ValueError, match="local criterion"):
        design.DOptimal().score(info, design.Allocation.whole([c]))

    fitted = fit.Fit(model=_decay(), best_pars={"k": K}, loss=0.0)
    models = {"a": (_decay(), fitted), "b": (_decay(2 * K), fitted)}
    info = design.information(
        models, None, [c], noise=SIGMA, model_weights={"a": 3, "b": 1}
    )
    assert info.models == ["a", "b"]
    assert info.model_weights.to_dict() == pytest.approx({"a": 0.75, "b": 0.25})
    with pytest.raises(ValueError, match="Several models"):
        info.predictions()
    with pytest.raises(ValueError, match="parameters=None"):
        design.information(models, {"k": K}, [c])


def test_allocation_rows() -> None:
    c = design.Candidate(name="a", observables=["x"], times=T)
    info = design.information(_decay(), {"k": K}, [c], noise=SIGMA)
    samples = pd.DataFrame({"x": 0.0}, index=pd.Index(T, name="time"))
    samples.iloc[[0, 3]] = [[2.0], [1.0]]
    alloc = design.Allocation(samples={"a": samples}, cost=0.0)
    rows = _allocation_rows(info.jacobian(sample=0), alloc)
    assert len(rows) == 2
    f = rows.to_numpy().T @ rows.to_numpy()
    np.testing.assert_allclose(f, info.fisher(alloc).to_numpy())


def test_failed_candidate_is_dropped() -> None:
    good = design.Candidate(name="good", observables=["x"], times=T)
    bad = design.Candidate(
        name="bad", observables=["x"], times=T, parameters={"k": math.nan}
    )
    with pytest.warns(UserWarning, match="bad"):
        d = design.next_experiment(
            _decay(), {"k": K}, [good, bad], criterion=design.DOptimal(), noise=SIGMA
        )
    assert d.best.name == "good"
    assert bool(d.table.loc["bad", "failed"])


###############################################################################
# Criteria
###############################################################################


def test_fim_criteria_values() -> None:
    f = np.array([[4.0, 1.0], [1.0, 2.0]])
    p = np.eye(2)
    ev = np.linalg.eigvalsh(f)
    assert design.DOptimal()(f) == pytest.approx(np.log(np.linalg.det(f)))
    assert design.DOptimal()(f, p) == pytest.approx(0.5 * np.log(np.linalg.det(f + p)))
    assert design.AOptimal()(f) == pytest.approx(-np.trace(np.linalg.inv(f)))
    assert design.EOptimal()(f) == pytest.approx(ev[0])
    assert design.ModifiedE()(f) == pytest.approx(-ev[1] / ev[0])
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert design.DOptimal()(singular) == -math.inf
    assert design.AOptimal()(singular) == -math.inf
    assert design.ModifiedE()(singular) == -math.inf
    assert design.EOptimal()(singular) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="positive definite"):
        design.DOptimal()(f, singular)


def test_target_criteria() -> None:
    model = _chain()
    target = identify.Prediction("y", 3.0, parameters={"I": 1.0})
    c = design.Candidate(name="a", observables=["x", "y"], times=T)
    info = design.information(model, PARS, [c], noise=NOISE)
    alloc = design.Allocation.whole([c])
    fim = info.fisher(alloc).to_numpy()
    cvec = info.target_jacobian(target).to_numpy()
    variance = (cvec @ np.linalg.inv(fim) @ cvec.T).item()
    assert design.AOptimal(target=target).score(info, alloc) == pytest.approx(-variance)
    assert design.DOptimal(target=target).score(info, alloc) == pytest.approx(
        -np.log(variance)
    )
    assert design.EOptimal(target=target).score(info, alloc) == pytest.approx(-variance)
    # Observing only x at t=0.5 doesn't bound both parameters: -inf
    one = pd.DataFrame(
        {"x": [1.0] + [0.0] * (len(T) - 1)}, index=pd.Index(T, name="time")
    )
    single = design.Allocation(samples={"a": one}, cost=0.0)
    assert design.AOptimal(target=target).score(info, single) == -math.inf
    too_many = [target.at(t) for t in (1.0, 2.0, 3.0)]
    with pytest.raises(ValueError, match="at most as many targets"):
        design.DOptimal(target=too_many).score(info, alloc)


def test_prior_matrix_marginalises_and_converts_units() -> None:
    m = pd.DataFrame([[2.0, 1.0], [1.0, 3.0]], index=["a", "b"], columns=["a", "b"])
    out = _marginal(m, ["a", "c"])
    assert out.loc["a", "a"] == pytest.approx(2.0 - 1.0 / 3.0)
    assert out.loc["c"].abs().sum() == 0

    # A FisherInformation in linear units converted to the design's log units
    model = _chain()
    data = (
        Simulator(model).simulate_time_course(T).get_result().unwrap_or_err().variables
    ).loc[T, ["x", "y"]]
    linear = identify.fisher_information(model, data, PARS, noise=0.05)
    log = identify.fisher_information(model, data, PARS, noise=0.05, transform="log")
    nominal = pd.Series(PARS)
    for fi in (linear, log):
        converted = _prior_matrix(
            fi, ["k1", "k2"], nominal, ridge=0.0, log={"k1", "k2"}
        )
        assert converted is not None
        np.testing.assert_allclose(
            converted.to_numpy(), log.matrix.to_numpy(), rtol=1e-10
        )
    ridged = _prior_matrix(None, ["k1", "k2"], nominal, ridge=0.5, log=set())
    assert ridged is not None
    np.testing.assert_allclose(ridged.to_numpy(), 0.5 * np.eye(2))

    # A normal prior has curvature 1/scale² (natural), times (θ ln10)² in log10
    prior = {"k1": distributions.Normal(1.0, 0.2), "other": distributions.Normal(0, 1)}
    p = _prior_matrix(prior, ["k1", "k2"], nominal, ridge=0.0, log={"k1"})
    assert p is not None
    assert p.loc["k1", "k1"] == pytest.approx((1.0 * math.log(10)) ** 2 / 0.2**2)
    assert p.loc["k2", "k2"] == 0


###############################################################################
# Selection
###############################################################################


def test_next_experiment_ranks_and_adds_vague_ridge() -> None:
    with pytest.warns(UserWarning, match="vague ridge"):
        d = design.next_experiment(
            _chain(), PARS, _candidates(), criterion=design.DOptimal(), noise=NOISE
        )
    assert d.ridge > 0
    assert set(d.table.index) == {"y", "x", "xy_inhibited"}
    assert int(d.table["chosen"].to_numpy().sum()) == 1
    assert d.table["chosen"].to_dict()[d.best.name] == 1
    # The table is sorted by gain per cost
    gpc = d.table["gain_per_cost"].to_numpy()
    assert (np.diff(gpc[np.isfinite(gpc)]) <= 0).all()
    assert {"score", "gain", "cost", "samples", "scheduled", "failed"} <= set(d.table)
    # The samples behind every row, and what they were computed from
    for name, allocation in d.allocations.items():
        assert allocation.cost == d.table["cost"].to_dict()[name]
    assert set(d.allocations) == set(d.table.index)
    assert d.information is not None
    fim = d.information.fisher(d.allocations["y"])
    assert fim.shape == (len(PARS), len(PARS))


def test_explicit_prior_needs_no_ridge() -> None:
    model = _chain()
    data = (
        Simulator(model).simulate_time_course(T).get_result().unwrap_or_err().variables
    ).loc[T, ["y"]]
    prior = identify.fisher_information(model, data, PARS, noise=NOISE, transform="log")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = design.next_experiment(
            model,
            PARS,
            _candidates(),
            criterion=design.DOptimal(),
            noise=NOISE,
            prior_information=prior,
        )
    assert d.ridge == 0
    # DOptimal with a prior is the Laplace EIG: positive gains in nats
    assert bool((d.table["score"].to_numpy() > 0).all())


def test_brute_force_matches_greedy_on_a_small_pool() -> None:
    model = _chain()
    pool = _candidates()
    info = _quiet(design.information, model, PARS, pool, noise=NOISE)
    info.prior = pd.DataFrame(np.eye(2) * 1e-2, index=info.wrt, columns=info.wrt)
    base = design.Allocation(samples={}, cost=0.0)
    crit = design.DOptimal()
    exact = _brute_force(
        info, crit, pool, 2, base=base, budget=None, select_samples=False
    )
    greedy = _greedy(info, crit, pool, 2, base=base, budget=None, select_samples=False)
    best = max(
        _score(info, crit, base, [design.Allocation.whole([pool[i]]) for i in s])
        for s in it.combinations_with_replacement(range(3), 2)
    )
    assert _score(info, crit, base, exact) == pytest.approx(best)
    # Greedy by gain per cost with equal setup costs of x / y is within the bound
    assert _score(info, crit, base, greedy) <= best + 1e-12


def test_batch_respects_budget_and_allows_repeats() -> None:
    d = _quiet(
        design.batch,
        _chain(),
        PARS,
        _candidates(),
        k=3,
        criterion=design.DOptimal(),
        noise=NOISE,
        budget=4.0,
    )
    assert d.allocation.cost <= 4.0 + 1e-12
    assert 1 <= len(d.candidates) <= 3
    assert int(d.table["chosen"].to_numpy().sum()) == len(d.candidates)
    with pytest.raises(ValueError, match="fits into the budget"):
        _quiet(
            design.batch,
            _chain(),
            PARS,
            _candidates(),
            k=2,
            criterion=design.DOptimal(),
            noise=NOISE,
            budget=0.5,
        )


def test_scheduled_experiments_are_free_and_marked() -> None:
    pool = _candidates()
    first = _quiet(
        design.next_experiment,
        _chain(),
        PARS,
        pool,
        criterion=design.DOptimal(),
        noise=NOISE,
    )
    second = _quiet(
        design.next_experiment,
        _chain(),
        PARS,
        pool,
        criterion=design.DOptimal(),
        noise=NOISE,
        scheduled=first,
        budget=1.5,
    )
    assert bool(second.table.loc[first.best.name, "scheduled"])
    # The scheduled experiment costs nothing: the budget is for the new one only
    assert second.allocation.cost <= 1.5 + 1e-12
    # Candidates of other lists with the same names are different experiments
    with pytest.raises(ValueError, match="Two different candidates"):
        _quiet(
            design.next_experiment,
            _chain(),
            PARS,
            _candidates(),
            criterion=design.DOptimal(),
            noise=NOISE,
            scheduled=first,
        )


def test_sample_selection_spacing_replicates_and_free_samples() -> None:
    c = design.Candidate(
        name="a",
        observables=["x"],
        times=np.linspace(0.1, 6.0, 30),
        sample_cost=0.0,
        setup_cost=1.0,
        replicates=3,
        min_spacing=0.5,
    )
    d = design.next_experiment(
        _decay(), {"k": K}, [c], criterion=design.DOptimal(), noise=SIGMA
    )
    samples = d.allocation.samples["a"]
    chosen = samples.index.to_numpy()[samples["x"].to_numpy() > 0]
    assert (np.diff(chosen) >= 0.5 - 1e-12).all()
    # Free samples: every kept time at the maximum replicates
    assert (samples.loc[chosen, "x"] == 3).all()

    costly = design.Candidate(
        name="b", observables=["x"], times=T, sample_cost=1.0, setup_cost=0.1
    )
    d = design.next_experiment(
        _decay(), {"k": K}, [costly], criterion=design.DOptimal(), noise=SIGMA
    )
    # One parameter: a single, most informative time point (t = 1/k for x)
    picked = d.allocation.samples["b"]
    assert picked.to_numpy().sum() == 1
    t_best = float(picked.index.to_numpy()[picked["x"].to_numpy() > 0][0])
    assert t_best == pytest.approx(T[np.argmin(np.abs(T - 1 / K))])


def test_min_samples_stops_trimming() -> None:
    # One parameter and costly samples: trimming alone keeps one sample
    c = design.Candidate(
        name="b",
        observables=["x"],
        times=T,
        sample_cost=1.0,
        setup_cost=0.1,
        replicates=3,
        min_samples=4,
    )
    d = design.next_experiment(
        _decay(), {"k": K}, [c], criterion=design.DOptimal(), noise=SIGMA
    )
    picked = d.allocation.samples["b"].to_numpy()
    assert np.count_nonzero(picked) == 4
    # Over the budget at the floor: the candidate doesn't fit
    with pytest.raises(ValueError, match="fits into the budget"):
        _quiet(
            design.next_experiment,
            _decay(),
            {"k": K},
            [c],
            criterion=design.DOptimal(),
            noise=SIGMA,
            budget=3.5,
        )


def test_min_samples_short_after_spacing_warns() -> None:
    # Reachable at construction (0, 1, 2), but the information-greedy spacing
    # pass keeps fewer times: then every remaining sample is kept
    c = design.Candidate(
        name="a",
        observables=["x"],
        times=[0.0, 0.6, 1.0, 1.6, 2.0],
        sample_cost=1.0,
        setup_cost=0.1,
        min_spacing=1.0,
        min_samples=3,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d = design.next_experiment(
            _decay(), {"k": K}, [c], criterion=design.DOptimal(), noise=SIGMA
        )
    picked = d.allocation.samples["a"]
    chosen = picked.index.to_numpy()[picked["x"].to_numpy() > 0]
    assert (np.diff(chosen) >= 1.0 - 1e-12).all()
    # Closest pairs drop 0.6, then 2.0, then 1.0 (t = 0 carries no information)
    np.testing.assert_allclose(chosen, [0.0, 1.6])
    assert any("min_samples" in str(w.message) for w in caught)


def test_non_monotone_criterion_still_picks_one() -> None:
    d = _quiet(
        design.batch,
        _chain(),
        PARS,
        _candidates(),
        k=2,
        criterion=design.ModifiedE(),
        noise=NOISE,
    )
    assert len(d.candidates) >= 1


def test_ranking_key() -> None:
    assert _key(1.0, 0.0) > _key(100.0, 1.0)  # free with a positive gain first
    assert _key(2.0, 1.0) > _key(1.0, 1.0)
    assert _key(-1.0, 1.0)[0] == -1
    assert _key(-1.0, 1.0) > _key(-2.0, 0.5)  # non-positive gains: by gain only
    assert _key(1.0, 4.0, ratio=False) > _key(0.5, 0.1, ratio=False)


def test_design_scores_plot() -> None:
    d = _quiet(
        design.next_experiment,
        _chain(),
        PARS,
        _candidates(),
        criterion=design.DOptimal(),
        noise=NOISE,
    )
    fig, ax = plot.design_scores(d)
    assert len(ax.patches) == 3
    plt.close(fig)


def test_partial_singular_prior_with_scheduled_experiments() -> None:
    # The prior only covers k1, the scheduled experiment makes the base full rank:
    # DOptimal needs a positive definite prior, so the vague ridge is added
    pool = _candidates()
    prior = pd.DataFrame([[10.0]], index=["k1"], columns=["k1"])
    with pytest.warns(UserWarning, match="vague ridge"):
        d = design.next_experiment(
            _chain(),
            PARS,
            pool,
            criterion=design.DOptimal(),
            noise=NOISE,
            prior_information=prior,
            scheduled=[pool[2]],
        )
    assert d.ridge > 0


def test_brute_force_prefers_one_strong_run_within_the_budget() -> None:
    strong = design.Candidate(name="strong", observables=["x"], times=T, setup_cost=2.0)
    weak = design.Candidate(name="weak", observables=["x"], times=[5.5], setup_cost=1.0)
    d = _quiet(
        design.batch,
        _decay(),
        {"k": K},
        [strong, weak],
        k=2,
        criterion=design.DOptimal(),
        noise=SIGMA,
        budget=2.0,
        select_samples=False,
    )
    assert [c.name for c in d.candidates] == ["strong"]


def test_rivals_with_different_parameters() -> None:
    fitted_decay = fit.Fit(model=_decay(), best_pars={"k": K}, loss=0.0)
    fitted_chain = fit.Fit(model=_chain(), best_pars=PARS, loss=0.0)
    c = design.Candidate(name="a", observables=["x"], times=T)
    info = design.information(
        {"decay": (_decay(), fitted_decay), "chain": (_chain(), fitted_chain)},
        None,
        [c],
        noise=SIGMA,
    )
    assert info.wrt == ["k", "k1", "k2"]
    assert list(info.jacobian("decay", 0).columns) == ["k"]
    assert list(info.jacobian("chain", 0).columns) == ["k1", "k2"]
    alloc = design.Allocation.whole([c])
    assert info.fisher(alloc, 0, "chain").shape == (2, 2)


def test_prefiltered_candidates_stay_in_the_table() -> None:
    d = _quiet(
        design.next_experiment,
        _chain(),
        PARS,
        _candidates(),
        criterion=design.DOptimal(),
        noise=NOISE,
        prefilter=(design.AOptimal(), 1),
    )
    assert set(d.table.index) == {"y", "x", "xy_inhibited"}
    assert int(d.table["prefiltered"].to_numpy().sum()) == 2


def test_variance_term_reaches_batch_and_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mxlpy.design import _select  # noqa: PLC0415

    seen: list[bool] = []
    original = _select.information  # pyright: ignore[reportPrivateImportUsage]

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["variance_term"])
        return original(*args, **kwargs)

    monkeypatch.setattr(_select, "information", spy)
    c = design.Candidate(name="a", observables=["x"], times=T)
    kwargs: dict[str, Any] = {
        "criterion": design.DOptimal(),
        "noise": fit.Noise(relative=0.1),
        "ridge": 1e-3,
        "select_samples": False,
    }
    default = design.batch(_decay(), {"k": K}, [c], k=1, **kwargs)
    without = design.batch(_decay(), {"k": K}, [c], k=1, variance_term=False, **kwargs)
    design.next_experiment(_decay(), {"k": K}, [c], variance_term=False, **kwargs)
    assert seen == [True, False, False]
    # The variance term adds information: a False optimum is scored without it
    assert without.table["score"].iloc[0] < default.table["score"].iloc[0]


def test_discriminate_forwards_variance_term(monkeypatch: pytest.MonkeyPatch) -> None:
    from mxlpy.design import _discrimination  # noqa: PLC0415

    seen: list[Any] = []
    monkeypatch.setattr(
        _discrimination, "batch", lambda *_, **kw: seen.append(kw["variance_term"])
    )
    design.discriminate({}, [], variance_term=False)
    assert seen == [False]
