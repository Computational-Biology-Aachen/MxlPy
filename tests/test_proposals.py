# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Mechanism proposals from learned corrections (#268)."""

from __future__ import annotations

import dataclasses
import math
import warnings
from typing import cast

import numpy as np
import pandas as pd
import pytest
import sympy

from mxlpy import KineticModelBuilder, Simulator, fit, fns, select
from mxlpy.fit.abstract import as_conditions
from mxlpy.select import _adequacy, _proposals

T = np.linspace(0, 8, 13)
SIGMA = 0.01


def _mechanistic() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": 1.0})
        .add_variables({"S": 1.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "P": 1}
        )
    )


def _degrading() -> KineticModelBuilder:
    """The mechanistic model plus the degradation of P it misses."""
    return (
        _mechanistic()
        .add_parameter("kd", 0.3)
        .add_reaction(
            "v2", fns.mass_action_1s, args=["P", "kd"], stoichiometry={"P": -1}
        )
    )


def _inhibited() -> KineticModelBuilder:
    """The mechanistic model with v1 inhibited by its product."""
    s, p, k = sympy.symbols("S P k")
    return (
        KineticModelBuilder()
        .add_parameters({"k": 1.0, "ki": 0.2})
        .add_variables({"S": 1.0, "P": 0.0})
        .add_reaction(
            "v1",
            k * s / (1 + p / sympy.Symbol("ki")),
            stoichiometry={"S": -1, "P": 1},
        )
    )


def _intermediate() -> KineticModelBuilder:
    """S -> X -> P: the mechanistic model misses the delay through X."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": 1.0, "kx": 0.7})
        .add_variables({"S": 1.0, "X": 0.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "X": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["X", "kx"], stoichiometry={"X": -1, "P": 1}
        )
    )


def _conditions(truth: KineticModelBuilder) -> dict[str, fit.Condition]:
    out = {}
    for i, s0 in enumerate((0.8, 1.0, 1.2)):
        m = truth.update_variable("S", s0)
        res = Simulator(m).simulate_time_course(T).get_result().unwrap_or_err()
        df = res.variables.loc[:, ["S", "P"]]
        rng = np.random.default_rng(i)
        out[f"S0={s0}"] = fit.Condition(
            df + SIGMA * rng.standard_normal(df.shape), y0={"S": s0}
        )
    return out


def _check(
    truth: KineticModelBuilder, corrections: select.CorrectionLibrary
) -> select.Adequacy:
    """An adequacy result with fitted corrections, without its CV / bootstrap / profiles."""
    model = _mechanistic()
    noisy, sources = _adequacy._with_noise(_conditions(truth), SIGMA)
    settings = _adequacy._Settings(bounds=None, prior=None)
    base_pars, base_loss = _adequacy._fit_base(model, noisy, {"k": 1.0}, settings)
    names = corrections.names()
    models = {
        n: _adequacy._augmented_model(model, n, corrections, seed=0) for n in names
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fits = {
            n: _adequacy._augment(models[n], noisy, base_pars, settings) for n in names
        }
    table = pd.DataFrame(
        {"nll": {"base": base_loss} | {n: f.loss for n, f in fits.items()}}
    )
    return select.Adequacy(
        triggered=pd.Series(dtype=bool),
        table=table,
        best=min(fits, key=lambda n: fits[n].loss),
        noise=pd.Series({"S": SIGMA, "P": SIGMA}),
        noise_source=sources,
        _fits=fits,
        _models=models,
        _base=(model, base_pars),
        _data=noisy,
        _base_loss=base_loss,
    )


# Takes about a minute on one core, in the setup of whichever test a worker runs
# first: every test that uses it needs a longer timeout
@pytest.fixture(scope="module")
def degradation() -> select.Adequacy:
    return _check(_degrading(), select.CorrectionLibrary(additive=["P"]))


@pytest.fixture(scope="module")
def degradation_proposals(degradation: select.Adequacy) -> select.Proposals:
    return select.propose_mechanisms(degradation, correction="additive P")


###############################################################################
# Library and screen
###############################################################################


def _states() -> pd.DataFrame:
    t = np.linspace(0, 8, 50)
    index = pd.MultiIndex.from_product([["a"], t], names=["data", "time"])
    return pd.DataFrame({"S": 2 * np.exp(-t), "P": 2 - 2 * np.exp(-t)}, index=index)


def test_default_library_features() -> None:
    lib = select.RateLawLibrary.default()
    assert set(lib.kinds.values()) == {"rate", "factor"}
    states = _states()
    features = lib.features(states)
    assert features.index.equals(states.index)
    rms = np.sqrt(np.mean(np.square(states), axis=0))
    s = states["S"] / rms["S"]
    np.testing.assert_allclose(features["mass_action(S)"], s)
    np.testing.assert_allclose(features["mm(S; km=0.3)"], s / (0.3 + s))
    np.testing.assert_allclose(features["constant()"], 1.0)
    # a factor column is g - 1
    p = states["P"] / rms["P"]
    np.testing.assert_allclose(features["inhibition(P; ki=1, n=2)"], 1 / (1 + p**2) - 1)
    # x·y and y·x are the same column, kept once
    assert "mass_action_2(S, P)" in features
    assert "mass_action_2(P, S)" not in features
    assert np.isfinite(features.to_numpy()).all()


def test_library_validation() -> None:
    with pytest.raises(ValueError, match="without a kind"):
        select.RateLawLibrary(terms={"f": _proposals._mass_action})
    with pytest.raises(ValueError, match="unknown terms"):
        select.RateLawLibrary(terms={}, kinds={"f": "rate"})
    with pytest.raises(ValueError, match="aren't arguments"):
        select.RateLawLibrary(
            terms={"f": _proposals._mm}, grids={"f": {"kx": [1.0]}}, kinds={"f": "rate"}
        )
    with pytest.raises(ValueError, match="scaled_by"):
        select.RateLawLibrary(
            terms={"f": _proposals._mm},
            grids={"f": {"km": [1.0]}},
            kinds={"f": "rate"},
            scaled_by={"f": {"km": "y"}},
        )


def test_stlsq_thresholds_small_coefficients() -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.standard_normal((100, 3)), columns=["a", "b", "c"])
    y = pd.Series(2 * x["a"] - 0.5 * x["c"] + 0.01 * x["b"])
    coef = _proposals._stlsq(x, y, threshold=0.1)
    assert coef.to_dict()["b"] == 0
    # the remaining terms are refitted without b
    refit = np.linalg.lstsq(x[["a", "c"]].to_numpy(), y.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(coef[["a", "c"]], refit, rtol=1e-12)


def _rows(delta: pd.Series, base: pd.Series | None = None) -> _proposals._Rows:
    states = _states()
    return _proposals._Rows(
        states=states,
        delta=delta.to_frame(),
        base=(
            pd.DataFrame(np.nan, index=states.index, columns=[delta.name])
            if base is None
            else base.to_frame()
        ),
        weight=np.full(len(states), 1 / len(states)),
        span=8.0,
    )


def test_screen_finds_exact_rate_term_with_back_scaled_coefficient() -> None:
    states = _states()
    rms = float(np.sqrt(np.mean(np.square(states["P"]))))
    km = 0.3 * rms
    delta = pd.Series(-0.4 * states["P"] / (km + states["P"]), name="P")
    candidates = _proposals._best_subset(
        select.RateLawLibrary.default(),
        _rows(delta),
        "P",
        kind="rate",
        max_terms=2,
        n=5,
        n_data=39,
    )
    best = candidates[0]
    assert [f.name for f in best.features] == ["mm(P; km=0.3)"]
    assert best.coefficients == pytest.approx([-0.4], rel=1e-8)
    assert best.r2 == pytest.approx(1.0)
    assert len(candidates) == 5
    # at most two proposals per family (species set, signs)
    families = [c.family for c in candidates]
    assert all(families.count(f) <= 2 for f in families)
    # one grid variant per (template, species)
    assert len({c.key for c in candidates}) == len(candidates)


def test_screen_factor_on_reaction_rate() -> None:
    states = _states()
    rms = float(np.sqrt(np.mean(np.square(states["P"]))))
    v = pd.Series(1.3 * states["S"], name="v1")
    delta = pd.Series(v * (1 / (1 + (states["P"] / rms) ** 2) - 1), name="v1")
    best = _proposals._best_subset(
        select.RateLawLibrary.default(),
        _rows(delta, v),
        "v1",
        kind="factor",
        max_terms=2,
        n=3,
        n_data=39,
    )[0]
    assert [f.name for f in best.features] == ["inhibition(P; ki=1, n=2)"]
    assert best.coefficients == pytest.approx([1.0])


def test_build_model_names_starts_and_label() -> None:
    states = _states()
    rms = float(np.sqrt(np.mean(np.square(states["P"]))))
    delta = pd.Series(-0.4 * states["P"] / (0.3 * rms + states["P"]), name="P")
    lib = select.RateLawLibrary.default()
    rows = _rows(delta)
    best = _proposals._best_subset(
        lib, rows, "P", kind="rate", max_terms=1, n=1, n_data=39
    )[0]
    proposal = _proposals._build_model(
        _mechanistic(), best, lib, rows, target="P", mechanism="additive"
    )
    assert proposal.label == "P · MM(P) sink"
    assert not proposal.conserves_mass
    m = proposal.model
    values = m.get_parameter_values()
    assert values["k_mm_P_P"] == pytest.approx(0.4)
    assert values["km_mm_P_P"] == pytest.approx(0.3 * rms)
    assert proposal.scaled == {"km_mm_P_P": "P"}
    assert proposal.bounds["km_mm_P_P"] == (0.0, None)
    assert "term_mm_P_P" in m.get_term_names()
    # the term reproduces the correction it was regressed on
    contribution = m.get_term_contributions({"S": 1.0, "P": 0.5}).to_dict()[
        "term_mm_P_P"
    ]
    assert contribution == pytest.approx(-0.4 * 0.5 / (0.3 * rms + 0.5))


###############################################################################
# Proposals
###############################################################################


@pytest.mark.timeout(900)
def test_missing_degradation_is_proposed(
    degradation: select.Adequacy, degradation_proposals: select.Proposals
) -> None:
    table = degradation_proposals.table
    assert list(table.columns) == [
        "terms",
        "target",
        "mechanism",
        "screen_aicc",
        "r2",
        "n_params",
        "nll",
        "aicc",
        "delta_aicc",
        "conserves_mass",
        "linear_regime",
    ]
    assert "base" in table.index
    assert table["aicc"].is_monotonic_increasing
    top = table.iloc[0]
    assert top.name == "P · mass action(P) sink"
    assert top["delta_aicc"] == 0
    assert top["target"] == "P"
    assert top["mechanism"] == "additive"
    assert not top["conserves_mass"]
    assert top["nll"] < table.loc["base", "nll"]
    # the base refit has the likelihood of the adequacy check's base fit
    assert float(table.loc["base", "nll"]) == pytest.approx(
        degradation.table.loc["base", "nll"], rel=1e-6
    )
    assert int(table.loc["base", "n_params"]) == 1
    assert (table.drop(index="base")["n_params"].to_numpy() > 1).all()

    rivals = degradation_proposals.rivals()
    assert set(rivals) == {*table.index}
    model, refit = rivals["P · mass action(P) sink"]
    kd = model.get_parameter_values()["k_mass_action_P_P"]
    assert kd == refit.best_pars["k_mass_action_P_P"]
    assert kd == pytest.approx(0.3, rel=0.1)
    assert refit.loss == pytest.approx(top["nll"])
    corrected = degradation_proposals.rivals(include_corrected=True)
    assert "corrected: additive P" in corrected
    assert "adequacy" in corrected["corrected: additive P"][0].get_raw_hidden_states()
    assert "base" not in degradation_proposals.rivals(include_base=False)


@pytest.mark.timeout(900)
def test_input_validation(degradation: select.Adequacy) -> None:
    for kwargs in ({"max_terms": 0}, {"n_proposals": 0}):
        with pytest.raises(ValueError, match="at least 1"):
            select.propose_mechanisms(degradation, correction="additive P", **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="library is empty"):
        select.propose_mechanisms(
            degradation, correction="additive P", library=select.RateLawLibrary()
        )
    with pytest.raises(ValueError, match="no correction"):
        select.propose_mechanisms(degradation, correction="base")


@pytest.mark.timeout(900)
def test_zero_correction_has_nothing_to_explain(
    degradation: select.Adequacy, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _proposals._states(degradation, "additive P")
    rows.delta.loc[:, :] = 0.0
    monkeypatch.setattr(_proposals, "_states", lambda *_: rows)
    with pytest.raises(ValueError, match="nothing to explain"):
        select.propose_mechanisms(degradation, correction="additive P")


@pytest.mark.timeout(900)
def test_dense_rows(degradation: select.Adequacy) -> None:
    rows = _proposals._states(degradation, "additive P")
    assert list(rows.states.columns) == ["S", "P"]  # no inputs: same parameters
    assert len(rows.states) == 3 * _proposals._N_ROWS
    assert rows.states.index.equals(rows.delta.index)
    assert list(rows.delta.columns) == ["P"]
    # the correction at the data times
    learned = degradation.correction("additive P").loc["S0=1.0"]["adequacy_P"]
    dense = rows.delta.loc["S0=1.0"]["P"]
    np.testing.assert_allclose(
        np.interp(learned.index, dense.index, dense), learned, rtol=1e-3, atol=1e-6
    )
    np.testing.assert_allclose(rows.weight.sum(), 3.0)


@pytest.mark.timeout(900)
def test_product_inhibition_is_proposed() -> None:
    check = _check(_inhibited(), select.CorrectionLibrary(relative=["v1"]))
    proposals = select.propose_mechanisms(
        check, correction="relative v1", n_proposals=3
    )
    top = proposals.table.iloc[0]
    assert top.name == "v1 · inhibition by P"
    assert top["mechanism"] == "relative"
    assert top["conserves_mass"]
    model, refit = proposals.rivals()[str(top.name)]
    values = model.get_parameter_values()
    # Ki and n trade off against k: within the noise of the true values
    assert 0.1 < values["ki_inhibition_P_v1"] < 0.4
    assert 1.0 <= values["n_inhibition_P_v1"] < 1.5
    truth = {"k": 1.0, "ki_inhibition_P_v1": 0.2, "n_inhibition_P_v1": 1.0}
    assert refit.loss <= _adequacy._nll(model, as_conditions(check._data), truth)
    assert refit.loss < float(proposals.table.loc["base", "nll"])


def test_best_subset_skips_a_singular_gram(monkeypatch: pytest.MonkeyPatch) -> None:
    # test_product_inhibition_is_proposed failed on CI with "Singular matrix":
    # two near-duplicate columns whose Gram passes the condition guard
    # (cond ≈ 6e15) while LU finds an exactly zero pivot
    rng = np.random.default_rng(393)
    x = rng.standard_normal(50)
    y = x * (1 + 1e-15 * rng.standard_normal(50))
    a = np.column_stack([x, y]) / np.linalg.norm(np.column_stack([x, y]), axis=0)
    g = a.T @ a
    if np.linalg.cond(g) > _proposals._MAX_CONDITION**2:
        pytest.skip("this BLAS rounds the Gram differently")
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        np.linalg.solve(g, [1.0, 1.0])

    library = select.RateLawLibrary()
    columns = [
        (
            _proposals._Feature(
                name=n, template=n, kind="rate", species=("S",), params={}
            ),
            v,
        )
        for n, v in (("f", x), ("g", y))
    ]
    monkeypatch.setattr(library, "_features", lambda *_, **__: columns)
    frame = pd.DataFrame({"P": 2 * x})
    rows = _proposals._Rows(
        states=frame, delta=frame, base=frame, weight=np.ones(50), span=1.0
    )
    candidates = _proposals._best_subset(
        library, rows, "P", kind="rate", max_terms=2, n=3, n_data=50
    )
    assert [[f.name for f in c.features] for c in candidates] == [["f"], ["g"]]


@pytest.mark.timeout(900)
def test_missing_intermediate_is_proposed() -> None:
    check = _check(_intermediate(), select.CorrectionLibrary(hidden_states=[1]))
    proposals = select.propose_mechanisms(check, correction="hidden_states=1")
    table = proposals.table
    assert set(table.index) == {"base", "intermediate v1→z→P"}
    top = table.iloc[0]
    assert top.name == "intermediate v1→z→P"
    assert top["mechanism"] == "intermediate"
    assert math.isnan(top["screen_aicc"])
    model, _ = proposals.rivals()["intermediate v1→z→P"]
    assert model.get_initial_conditions()["z_v1_P"] == 0.0
    assert model.get_parameter_values()["kz_v1_P"] == pytest.approx(0.7, rel=0.1)


@pytest.mark.timeout(900)
def test_not_best_correction_warns(
    degradation: select.Adequacy, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop(*_: object, **__: object) -> None:
        msg = "stop"
        raise RuntimeError(msg)

    monkeypatch.setattr(_proposals, "_states", stop)
    check = dataclasses.replace(degradation, best="base")
    with (
        pytest.warns(UserWarning, match="selected 'base'"),
        pytest.raises(RuntimeError, match="stop"),
    ):
        select.propose_mechanisms(check, correction="additive P")


def _candidate(
    names: list[str], coefficients: list[float], aicc: float
) -> _proposals._Candidate:
    return _proposals._Candidate(
        features=[
            _proposals._Feature(
                name=n,
                template=n.split("(")[0],
                kind="rate",
                species=(n[-2],),
                params={},
            )
            for n in names
        ],
        coefficients=coefficients,
        screen_aicc=aicc,
        r2=math.nan,
    )


def test_choose_shares_proposals_by_size_and_caps_families() -> None:
    pairs = [_candidate(["a(X)", "b(Y)"], [1.0, -1.0], -100.0 - i) for i in range(4)]
    singles = [
        _candidate(["a(X)"], [1.0], -50.0),
        _candidate(["b(X)"], [1.0], -49.0),
        _candidate(["c(X)"], [1.0], -48.0),  # third of family ({X}, +)
        _candidate(["c(Y)"], [-1.0], -47.0),
    ]
    chosen = _proposals._choose(pairs + singles, n=5, max_terms=2)
    sizes = [len(c.features) for c in chosen]
    # 3 singles (5 // 2 + remainder) and 2 pairs; the family cap applies to both
    assert sorted(sizes) == [1, 1, 1, 2, 2]
    assert [c.screen_aicc for c in chosen] == sorted(c.screen_aicc for c in chosen)
    assert _candidate(["c(X)"], [1.0], -48.0).screen_aicc not in [
        c.screen_aicc for c in chosen
    ]
    # a size without enough candidates leaves its slots to the others
    assert len(_proposals._choose(pairs[:1] + singles, n=4, max_terms=2)) == 4


def test_stlsq_prescreen_keeps_the_true_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_proposals, "_EXHAUSTIVE_MAX", 0)
    states = _states()
    delta = pd.Series(-0.2 * states["P"], name="P")
    best = _proposals._best_subset(
        select.RateLawLibrary.default(),
        _rows(delta),
        "P",
        kind="rate",
        max_terms=2,
        n=3,
        n_data=39,
    )[0]
    assert [f.name for f in best.features] == ["mass_action(P)"]
    # the coefficient of P / RMS(P)
    rms = float(np.sqrt(np.mean(np.square(states["P"]))))
    assert best.coefficients == pytest.approx([-0.2 * rms], rel=1e-8)


def test_labels_are_made_unique() -> None:
    proposals = [
        _proposals._Proposal(
            label="P · MM(P) sink",
            model=_mechanistic(),
            p0={},
            bounds={},
            terms=[],
            target="P",
            mechanism="additive",
        )
        for _ in range(3)
    ]
    _proposals._unique_labels(proposals)
    assert [p.label for p in proposals] == [
        "P · MM(P) sink",
        "P · MM(P) sink (2)",
        "P · MM(P) sink (3)",
    ]


def test_inputs_differ_between_data_sets() -> None:
    a = _mechanistic().add_parameter("light", 1.0)
    b = _mechanistic().add_parameter("light", 2.0)
    assert _proposals._inputs({"a": a, "b": b}, set()) == ["light"]
    assert _proposals._inputs({"a": a, "b": b}, {"light"}) == []
    assert _proposals._inputs({"a": a}, set()) == []


def test_build_model_avoids_existing_names() -> None:
    states = _states()
    delta = pd.Series(-0.2 * states["P"], name="P")
    lib = select.RateLawLibrary.default()
    rows = _rows(delta)
    best = _proposals._best_subset(
        lib, rows, "P", kind="rate", max_terms=1, n=1, n_data=39
    )[0]
    base = _mechanistic().add_parameter("k_mass_action_P_P", 1.0)
    proposal = _proposals._build_model(
        base, best, lib, rows, target="P", mechanism="additive"
    )
    values = proposal.model.get_parameter_values()
    assert values["k_mass_action_P_P"] == 1.0
    assert values["k_mass_action_P_P_2"] == pytest.approx(0.2)
    assert set(proposal.p0) == {"k_mass_action_P_P_2"}


@pytest.mark.timeout(900)
def test_dense_rows_stay_inside_the_data_range(degradation: select.Adequacy) -> None:
    late = {}
    for k, c in as_conditions(degradation._data).items():
        df = cast(pd.DataFrame, c.data)
        late[k] = dataclasses.replace(c, data=df.loc[df.index >= 2.0])
    check = dataclasses.replace(degradation, _data=late)
    rows = _proposals._states(check, "additive P")
    times = rows.states.index.get_level_values("time")
    assert times.min() == pytest.approx(T[T >= 2.0].min())
    assert len(rows.states) == 3 * _proposals._N_ROWS
