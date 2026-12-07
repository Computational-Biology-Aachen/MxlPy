# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Model adequacy check with a library of augmented-ODE corrections (#267)."""

from __future__ import annotations

import math
import warnings
from typing import cast

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from mxlpy import KineticModelBuilder, Simulator, fit, fns, plot, select
from mxlpy.fit.abstract import as_conditions
from mxlpy.select import _adequacy

mpl.use("Agg")

T = np.linspace(0, 8, 13)
SIGMA = 0.01


def _truth() -> KineticModelBuilder:
    """S -> X -> P: the mechanistic model below misses the delay through X."""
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


def _mechanistic() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": 1.0})
        .add_variables({"S": 1.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "P": 1}
        )
    )


def _data(model: KineticModelBuilder, s0: float, seed: int) -> pd.DataFrame:
    m = model.update_variable("S", s0)
    res = Simulator(m).simulate_time_course(T).get_result().unwrap_or_err()
    df = res.variables.loc[:, ["S", "P"]]
    rng = np.random.default_rng(seed)
    return df + SIGMA * rng.standard_normal(df.shape)


###############################################################################
# Library
###############################################################################


def test_library_names_and_specs() -> None:
    lib = select.CorrectionLibrary(
        additive=["P"], relative=["v1"], hidden_states=[1, 2]
    )
    assert lib.names() == [
        "additive P",
        "relative v1",
        "hidden_states=1",
        "hidden_states=2",
    ]
    assert lib._spec("additive P") == (0, ["P"], "additive")
    assert lib._spec("relative v1") == (0, ["v1"], "relative")
    assert lib._spec("hidden_states=2") == (2, None, "additive")
    with pytest.raises(KeyError, match="Unknown correction"):
        lib._spec("delay")


def test_library_rejects_duplicates_and_zero_hidden_states() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        select.CorrectionLibrary(additive=["P", "P"])
    with pytest.raises(ValueError, match="at least one hidden state"):
        select.CorrectionLibrary(hidden_states=[0])


def test_augmented_model_blocks() -> None:
    lib = select.CorrectionLibrary(additive=["P"], relative=["v1"], hidden_states=[2])
    base = _mechanistic()
    additive = _adequacy._augmented_model(base, "additive P", lib, seed=0)
    block = additive.get_raw_hidden_states()["adequacy"]
    assert (block.n_hidden, block.targets, block.mechanism.name) == (
        0,
        ["P"],
        "additive",
    )
    hidden = _adequacy._augmented_model(base, "hidden_states=2", lib, seed=0)
    block = hidden.get_raw_hidden_states()["adequacy"]
    assert (block.n_hidden, block.targets) == (2, ["S", "P"])
    relative = _adequacy._augmented_model(base, "relative v1", lib, seed=0)
    assert relative.get_raw_hidden_states()["adequacy"].mechanism.name == "relative"
    assert "adequacy" not in base.get_raw_hidden_states()


###############################################################################
# Noise
###############################################################################


def _sigma(condition: fit.Condition) -> pd.Series:
    assert isinstance(condition.noise, fit.Noise)
    return cast(pd.Series, condition.noise.absolute)


def test_noise_estimated_once_and_pooled() -> None:
    rng = np.random.default_rng(1)
    t = np.linspace(0, 10, 41)
    frames = {
        k: pd.DataFrame({"x": np.sin(t) + s * rng.standard_normal(t.size)}, index=t)
        for k, s in (("a", 0.02), ("b", 0.04))
    }
    noisy, sources = _adequacy._with_noise(as_conditions(frames), None)
    assert sources.to_dict()["x"] == "differences"
    sigmas = {k: fit.estimate_sigma(df).to_dict()["x"] for k, df in frames.items()}
    pooled = math.sqrt((sigmas["a"] ** 2 + sigmas["b"] ** 2) / 2)
    for c in noisy.values():
        assert _sigma(c).to_dict()["x"] == pytest.approx(pooled, rel=1e-12)


def test_single_data_set_noise_equals_estimate_sigma() -> None:
    df = _data(_truth(), 1.0, 0)
    noisy, _ = _adequacy._with_noise(as_conditions(df), None)
    expected = fit.estimate_sigma(df)
    pd.testing.assert_series_equal(
        _sigma(noisy["data"]), expected, check_names=False, rtol=1e-12
    )


def test_replicates_win_over_differences() -> None:
    t = np.repeat(np.linspace(0, 1, 6), 2)
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": t + 0.1 * rng.standard_normal(t.size)}, index=t)
    _, sources = _adequacy._with_noise(as_conditions(df), None)
    assert sources.to_dict()["x"] == "replicates"


def test_noise_floor_and_few_points_warn() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0]}, index=[0.0, 1.0])
    with pytest.warns(RuntimeWarning) as record:
        noisy, sources = _adequacy._with_noise(as_conditions(df), None)
    messages = " ".join(str(w.message) for w in record)
    assert "No noise estimate" in messages
    assert "Fewer than 10" in messages
    assert sources.to_dict()["x"] == "floor"
    rms = math.sqrt((1 + 4) / 2)
    assert _sigma(noisy["data"]).to_dict()["x"] == pytest.approx(0.01 * rms)


def test_given_noise_wins_and_condition_noise_first() -> None:
    df = _data(_truth(), 1.0, 0)
    data = {"a": df, "b": fit.Condition(df, noise=0.5)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        noisy, sources = _adequacy._with_noise(as_conditions(data), 0.2)
    assert set(sources.to_dict().values()) == {"given"}
    assert [cast(fit.Noise, c.noise).absolute for c in noisy.values()] == [0.2, 0.5]


def test_steady_state_data_raise() -> None:
    with pytest.raises(TypeError, match="time courses"):
        _adequacy._time_courses(pd.Series({"S": 1.0}))


###############################################################################
# Selection rule
###############################################################################


def _table(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame.from_dict(rows, orient="index")


def test_select_one_se_rule_prefers_fewest_dof() -> None:
    table = _table(
        {
            "a": {"heldout_nll": 10.0, "delta_nll_se": 2.0, "dof": 5.0, "lrt_p": 0.01},
            "b": {"heldout_nll": 11.5, "delta_nll_se": 1.0, "dof": 2.0, "lrt_p": 0.01},
            "c": {"heldout_nll": 13.0, "delta_nll_se": 1.0, "dof": 1.0, "lrt_p": 0.01},
        }
    )
    ok = {"a": True, "b": True, "c": True}
    # c is outside 10 + 2 (the lowest candidate's SE), b inside with fewer dof
    assert _adequacy._select(table, ok, cv_used=True, lrt_used=True) == "b"
    # LRT p >= 0.05 removes a candidate
    table.loc["b", "lrt_p"] = 0.2
    assert _adequacy._select(table, ok, cv_used=True, lrt_used=True) == "a"
    # failing the cross-validation criterion removes one too
    assert (
        _adequacy._select(
            table, {"a": False, "b": True, "c": True}, cv_used=True, lrt_used=True
        )
        == "c"
    )
    assert (
        _adequacy._select(table, dict.fromkeys(ok, False), cv_used=True, lrt_used=True)
        == "base"
    )


def test_select_without_cv_uses_lrt_then_dof() -> None:
    table = _table(
        {
            "a": {"heldout_nll": 1.0, "delta_nll_se": 1.0, "dof": 5.0, "lrt_p": 0.01},
            "b": {"heldout_nll": 9.0, "delta_nll_se": 1.0, "dof": 2.0, "lrt_p": 0.04},
            "c": {"heldout_nll": 0.0, "delta_nll_se": 1.0, "dof": 1.0, "lrt_p": 0.5},
        }
    )
    ok = dict.fromkeys(table.index, False)
    assert _adequacy._select(table, ok, cv_used=False, lrt_used=True) == "b"
    with pytest.warns(RuntimeWarning, match="Neither"):
        assert _adequacy._select(table, ok, cv_used=False, lrt_used=False) == "base"


def test_select_without_lrt_uses_cv_only() -> None:
    table = _table(
        {
            "a": {"heldout_nll": 1.0, "delta_nll_se": 1.0, "dof": 5.0, "lrt_p": np.nan},
            "b": {"heldout_nll": 1.5, "delta_nll_se": 1.0, "dof": 2.0, "lrt_p": np.nan},
        }
    )
    ok = {"a": True, "b": True}
    assert _adequacy._select(table, ok, cv_used=True, lrt_used=False) == "b"


###############################################################################
# Full check (slow: every correction, cross-validation and bootstrap fit)
###############################################################################


def _degrading() -> KineticModelBuilder:
    """The mechanistic model plus the degradation of P it misses."""
    return (
        _mechanistic()
        .add_parameter("kd", 0.3)
        .add_reaction(
            "v2", fns.mass_action_1s, args=["P", "kd"], stoichiometry={"P": -1}
        )
    )


def _close_conditions(model: KineticModelBuilder) -> dict[str, fit.Condition]:
    """Three data sets (cross-validation folds) of overlapping ranges."""
    return {
        f"S0={s0}": fit.Condition(_data(model, s0, i), y0={"S": s0})
        for i, s0 in enumerate((0.8, 1.0, 1.2))
    }


@pytest.mark.timeout(900)
def test_adequacy_selects_missing_degradation() -> None:
    data = _close_conditions(_degrading())
    lib = select.CorrectionLibrary(additive=["P"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        check = select.adequacy(
            _mechanistic(), data, {"k": 1.0}, corrections=lib, n_bootstrap=24, seed=0
        )
    assert list(check.triggered.index) == ["whiteness", "runs", "chi2"]
    assert check.triggered.to_dict()["chi2"]
    table = check.table
    assert list(table.index) == ["base", "additive P"]
    row = table.loc["additive P"].to_dict()
    base = table.loc["base"].to_dict()
    assert row["nll"] < base["nll"]
    assert row["delta_nll"] < -row["delta_nll_se"]
    assert row["lrt"] == pytest.approx(2 * (base["nll"] - row["nll"]))
    # p = (1 + #{T* >= T}) / (B + 1): no replicate reaches T
    assert row["lrt_p"] == pytest.approx(1 / 25)
    assert check.best == "additive P"
    assert 0 < row["dof"] < len(check.weights("additive P"))
    assert base["dof"] == 1
    assert set(check.noise_source.to_dict().values()) == {"differences"}
    sigma = check.noise.to_numpy(dtype=float)
    np.testing.assert_allclose(sigma, SIGMA, rtol=0.5)
    # re-profiled with the best correction
    assert math.isfinite(row["width_ratio k"])
    assert row["identifiable_only_without k"] is False
    model, augmented = check.model("additive P")
    assert set(check.weights("additive P")) <= set(augmented.best_pars)
    assert augmented.loss == pytest.approx(row["nll"])
    assert "adequacy" in model.get_raw_hidden_states()
    base_model, base_fit = check.model("base")
    assert base_fit.loss == pytest.approx(base["nll"])
    assert base_model.get_parameter_values()["k"] == base_fit.best_pars["k"]
    assert check.weights("base") == []
    with pytest.raises(ValueError, match="no correction"):
        check.correction("base")
    correction = check.correction("additive P")
    assert set(correction.columns) == {"adequacy_P"}
    assert set(correction.index.unique(level=0)) == set(data)
    fig, axs = plot.adequacy(check)
    assert len(axs) == 3
    plt.close(fig)


@pytest.mark.timeout(900)
def test_adequate_model_keeps_base() -> None:
    data = _close_conditions(_degrading())
    lib = select.CorrectionLibrary(additive=["P"])
    with pytest.warns(RuntimeWarning, match="n_bootstrap=0"):
        check = select.adequacy(
            _degrading(),
            data,
            {"k": 1.0, "kd": 0.3},
            corrections=lib,
            noise=SIGMA,
            n_bootstrap=0,
            seed=0,
        )
    # with the true noise (an estimate from 13 points per data set is too
    # rough for a χ² test over ~80 degrees of freedom)
    assert not check.triggered.to_dict()["chi2"]
    assert set(check.noise_source.to_dict().values()) == {"given"}
    np.testing.assert_allclose(check.noise.to_numpy(dtype=float), SIGMA)
    assert check.best == "base"
    assert math.isnan(check.table.loc["additive P"].to_dict()["lrt_p"])
