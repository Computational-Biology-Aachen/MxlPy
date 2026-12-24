# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Training hidden-state blocks with `fit.augmented_time_course` (#229)."""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    InitialAssignment,
    KineticModelBuilder,
    Simulator,
    analysis,
    fit,
    fns,
    plot,
)
from mxlpy.analysis import _conditions
from mxlpy.runners import default_runner

T = np.linspace(0, 8, 17)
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


def _data() -> pd.DataFrame:
    res = Simulator(_truth()).simulate_time_course(T).get_result().unwrap_or_err()
    return res.variables.loc[:, ["S", "P"]]


def _mechanistic_fit() -> fit.Fit:
    return fit.time_course(
        _mechanistic(),
        p0={"k": 1.0},
        data=_data(),
        minimizer=fit.LocalScipyMinimizer(method="L-BFGS-B"),
        loss_fn=fit.GaussianNll(SIGMA),
    ).unwrap_or_err()


@pytest.mark.parametrize("mechanism", ["additive", "relative"])
def test_recovers_missing_delay(mechanism: Literal["additive", "relative"]) -> None:
    mechanistic = _mechanistic_fit()
    # P's production is delayed, while S decays as modelled
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(4,), targets=["P"], mechanism=mechanism
    )
    res = fit.augmented_time_course(
        model, data=_data(), p0=mechanistic.best_pars, noise=SIGMA
    ).unwrap_or_err()
    assert set(res.stages) == {"weights", "joint"}
    # the hidden state explains most of what the mechanism alone can't
    assert res.loss < 0.2 * mechanistic.loss
    assert list(res.correction.columns) == ["aug_P"]
    assert res.best_pars["k"] > mechanistic.best_pars["k"]  # towards the true 1
    assert list(res.correction.index.names) == ["data", "time"]
    # the fitted model reproduces the data
    sim = Simulator(res.model).simulate_time_course(T).get_result().unwrap_or_err()
    error = (sim.variables.loc[:, ["S", "P"]] - _data()).abs().to_numpy().max()
    assert error < 20 * SIGMA


def test_scales_and_options() -> None:
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(3,), targets=["P"], mechanism="additive"
    )
    data = {"a": _data(), "b": _data().iloc[::2]}
    res = fit.augmented_time_course(
        model,
        data=data,
        p0={"k": 1.0},
        noise={"a": SIGMA, "b": pd.Series({"S": SIGMA, "P": 2 * SIGMA})},
        joint_refinement=False,
        fit_h0=True,
    ).unwrap_or_err()
    assert set(res.stages) == {"weights"}
    # one h(0) per data set
    assert {"aug_h0_0_a", "aug_h0_0_b"} <= set(res.best_pars)
    assert set(res.models) == set(res.predictions) == set(res.residuals) == {"a", "b"}
    block = res.model.get_raw_hidden_states()["aug"]
    assert block.output_scales[0] == pytest.approx(res.scales["aug_P"])
    assert block.input_scales[0] > 0
    # the given model is unchanged
    assert model.get_raw_hidden_states()["aug"].output_scales[0] == 1.0
    assert set(res.correction.index.get_level_values("data")) == {"a", "b"}


def test_validation() -> None:
    with pytest.raises(ValueError, match="no hidden-state blocks"):
        fit.augmented_time_course(_mechanistic(), data=_data(), p0={"k": 1.0})
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, targets=["P"], mechanism="additive"
    )
    with pytest.raises(KeyError, match="only hold parameters"):
        fit.augmented_time_course(model, data=_data(), p0={"aug_W_0_0": 1.0})
    with pytest.raises(KeyError, match="No protocol"):
        fit.augmented_protocol_time_course(
            model,
            data={"a": _data(), "b": _data()},
            protocol={"a": _data().iloc[:1, :0]},
            p0={"k": 1.0},
        )


def test_rejects_computed_p0() -> None:
    model = (
        _mechanistic()
        .add_parameter("k2", InitialAssignment(fn=fns.twice, args=["k"]))
        .add_derived("k3", fns.twice, args=["k"])
        .add_hidden_states("aug", n_hidden=1, targets=["P"], mechanism="additive")
    )
    for name in ("k2", "k3"):
        with pytest.raises(ValueError, match="initial assignments"):
            fit.augmented_time_course(
                model, data=_data(), p0={name: 1.0}, joint_refinement=False
            )


def test_protocol_variant_and_plot() -> None:
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(2,), targets=["P"], mechanism="additive"
    )
    protocol = pd.DataFrame({"k": [1.0, 1.0]}, index=pd.Index([4.0, 8.0], name="time"))
    res = fit.augmented_protocol_time_course(
        model,
        data=_data().iloc[::2],
        protocol=protocol,
        p0={"k": 1.0},
        noise=SIGMA,
        joint_refinement=False,
        # a fixed budget: converging takes ~170 evaluations, not needed for the plot
        minimizer=fit.FixedNMinimizer(n_steps=15),
    ).unwrap_or_err()
    fig, axs = plot.correction(res)
    assert len(cast(list, list(axs))) >= 1
    fig.clf()


def test_review_fixes() -> None:
    from mxlpy.fit._augmented import _scale_blocks  # noqa: PLC0415

    # rescaling keeps the (non-zero) readout
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(3,), targets=["P"], mechanism="relative"
    )
    before = model.get_weight_values()["aug_W_0_0"]
    _scale_blocks(model, ["aug"], {"d": fit.Condition(_data())}, {}, None)
    assert model.get_weight_values()["aug_W_0_0"] == before != 0
    # relative terms aren't scaled by a rate
    assert model.get_raw_hidden_states()["aug"].output_scales[0] == 1.0

    # the loss is the data's alone
    data = _data()
    res = fit.augmented_time_course(
        model,
        data=data,
        p0={"k": 0.6},
        noise=SIGMA,
        joint_refinement=False,
        correction_penalty=10.0,
    ).unwrap_or_err()
    nll = fit.GaussianNll(SIGMA)(res.predictions["data"], data)
    assert res.loss == pytest.approx(nll)
    assert res.loss < res.stages["weights"].loss

    # term contributions only appear in combined results on request
    sim = Simulator(res.model).simulate_time_course(T).get_result().unwrap_or_err()
    assert "aug_P" not in sim.get_combined().columns
    assert "aug_P" in sim.get_combined(include_terms=True).columns


def test_conditions_set_initial_values_parameters_and_sigma() -> None:
    truth = _truth().update_variable("S", 2.0)
    res2 = Simulator(truth).simulate_time_course(T).get_result().unwrap_or_err()
    data2 = res2.variables.loc[:, ["S", "P"]].iloc[::2]
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(3,), targets=["P"], mechanism="additive"
    )
    res = fit.augmented_time_course(
        model,
        data={
            "a": fit.Condition(_data(), noise=SIGMA),
            "b": fit.Condition(data2, y0={"S": 2.0}, noise=SIGMA),
        },
        p0={"k": 1.0},
        noise=123.0,  # ignored, every condition has its own
        joint_refinement=False,
        minimizer=fit.FixedNMinimizer(n_steps=3),
    ).unwrap_or_err()
    assert res.models["b"].get_initial_conditions()["S"] == 2.0
    assert res.models["a"].get_initial_conditions()["S"] == 1.0
    # each data set predicted from its own initial value
    assert res.predictions["b"]["S"].iloc[0] == pytest.approx(2.0)
    assert res.predictions["a"]["S"].iloc[0] == pytest.approx(1.0)
    # sigma of the conditions, not the ignored 123: a loss in units of SIGMA
    assert res.loss > 1.0

    with pytest.raises(ValueError, match="set by a condition can't be refined"):
        fit.augmented_time_course(
            model,
            data={"a": fit.Condition(_data(), parameters={"k": 1.0})},
            p0={"k": 1.0},
        )


def test_mixed_protocols_raise() -> None:
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(3,), targets=["P"], mechanism="additive"
    )
    protocol = pd.DataFrame({"k": [1.0]}, index=pd.Index([8.0], name="time"))
    with pytest.raises(KeyError, match="have a protocol"):
        fit.augmented_time_course(
            model,
            data={"a": fit.Condition(_data(), protocol=protocol), "b": _data()},
            p0={"k": 1.0},
        )


def test_condition_specific_names() -> None:
    fast = Simulator(_truth().update_parameter("k", 2.0))
    data_b = fast.simulate_time_course(T[::2]).get_result().unwrap_or_err()
    data = {
        "a": fit.Condition(_data().iloc[::2], noise=SIGMA),
        "b": fit.Condition(
            data_b.variables.loc[:, ["S", "P"]], local={"k": "k_b"}, noise=SIGMA
        ),
    }
    model = _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(3,), targets=["P"], mechanism="additive"
    )
    # a fixed budget: converging takes ~500 evaluations, not needed for the names
    minimizer = fit.FixedNMinimizer(n_steps=15)
    # each data set's S decays with its own k
    fixed = fit.augmented_time_course(
        model,
        data=data,
        p0={"k": 1.0, "k_b": 2.0},
        joint_refinement=False,
        minimizer=minimizer,
    ).unwrap_or_err()
    assert fixed.best_pars["k_b"] == 2.0
    assert fixed.models["b"].get_parameter_values()["k"] == 2.0
    assert fixed.models["a"].get_parameter_values()["k"] == 1.0
    for res in fixed.residuals.values():
        assert np.max(np.abs(np.asarray(res["S"]))) < 1e-3

    # refined separately, the model of every data set has its own value
    res = fit.augmented_time_course(
        model, data=data, p0={"k": 1.0, "k_b": 2.0}, minimizer=minimizer
    ).unwrap_or_err()
    pars = res.best_pars
    assert pars["k_b"] > pars["k"]
    assert res.models["a"].get_parameter_values()["k"] == pars["k"]
    assert res.models["b"].get_parameter_values()["k"] == pars["k_b"]
    assert res.model.get_parameter_values()["k"] == pars["k"]
    assert res.loss < fixed.loss

    with pytest.raises(ValueError, match="aren't estimated"):
        fit.augmented_time_course(model, data=data, p0={"k": 1.0})
    with pytest.raises(ValueError, match="sets unknown parameters"):
        fit.augmented_time_course(
            model,
            data={"a": fit.Condition(_data(), local={"nope": "k_b"})},
            p0={"k": 1.0, "k_b": 1.0},
        )


###############################################################################
# Analysis scenarios as conditions (#290)
###############################################################################


def _analysis(**scenarios: dict) -> dict:
    return {
        "kind": "analysis",
        "analyses": [{"id": "a", "scenarios": scenarios}],
    }


def _chain() -> dict[str, analysis.Scenario]:
    """`first` from the default state, `second` continuing with a bolus of S."""
    [a] = analysis.from_file(
        _analysis(
            first={"simulate": {"kind": "timeCourse", "tEval": list(T)}},
            second={
                "from": "first",
                "initial": {"S": 1.0},
                "simulate": {"kind": "timeCourse", "tEval": list(T)},
            },
        )
    )
    return a.scenarios


def _scenario_data(scenario: analysis.Scenario, times: np.ndarray) -> pd.DataFrame:
    """Variables S, P of the true model in `scenario`, at its output `times`."""
    m = _truth()
    sim = _conditions.simulate(m, scenario, times, default_runner(m))
    return sim.unwrap_or_err().get_variables().loc[times, ["S", "P"]]


def _augmented_model() -> KineticModelBuilder:
    return _mechanistic().add_hidden_states(
        "aug", n_hidden=1, layers=(3,), targets=["P"], mechanism="additive"
    )


def test_scenario_condition_matches_its_y0_condition() -> None:
    """A scenario setting S(0) fits exactly like a condition with that y0."""
    [a] = analysis.from_file(
        _analysis(
            high={
                "initial": {"S": 2.0},
                "simulate": {"kind": "timeCourse", "tEval": list(T[::2])},
            }
        )
    )
    data = _scenario_data(a.scenarios["high"], T[::2])
    kwargs: dict[str, Any] = {
        "p0": {"k": 1.0},
        "noise": SIGMA,
        "fit_h0": True,
        "minimizer": fit.FixedNMinimizer(n_steps=3),
    }
    by_scenario = fit.augmented_time_course(
        _augmented_model(),
        data={"d": fit.Condition(data, scenario=a.scenarios["high"])},
        **kwargs,
    ).unwrap_or_err()
    by_y0 = fit.augmented_time_course(
        _augmented_model(), data={"d": fit.Condition(data, y0={"S": 2.0})}, **kwargs
    ).unwrap_or_err()
    # h(0) of the chain root, named after it instead of the data set
    assert "aug_h0_0_high" in by_scenario.best_pars
    assert "aug_h0_0_d" in by_y0.best_pars
    renamed = {
        k.replace("_0_high", "_0_d"): v for k, v in by_scenario.best_pars.items()
    }
    assert renamed.keys() == by_y0.best_pars.keys()
    for k, v in by_y0.best_pars.items():
        assert renamed[k] == pytest.approx(v, rel=1e-6, abs=1e-9)
    assert by_scenario.scales == pytest.approx(by_y0.scales, rel=1e-6)
    assert by_scenario.loss == pytest.approx(by_y0.loss, rel=1e-6)
    pd.testing.assert_frame_equal(
        by_scenario.predictions["d"], by_y0.predictions["d"], rtol=1e-6
    )
    # one h(0) group: its fitted h(0) is the model's
    assert by_scenario.model.get_raw_hidden_states()["aug"].h0[0] == pytest.approx(
        by_scenario.best_pars["aug_h0_0_high"]
    )


def test_scenario_chain_shares_h0_and_continues() -> None:
    sc = _chain()
    data = {
        "first": fit.Condition(
            _scenario_data(sc["first"], T[::2]), scenario=sc["first"]
        ),
        "second": fit.Condition(
            _scenario_data(sc["second"], T[::2] + T[-1]), scenario=sc["second"]
        ),
    }
    res = fit.augmented_time_course(
        _augmented_model(),
        data=data,
        p0={"k": 1.0},
        noise=SIGMA,
        fit_h0=True,
        joint_refinement=False,
        minimizer=fit.FixedNMinimizer(n_steps=3),
    ).unwrap_or_err()
    # one h(0) for the chain, named after its root
    h0 = [k for k in res.best_pars if "_h0_0_" in k]
    assert h0 == ["aug_h0_0_first"]
    for m in res.models.values():
        assert m.get_parameter_values()["aug_h0_0_first"] == res.best_pars[h0[0]]
    # predicted at the output times; `second` continues `first` (P carries on,
    # S gets its bolus)
    for name, cond in data.items():
        assert list(res.predictions[name].index) == list(cond.data.index)
    second = res.predictions["second"].iloc[0]
    assert second["S"] == pytest.approx(1.0)
    assert second["P"] == pytest.approx(res.predictions["first"]["P"].iloc[-1])
    assert res.correction.index.get_level_values("time").max() == T[-1] * 2
    # one line per data set, with a legend
    fig, axs = plot.correction(res)
    assert next(iter(axs)).get_legend() is not None
    fig.clf()


def test_scenario_chain_loss_matches_its_predictions() -> None:
    """The stage's loss of a chain at its optimum is the loss of the results."""
    sc = _chain()
    data = {
        "first": fit.Condition(
            _scenario_data(sc["first"], T[::2]), scenario=sc["first"]
        ),
        "second": fit.Condition(
            _scenario_data(sc["second"], T[::2] + T[-1]), scenario=sc["second"]
        ),
    }
    res = fit.augmented_time_course(
        _augmented_model(),
        data=data,
        p0={"k": 1.0},
        noise=SIGMA,
        correction_penalty=0.0,
        joint_refinement=False,
        minimizer=fit.FixedNMinimizer(n_steps=5),
    ).unwrap_or_err()
    stage = res.stages["weights"]
    assert stage.loss == pytest.approx(res.loss, rel=1e-6)


def test_prefix_cache_follows_the_weights() -> None:
    """The cached state after a `from` prefix depends on the block's weights."""
    sc = _chain()
    m = _augmented_model()
    times = T[::2] + T[-1]

    def second() -> np.ndarray:
        sim = _conditions.simulate(m, sc["second"], times, default_runner(m))
        return sim.unwrap_or_err().get_variables().loc[:, "P"].to_numpy()

    second()
    w = m.get_weight_names()[-1]
    m.update_addressable({w: m.get_weight_values()[w] + 0.5})
    cached = second()
    _conditions._PREFIXES.clear()
    np.testing.assert_allclose(cached, second(), rtol=1e-12)


def test_scenario_setting_a_fitted_hidden_state_raises() -> None:
    [a] = analysis.from_file(
        _analysis(
            sets_h={
                "initial": {"aug_h0": 0.3},
                "simulate": {"kind": "timeCourse", "tEval": list(T[::2])},
            }
        )
    )
    s = a.scenarios["sets_h"]
    data = {"d": fit.Condition(_scenario_data(s, T[::2]).iloc[:, :], scenario=s)}
    kwargs: dict[str, Any] = {
        "p0": {"k": 1.0},
        "noise": SIGMA,
        "joint_refinement": False,
        "minimizer": fit.FixedNMinimizer(n_steps=1),
    }
    with pytest.raises(ValueError, match="hidden states \\['aug_h0'\\]"):
        fit.augmented_time_course(_augmented_model(), data=data, fit_h0=True, **kwargs)
    # without fit_h0 the scenario may set them
    res = fit.augmented_time_course(_augmented_model(), data=data, **kwargs)
    assert res.unwrap_or_err().predictions["d"].shape == data["d"].data.shape


def test_scenario_setting_a_fitted_parameter_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    [a] = analysis.from_file(
        _analysis(
            sets_k={
                "parameters": {"k": 2.0},
                "simulate": {"kind": "timeCourse", "tEval": list(T[::2])},
            }
        )
    )
    s = a.scenarios["sets_k"]

    def no_scaling(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError  # the check runs first

    monkeypatch.setattr("mxlpy.fit._augmented._scale_blocks", no_scaling)
    # a constant keeps the fitted k dead: still rejected under the relaxed rule
    with pytest.raises(
        ValueError, match=r"fitted names \['k'\] to values that don.t depend"
    ):
        fit.augmented_time_course(
            _augmented_model(),
            data={"d": fit.Condition(_scenario_data(s, T[::2]), scenario=s)},
            p0={"k": 1.0},
        )


_SCALED_K = {
    "type": "Mul",
    "children": [{"type": "Num", "value": 2}, {"type": "Name", "value": "param.k"}],
}


def test_scenario_expression_over_a_fitted_name_is_differentiated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scenario setting k = 2 param.k, with a condition-specific k and fitted h(0).

    The Jacobian of the residual object the augmented fit builds (its joint
    stage: `_settings_for` with the scenario, Python executor) against central
    differences of its residuals, at weights and values away from the start.
    """
    import mxlpy.fit._augmented as aug  # noqa: PLC0415

    [a] = analysis.from_file(
        _analysis(
            scaled={
                "parameters": {"k": _SCALED_K},
                "simulate": {"kind": "timeCourse", "tEval": list(T[::2])},
            }
        )
    )
    s = a.scenarios["scaled"]
    captured: list[Any] = []
    minimize = aug._minimize_joint  # pyright: ignore[reportPrivateImportUsage]

    def capturing(residual: Any, **kwargs: Any) -> Any:
        captured.append((residual, kwargs["p0"]))
        return minimize(residual, **kwargs)

    monkeypatch.setattr(aug, "_minimize_joint", capturing)
    data = _scenario_data(s, T[::2])
    fit.augmented_time_course(
        _augmented_model(),
        data={
            "plain": fit.Condition(_data().iloc[::2], noise=SIGMA),
            "d": fit.Condition(data, scenario=s, local={"k": "k_d"}, noise=SIGMA),
        },
        p0={"k": 1.0, "k_d": 0.8},
        fit_h0=True,
        minimizer=fit.FixedNMinimizer(n_steps=1),
    ).unwrap_or_err()
    joint, start = captured[-1]  # the joint stage: p0, weights, h(0) and k_d
    rng = np.random.default_rng(3)
    point = {
        k: (0.6 if k == "k" else 1.3 if k == "k_d" else rng.normal(0.0, 0.3))
        for k in start
    }
    assert {"k", "k_d"} <= set(point)
    assert any(k.startswith("aug_h0") for k in point), list(point)
    jac = np.asarray(joint.jacobian(point), dtype=float)
    fd = np.zeros_like(jac)
    for j, k in enumerate(point):
        # a step of 1e-6 would amplify the solver's error of 1e-8 to 1e-2
        h = 1e-4 * max(1.0, abs(point[k]))
        up = np.asarray(joint.residuals(point | {k: point[k] + h}), dtype=float)
        down = np.asarray(joint.residuals(point | {k: point[k] - h}), dtype=float)
        fd[:, j] = (up - down) / (2 * h)
    # max |J - fd| / max |fd|, per column (k_d only enters through 2 k_d)
    for j, k in enumerate(point):
        scale = np.abs(fd[:, j]).max()
        assert scale > 0, k
        assert np.abs(jac[:, j] - fd[:, j]).max() / scale < 1e-5, k


def test_h0_group_names_must_be_unique() -> None:
    first = _chain()["first"]
    other = _chain()["first"]  # equal content, another object
    data = _scenario_data(first, T[::2])
    with pytest.raises(ValueError, match="Different scenarios named 'first'"):
        fit.augmented_time_course(
            _augmented_model(),
            data={
                "a": fit.Condition(data, scenario=first),
                "b": fit.Condition(data, scenario=other),
            },
            p0={"k": 1.0},
            fit_h0=True,
        )
    with pytest.raises(ValueError, match="named like the root"):
        fit.augmented_time_course(
            _augmented_model(),
            data={"a": fit.Condition(data, scenario=first), "first": _data()},
            p0={"k": 1.0},
            fit_h0=True,
        )


def test_protocols_with_scenario_conditions() -> None:
    sc = _chain()
    protocol = pd.DataFrame({"k": [1.0, 1.0]}, index=pd.Index([4.0, 8.0], name="time"))
    scen = fit.Condition(_scenario_data(sc["first"], T[::2]), scenario=sc["first"])
    kwargs: dict[str, Any] = {
        "p0": {"k": 1.0},
        "noise": SIGMA,
        "joint_refinement": False,
        "minimizer": fit.FixedNMinimizer(n_steps=1),
    }
    model = _augmented_model()
    with pytest.raises(ValueError, match="protocol is unused"):
        fit.augmented_protocol_time_course(
            model, data={"s": scen}, protocol=protocol, **kwargs
        )
    with pytest.raises(ValueError, match="run their scenario"):
        fit.augmented_protocol_time_course(
            model,
            data={"s": scen, "p": _data().iloc[::2]},
            protocol={"s": protocol, "p": protocol},
            **kwargs,
        )
    # a protocol for the plain data set, the scenario runs its own; a protocol
    # scenario in the protocol variant and a plain set without one both work
    res = fit.augmented_protocol_time_course(
        model, data={"s": scen, "p": _data().iloc[::2]}, protocol=protocol, **kwargs
    ).unwrap_or_err()
    assert set(res.predictions) == {"s", "p"}
    [a] = analysis.from_file(
        _analysis(
            steps={
                "simulate": {
                    "kind": "protocol",
                    "steps": [
                        {"duration": 4, "set": {}},
                        {"duration": 4, "set": {}},
                    ],
                    "tEval": list(T[::2]),
                }
            }
        )
    )
    s = a.scenarios["steps"]
    res = fit.augmented_time_course(
        model,
        data={"s": fit.Condition(_scenario_data(s, T[::2]), scenario=s), "p": _data()},
        **kwargs,
    ).unwrap_or_err()
    assert set(res.predictions) == {"s", "p"}


def test_h0_sensitivity_through_the_prefix_matches_finite_differences() -> None:
    """d(second)/d h(0) of the chain root is carried through the `from` prefix."""
    from mxlpy.fit._augmented import _local_h0  # noqa: PLC0415

    sc = _chain()
    m = _augmented_model()
    w = m.get_weight_names()
    m.update_addressable(dict.fromkeys(w, 0.3))
    [par] = _local_h0(m, ["aug"], "first")
    times = T[1::2] + T[-1]
    runner = default_runner(m)
    sens = _conditions.sensitivities(m, sc["second"], times, [par], runner)
    got = sens.unwrap_or_err().derivatives[par].loc[times, "P"].to_numpy()

    def p_at(value: float) -> np.ndarray:
        m.update_parameter(par, value)
        _conditions._PREFIXES.clear()
        sim = _conditions.simulate(m, sc["second"], times, runner)
        return sim.unwrap_or_err().get_variables().loc[times, "P"].to_numpy()

    h = 1e-4
    x0 = m.get_parameter_values()[par]
    fd = (p_at(x0 + h) - p_at(x0 - h)) / (2 * h)
    assert np.abs(fd).max() > 1e-3  # h(0) matters after the prefix
    assert np.abs(got - fd).max() / np.abs(fd).max() < 1e-4


def _edited_chain() -> dict[str, analysis.Scenario]:
    """A root with an edit, a `pre` run and a protocol, and a child of it."""
    [a] = analysis.from_file(
        _analysis(
            root={
                "edits": [{"addParameter": "extra", "value": 1.0}],
                "pre": [{"kind": "timeCourse", "tEval": [0.0, 1.0]}],
                "simulate": {
                    "kind": "protocol",
                    "steps": [
                        {"duration": 4, "set": {"k": 2.0}},
                        {"duration": 4, "set": {"k": 0.5}},
                    ],
                    "tEval": list(T[::2]),
                },
            },
            child={
                "from": "root",
                "initial": {"S": 1.0},
                "simulate": {"kind": "timeCourse", "tEval": list(T[::2])},
            },
        )
    )
    return a.scenarios


def test_root_edits_pre_runs_and_protocols_in_the_results() -> None:
    """Results are the scenarios' runs of the unedited per-data-set models."""
    from mxlpy.analysis._model import apply_edits  # noqa: PLC0415

    sc = _edited_chain()
    times = {"root": T[::2], "child": T[::2] + T[-1]}
    data = {
        n: fit.Condition(_scenario_data(sc[n], times[n]), scenario=sc[n])
        for n in ("root", "child")
    }
    res = fit.augmented_time_course(
        _augmented_model(),
        data=data,
        p0={},  # k is set by the protocol, not fitted
        noise=SIGMA,
        fit_h0=True,
        minimizer=fit.FixedNMinimizer(n_steps=3),
    ).unwrap_or_err()
    assert [k for k in res.best_pars if "_h0_0_" in k] == ["aug_h0_0_root"]
    # one structure for the chain: its data sets share the cached prefix
    assert res.models["root"]._structure == res.models["child"]._structure
    root = sc["root"]
    for name, cond in data.items():
        m = res.models[name]
        assert "extra" not in m.get_parameter_names()  # unedited
        edited = apply_edits(m, root.edits, root.data)
        sim = _conditions.simulate(
            edited, sc[name], times[name], default_runner(edited)
        ).unwrap_or_err()
        expected = sim.get_variables().loc[times[name], ["S", "P"]]
        np.testing.assert_allclose(
            res.predictions[name].to_numpy(), expected.to_numpy(), rtol=1e-8
        )
        assert list(res.predictions[name].index) == list(cond.data.index)
    # one h(0) group: the model's block starts at it
    assert res.model.get_raw_hidden_states()["aug"].h0[0] == pytest.approx(
        res.best_pars["aug_h0_0_root"]
    )


def test_h0_groups_of_plain_and_scenario_data_sets() -> None:
    first = _chain()["first"]
    res = fit.augmented_time_course(
        _augmented_model(),
        data={
            "s": fit.Condition(_scenario_data(first, T[::2]), scenario=first),
            "plain": _data().iloc[::2],
        },
        p0={"k": 1.0},
        noise=SIGMA,
        fit_h0=True,
        joint_refinement=False,
        minimizer=fit.FixedNMinimizer(n_steps=2),
    ).unwrap_or_err()
    assert sorted(k for k in res.best_pars if "_h0_0_" in k) == [
        "aug_h0_0_first",
        "aug_h0_0_plain",
    ]
    # two groups: the model's block keeps its h0
    assert list(res.model.get_raw_hidden_states()["aug"].h0) == [0.0]


def test_root_edits_that_fail_name_the_condition() -> None:
    [a] = analysis.from_file(
        _analysis(
            clamped={
                "edits": [{"clampVariable": "S", "to": 1.0}],
                "simulate": {"kind": "timeCourse", "tEval": list(T[::2])},
            }
        )
    )
    s = a.scenarios["clamped"]
    data = _data().iloc[::2]
    with pytest.raises(ValueError, match="'d': the root edits of scenario 'clamped'"):
        fit.augmented_time_course(
            _augmented_model(),
            data={"d": fit.Condition(data, scenario=s)},
            p0={"k": 1.0},
        )


def test_scenario_runner_swaps_the_integrator() -> None:
    from mxlpy.fit._augmented import _scenario_runner  # noqa: PLC0415
    from mxlpy.integrators import Scipy  # noqa: PLC0415

    m = _augmented_model()
    assert _scenario_runner(m, None, None) == default_runner(m)
    swapped = _scenario_runner(m, default_runner(m), Scipy)
    assert swapped.integrator is Scipy

    class Custom:
        def __call__(self, *args: Any, **kwargs: Any) -> None: ...

    with pytest.raises(TypeError, match="integrator= needs a runner"):
        _scenario_runner(m, cast(Any, Custom()), Scipy)
