# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Analysis scenarios as fit conditions (`fit.Condition(scenario=...)`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from mxlpy import Model, Simulator, analysis, fit, fns, identify
from mxlpy.analysis import _conditions
from mxlpy.fit._problem import setup_problem
from mxlpy.runners import default_runner

if TYPE_CHECKING:
    import pandas as pd

TIMES = np.linspace(0, 5, 11)
TRUE = {"k_in": 1.0, "k_out": 0.5}


def _model() -> Model:
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "s_in": 1.0})
    m.add_variables({"x": 0.0, "y": 0.0})
    m.add_reaction(
        "v_in", lambda k, s: k * s, args=["k_in", "s_in"], stoichiometry={"x": 1}
    )
    m.add_reaction(
        "v_xy",
        lambda k, x: k * x,
        args=["k_out", "x"],
        stoichiometry={"x": -1, "y": 1},
    )
    m.add_reaction("v_y", lambda y: 0.3 * y, args=["y"], stoichiometry={"y": -1})
    return m


def _scenarios(**extra: Any) -> dict[str, analysis.Scenario]:
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "dark": {"pre": [{"kind": "steadyState"}]},
                        "light": {
                            "from": "dark",
                            "parameters": {"s_in": 3.0},
                            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
                        },
                        "bolus": {
                            "from": "light",
                            "initial": {
                                "x": {
                                    "type": "Mul",
                                    "children": [
                                        {"type": "Name", "value": "init.x"},
                                        {"type": "Num", "value": 2},
                                    ],
                                }
                            },
                            "simulate": {
                                "kind": "timeCourse",
                                "tEval": [0.0, 1.0, 2.0],
                            },
                        },
                        "steps": {
                            "from": "dark",
                            "simulate": {
                                "kind": "protocol",
                                "steps": [
                                    {"duration": 1, "set": {"s_in": 2.0}},
                                    {"duration": 2, "set": {"s_in": 0.5}},
                                ],
                            },
                        },
                        **extra,
                    },
                }
            ],
        }
    )
    return a.scenarios


def _values(
    scenario: analysis.Scenario, times: Any, **parameters: float
) -> pd.DataFrame:
    m = _model()
    m.update_parameters(parameters)
    res = _conditions.simulate(m, scenario, np.asarray(times), default_runner(m))
    return cast("pd.DataFrame", res.unwrap_or_err().get_variables()[["x", "y"]])


def _rel(a: Any, b: Any) -> float:
    """max |a - b| / max |b|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / np.abs(b).max())


def test_simulate_continues_from_the_prefix() -> None:
    sc = _scenarios()["light"]
    m = _model()
    dark = Simulator(m).simulate_to_steady_state().get_result().unwrap_or_err()
    ref = _model()
    ref.update_variables(dark.get_new_y0())
    ref.update_parameter("s_in", 3.0)
    expected = (
        Simulator(ref).simulate_time_course(TIMES).get_result().unwrap_or_err()
    ).get_variables()[["x", "y"]]
    assert _rel(_values(sc, TIMES), expected) < 1e-6


def test_data_times_are_output_times() -> None:
    """A child of a recorded run counts on from the parent's last output time."""
    sc = _scenarios()["bolus"]
    out = _values(sc, [5.0, 6.0, 7.0])
    np.testing.assert_allclose(out.index, [5.0, 6.0, 7.0])
    light = _values(_scenarios()["light"], [5.0])
    assert _rel(out["x"].iloc[0], 2 * light["x"].iloc[-1]) < 1e-6


def test_lazy_evaluation_leaves_the_fit_model_alone() -> None:
    m = _model()
    sim = _conditions.simulate(m, _scenarios()["light"], TIMES, default_runner(m))
    sim.unwrap_or_err().get_fluxes()
    assert m.get_parameter_values()["s_in"] == 1.0


@pytest.mark.parametrize("name", ["light", "bolus", "steps"])
def test_sensitivities_match_finite_differences(name: str) -> None:
    sc = _scenarios()[name]
    times = TIMES if name != "bolus" else TIMES[TIMES <= 2] + 5.0
    if name == "steps":
        times = np.linspace(0, 3, 7)
    m = _model()
    sens = _conditions.sensitivities(m, sc, times, list(TRUE), default_runner(m))
    sens = sens.unwrap_or_err()
    h = 1e-6
    for k, v in TRUE.items():
        fd = (
            _values(sc, times, **{k: v * (1 + h)}).to_numpy()
            - _values(sc, times, **{k: v * (1 - h)}).to_numpy()
        ) / (2 * h * v)
        assert _rel(sens.derivatives[k][["x", "y"]], fd) < 1e-4, k


def test_fit_recovers_parameters() -> None:
    scenarios = _scenarios()
    data = {
        name: fit.Condition(_values(scenarios[name], t), scenario=scenarios[name])
        for name, t in [("light", TIMES), ("bolus", [5.0, 5.5, 6.0, 7.0])]
    }
    start = {"k_in": 2.0, "k_out": 0.9}
    problem = setup_problem(
        _model(),
        data,
        start,
        loss_fn=fit.rmse,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=None,
        bounds=None,
        prior=None,
        penalty=None,
        transform=None,
        postprocess_fn=None,
        standard_scale=False,
    )
    res = problem.fit(problem.model, {}, start)
    assert res is not None
    for k, v in TRUE.items():
        assert abs(res[1][k] - v) / v < 1e-3


def test_fisher_information_takes_scenarios() -> None:
    sc = _scenarios()["light"]
    data = fit.Condition(_values(sc, TIMES), scenario=sc, noise=0.01)
    fim = identify.fisher_information(_model(), {"light": data}, TRUE)
    assert np.all(np.linalg.eigvalsh(fim.matrix) > 0)


def test_scenario_setting_a_fitted_name_is_rejected() -> None:
    sc = _scenarios()["light"]
    data = fit.Condition(_values(sc, TIMES), scenario=sc, noise=0.01)
    with pytest.raises(ValueError, match="sets the fitted names"):
        identify.fisher_information(_model(), {"c": data}, {"s_in": 1.0})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"y0": {"x": 1.0}}, "takes its y0"),
        ({"scenario_name": "dark"}, "pure prefix"),
        ({"steady": True}, "steady-state data"),
    ],
)
def test_invalid_conditions(kwargs: dict[str, Any], match: str) -> None:
    sc = _scenarios()[kwargs.pop("scenario_name", "light")]
    data: Any = _values(_scenarios()["light"], TIMES)
    if kwargs.pop("steady", False):
        data = data.iloc[-1]
    with pytest.raises((TypeError, ValueError), match=match):
        fit.Condition(data, scenario=sc, **kwargs)


def test_prefix_is_cached() -> None:
    sc = _scenarios()["light"]
    _conditions._PREFIXES.clear()
    m = _model()
    first = _conditions.simulate(m, sc, TIMES, default_runner(m)).unwrap_or_err()
    assert len(_conditions._PREFIXES) == 1
    again = _conditions.simulate(m, sc, TIMES, default_runner(m)).unwrap_or_err()
    assert len(_conditions._PREFIXES) == 1
    assert _rel(again.get_variables(), first.get_variables()) == 0.0
    m.update_parameter("k_in", 1.5)
    _conditions.simulate(m, sc, TIMES, default_runner(m))
    assert len(_conditions._PREFIXES) == 2


def test_root_initial_expression_has_exact_sensitivities() -> None:
    """`init.` in a root scenario reads the initial values' sensitivities."""
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "r": {
                            "initial": {
                                "x": {
                                    "type": "Add",
                                    "children": [
                                        {"type": "Name", "value": "init.y"},
                                        {"type": "Name", "value": "param.k_in"},
                                    ],
                                }
                            },
                            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
                        }
                    },
                }
            ],
        }
    )
    sc = a.scenarios["r"]
    m = _model()
    sens = _conditions.sensitivities(m, sc, TIMES, list(TRUE), default_runner(m))
    derivatives = sens.unwrap_or_err().derivatives
    h = 1e-6
    for k, v in TRUE.items():
        fd = (
            _values(sc, TIMES, **{k: v * (1 + h)}).to_numpy()
            - _values(sc, TIMES, **{k: v * (1 - h)}).to_numpy()
        ) / (2 * h * v)
        assert _rel(derivatives[k][["x", "y"]], fd) < 1e-4, k


def test_select_passes_the_scenario_on() -> None:
    from mxlpy.fit._problem import make_parts  # noqa: PLC0415
    from mxlpy.select._conditions import _part_settings  # noqa: PLC0415

    sc = _scenarios()["light"]
    data = {"light": fit.Condition(_values(sc, TIMES), scenario=sc)}
    [part] = make_parts(_model(), data, fit.rmse, y0=None, protocol=None)
    settings, _ = _part_settings(
        _model(), part, TRUE, runner=default_runner(_model()), postprocess_fn=None
    )
    assert settings.scenario is sc


###############################################################################
# Condition parameters with a scenario
###############################################################################


def _with(**scenarios: Any) -> dict[str, analysis.Scenario]:
    """`_scenarios()` plus scenarios given as raw analysis entries."""
    return _scenarios(**scenarios)


def _problem(data: Any, start: dict[str, float]) -> Any:
    return setup_problem(
        _model(),
        data,
        start,
        loss_fn=fit.rmse,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=None,
        bounds=None,
        prior=None,
        penalty=None,
        transform=None,
        postprocess_fn=None,
        standard_scale=False,
    )


def test_condition_parameters_apply_with_a_scenario() -> None:
    """Two conditions share the `from` prefix but differ in k_out: no cached prefix mixes them."""
    sc = _scenarios()["light"]
    data = {
        f"k_out={v}": fit.Condition(
            _values(sc, TIMES, k_out=v), parameters={"k_out": v}, scenario=sc
        )
        for v in (0.5, 0.8)
    }
    _conditions._PREFIXES.clear()
    problem = _problem(data, {"k_in": 2.0})
    res = problem.fit(problem.model, {}, {"k_in": 2.0})
    assert res is not None
    assert abs(res[1]["k_in"] - 1.0) < 1e-4
    assert res[0] < 1e-8


@pytest.mark.parametrize(
    ("extra", "parameters", "match"),
    [
        ({}, {"s_in": 2.0}, "sets the parameters"),
        (
            {
                "edited": {
                    "edits": [{"clampVariable": "y", "to": 0.0}],
                    "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
                }
            },
            {"y": 0.0},
            "unknown parameters",
        ),
        (
            {
                "edited": {
                    "edits": [{"addParameter": "k_new", "value": 1.0}],
                    "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
                }
            },
            {"k_new": 2.0},
            "unknown parameters",
        ),
    ],
)
def test_scenario_using_condition_parameters_is_rejected(
    extra: dict[str, Any], parameters: dict[str, float], match: str
) -> None:
    """The whole chain is checked: values, `pre` runs, protocol steps, edits."""
    scenarios = _with(**extra)
    name = next(iter(extra), "light")
    sc = scenarios[name]
    cond = fit.Condition(_values(sc, TIMES), parameters=parameters, scenario=sc)
    with pytest.raises(ValueError, match=match):
        _problem({"c": cond}, {"k_in": 1.0})


@pytest.mark.parametrize(
    "extra",
    [
        {
            "reads": {
                "from": "dark",
                "initial": {"x": {"type": "Name", "value": "param.k_out"}},
                "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
            }
        },
        {
            "pre_reads": {
                "pre": [
                    {
                        "kind": "steadyState",
                        "set": {
                            "s_in": {
                                "type": "Mul",
                                "children": [
                                    {"type": "Name", "value": "param.k_out"},
                                    {"type": "Num", "value": 2},
                                ],
                            }
                        },
                    }
                ],
                "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
            }
        },
    ],
)
def test_scenario_reading_condition_parameters_sees_their_values(
    extra: dict[str, Any],
) -> None:
    """Condition parameters are set before the scenario runs, so it may read them.

    (The lab moves a fixed condition-specific estimate into `parameters`; a
    scenario reading that name must stay a valid condition.)
    """
    scenarios = _with(**extra)
    sc = scenarios[next(iter(extra))]
    m = _model()
    m.update_parameters({"k_out": 0.7})
    expected = _conditions.simulate(m, sc, TIMES, default_runner(m)).unwrap_or_err()
    cond = fit.Condition(
        expected.get_variables().loc[TIMES, ["x", "y"]],
        parameters={"k_out": 0.7},
        scenario=sc,
        noise=0.01,
    )
    problem = _problem({"c": cond}, {"k_in": 0.8})
    res = problem.fit(problem.model, {}, {"k_in": 0.8})
    assert res is not None
    # recovers k_in only if the scenario read k_out = 0.7, not the model's 0.5
    assert abs(res[1]["k_in"] - 1.0) < 1e-4


def test_scenario_edits_of_condition_parameters_are_rejected() -> None:
    sc = _with(
        edited={
            "edits": [
                {
                    "parameterToAssignment": "s_in",
                    "to": {"type": "Name", "value": "k_in"},
                }
            ],
            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
        }
    )["edited"]
    cond = fit.Condition(
        _values(_scenarios()["light"], TIMES), parameters={"s_in": 2.0}, scenario=sc
    )
    with pytest.raises(ValueError, match="edits change the parameters"):
        _problem({"c": cond}, {"k_in": 1.0})


def _steps_reading(value: Any) -> analysis.Scenario:
    """A protocol from `dark` whose second step sets s_in to `value`."""
    return _with(
        steps_read={
            "from": "dark",
            "simulate": {
                "kind": "protocol",
                "steps": [
                    {"duration": 1, "set": {"s_in": 2.0}},
                    {"duration": 2, "set": {"s_in": value}},
                ],
            },
        }
    )["steps_read"]


SCALED_K_OUT = {
    "type": "Mul",
    "children": [
        {"type": "Num", "value": 3},
        {"type": "Name", "value": "param.k_out"},
    ],
}


@pytest.mark.parametrize("derivatives", ["forward", "adjoint"])
def test_protocol_step_reading_a_fitted_name_is_differentiated(
    derivatives: str,
) -> None:
    """Levels may be expressions over fitted names (#288 Phase 3a)."""
    from mxlpy.fit._gradient import GradientResidual  # noqa: PLC0415
    from mxlpy.fit.abstract import _Settings  # noqa: PLC0415
    from mxlpy.fit.residuals import scenario_residual  # noqa: PLC0415
    from mxlpy.runners import KineticRunner  # noqa: PLC0415

    sc = _steps_reading(SCALED_K_OUT)
    times = [0.5, 1.0, 2.0, 3.0]
    start = {"k_in": 1.4, "k_out": 0.7}
    settings = _Settings(
        model=_model(),
        data=_values(sc, times).loc[times],
        y0=None,
        p_names=list(start),
        v_names=[],
        runner=KineticRunner(derivatives=derivatives),  # type: ignore[arg-type]
        loss_fn=fit.mean_squared,
        standard_scale=False,
        scenario=sc,
    )
    residual = GradientResidual(scenario_residual, settings)
    # max |g - fd| / max |fd|, of the loss gradient
    assert _rel(residual.gradient(start), _loss_fd(residual, start)) < 1e-5
    if derivatives == "forward":
        assert residual.forward
        jac = residual.prediction_jacobian(start)
        fd = residual._finite_difference(start)
        # max |J - fd| / max |fd|, of the prediction Jacobian
        assert _rel(jac, fd) < 1e-4


def test_constant_set_of_a_fitted_name_is_rejected() -> None:
    """A constant would silently cut the fitted name's derivative."""
    sc = _with(
        pinned={
            "from": "dark",
            "parameters": {"k_out": 0.4},
            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
        }
    )["pinned"]
    cond = fit.Condition(_values(sc, TIMES), scenario=sc)
    problem = _problem({"c": cond}, dict(TRUE))
    with pytest.raises(
        ValueError,
        match=r"sets the fitted names .* to values that don.t depend on fitted names",
    ):
        problem.fit(problem.model, {}, dict(TRUE))
    # a fitted name set by an expression over itself stays live
    scaled = _with(
        scaled={
            "from": "dark",
            "parameters": {"k_out": SCALED_K_OUT},
            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
        }
    )["scaled"]
    from mxlpy.analysis._conditions import check_condition  # noqa: PLC0415

    check_condition("c", scaled, _model(), set(TRUE), differentiable=True)
    with pytest.raises(ValueError, match="sets the fitted names"):
        check_condition("c", scaled, _model(), set(TRUE))
    # ... but not by one reading only names that aren't fitted
    over_k_in = _with(
        over_k_in={
            "from": "dark",
            "parameters": {
                "k_out": {
                    "type": "Mul",
                    "children": [
                        {"type": "Num", "value": 0.5},
                        {"type": "Name", "value": "param.k_in"},
                    ],
                }
            },
            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
        }
    )["over_k_in"]
    check_condition("c", over_k_in, _model(), set(TRUE), differentiable=True)
    with pytest.raises(ValueError, match="sets the fitted names"):
        check_condition("c", over_k_in, _model(), {"k_out"}, differentiable=True)


@pytest.mark.parametrize(
    ("name", "times", "match"),
    [
        ("bolus", [0.0, 1.0, 6.0], r"output times from 5"),
        ("steps", [0.0, 3.0, 4.0], r"output times 0 to 3"),
    ],
)
def test_data_times_outside_the_output_clock_are_rejected(
    name: str, times: list[float], match: str
) -> None:
    sc = _scenarios()[name]
    data = _values(_scenarios()["light"], TIMES).iloc[: len(times)]
    data.index = times
    with pytest.raises(ValueError, match=match):
        fit.Condition(data, scenario=sc)


###############################################################################
# Predictions in scenarios
###############################################################################


def _steady() -> dict[str, analysis.Scenario]:
    return _with(
        high={
            "parameters": {"s_in": 2.0},
            "simulate": {"kind": "steadyState"},
        }
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"time": 1.0, "y0": {"x": 1.0}}, "takes its y0"),
        ({"time": 1.0, "scenario_name": "high"}, "takes no time"),
        ({"time": 1.0, "scenario_name": "dark"}, "pure prefix"),
        ({"time": 1.0, "scenario_name": "bolus"}, "output times from 5"),
    ],
)
def test_invalid_predictions(kwargs: dict[str, Any], match: str) -> None:
    sc = _steady()[kwargs.pop("scenario_name", "light")]
    with pytest.raises(ValueError, match=match):
        identify.Prediction("x", scenario=sc, **kwargs)


def test_prediction_defaults_to_the_scenario_of_a_single_data_set() -> None:
    """Regression: predictions used to simulate the base model instead."""
    sc = _scenarios()["light"]
    problem = _problem(
        fit.Condition(_values(sc, TIMES), scenario=sc, noise=0.01), dict(TRUE)
    )
    expected = _values(sc, TIMES)["x"]
    for t in (0.0, 2.5, 5.0):
        pred = identify.Prediction("x", time=t)
        value = problem.predict(pred, problem.condition(pred), TRUE)
        assert value is not None
        assert _rel(value, [expected.loc[t]]) < 1e-6
    base = (
        Simulator(_model())
        .simulate_time_course([0.0, 5.0])
        .get_result()
        .unwrap_or_err()
    ).get_variables()["x"]
    pred = identify.Prediction("x", time=5.0)
    assert (
        _rel(problem.predict(pred, problem.condition(pred), TRUE), [base.loc[5.0]])
        > 0.1
    )
    # a prediction of its own condition opts out of the scenario
    pred = identify.Prediction("x", time=5.0, y0={"x": 0.0})
    assert (
        _rel(problem.predict(pred, problem.condition(pred), TRUE), [base.loc[5.0]])
        < 1e-6
    )


def test_prediction_mismatching_the_default_scenario_raises() -> None:
    sc = _steady()["high"]
    data = _values(_scenarios()["light"], TIMES).iloc[-1]
    problem = _problem(fit.Condition(data, scenario=sc, noise=0.01), dict(TRUE))
    pred = identify.Prediction("x", time=1.0)
    with pytest.raises(ValueError, match=r"only data set.*takes no time"):
        problem.condition(pred)
    # the steady state itself is predicted
    pred = identify.Prediction("x")
    value = problem.predict(pred, problem.condition(pred), TRUE)
    assert value is not None
    assert _rel(value, [2.0 * TRUE["k_in"] / TRUE["k_out"]]) < 1e-6


def test_prediction_in_its_own_scenario_with_parameters() -> None:
    scenarios = _scenarios()
    data = {
        name: fit.Condition(_values(scenarios[name], t), scenario=scenarios[name])
        for name, t in [("light", TIMES), ("bolus", [5.0, 6.0, 7.0])]
    }
    problem = _problem(data, dict(TRUE))
    steps = scenarios["steps"]
    expected = _values(steps, [0.0, 1.0, 3.0], k_out=0.7)["x"]
    for t in (0.0, 1.0, 3.0):
        pred = identify.Prediction(
            "x", time=t, scenario=steps, parameters={"k_out": 0.7}
        )
        value = problem.predict(pred, problem.condition(pred), TRUE)
        assert value is not None
        assert _rel(value, [expected.loc[t]]) < 1e-6
    # several data sets: no default scenario
    pred = identify.Prediction("x", time=1.0)
    base = (
        Simulator(_model())
        .simulate_time_course([0.0, 1.0])
        .get_result()
        .unwrap_or_err()
    ).get_variables()["x"]
    assert (
        _rel(problem.predict(pred, problem.condition(pred), TRUE), [base.loc[1.0]])
        < 1e-6
    )
    bad = identify.Prediction("x", time=1.0, scenario=steps, parameters={"s_in": 1.0})
    with pytest.raises(ValueError, match="sets the parameters"):
        problem.condition(bad)
    bad = identify.Prediction("x", time=1.0, scenario=scenarios["light"])
    fitted = {**TRUE, "s_in": 1.0}
    model = problem.condition(bad)
    with pytest.raises(ValueError, match="sets the fitted names"):
        _problem(data, fitted).predict(bad, model, fitted)


def test_prediction_scenario_wins_over_the_data_sets_parameters() -> None:
    """A prediction's own scenario setting s_in replaces the data set's s_in.

    (It used to raise that the prediction's scenario sets a parameter the
    prediction sets itself, though only the data set did.)
    """
    scenarios = _with(
        plain={
            "from": "dark",
            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
        }
    )
    plain, light = scenarios["plain"], scenarios["light"]
    data = fit.Condition(
        _values(plain, TIMES, s_in=2.0),
        scenario=plain,
        parameters={"s_in": 2.0},
        noise=0.01,
    )
    problem = _problem(data, dict(TRUE))
    t = float(TIMES[-1])
    pred = identify.Prediction("x", time=t, scenario=light)
    value = problem.predict(pred, problem.condition(pred), TRUE)
    assert value is not None
    assert _rel(value, [_values(light, [t])["x"].loc[t]]) < 1e-6


def test_prediction_times_outside_the_scenario_raise() -> None:
    """Every time of a band is checked, not only the prediction's own."""
    steps = _scenarios()["steps"]  # protocol, output times 0 to 3
    light = _scenarios()["light"]
    problem = _problem(
        fit.Condition(_values(light, TIMES), scenario=light, noise=0.01), dict(TRUE)
    )
    pred = identify.Prediction("x", time=1.0, scenario=steps)
    model = problem.condition(pred)
    assert problem.predict(pred, model, TRUE, [1.0, 2.0]) is not None
    with pytest.raises(ValueError, match="outside"):
        problem.predict(pred, model, TRUE, [1.0, 4.0])


def test_prediction_jacobian_in_a_scenario_matches_finite_differences() -> None:
    sc = _scenarios()["bolus"]
    light = _scenarios()["light"]
    problem = _problem(
        fit.Condition(_values(light, TIMES), scenario=light, noise=0.01), dict(TRUE)
    )
    pred = identify.Prediction("y", time=6.0, scenario=sc)
    jac = problem.prediction_jacobian(pred, problem.condition(pred), TRUE, [5.5, 6.0])
    h = 1e-6
    for i, (k, v) in enumerate(TRUE.items()):
        up = problem.predict(
            pred, problem.condition(pred), {**TRUE, k: v * (1 + h)}, [5.5, 6.0]
        )
        down = problem.predict(
            pred, problem.condition(pred), {**TRUE, k: v * (1 - h)}, [5.5, 6.0]
        )
        assert up is not None
        assert down is not None
        assert _rel(jac[:, i], (up - down) / (2 * h * v)) < 1e-4, k


def test_prediction_profile_in_a_scenario() -> None:
    """The profile's refits simulate the scenario (here: the only data set's)."""
    sc = _scenarios()["light"]
    rng = np.random.default_rng(0)
    data = _values(sc, TIMES)
    data += rng.normal(0, 0.01, data.shape)
    cond = fit.Condition(data, scenario=sc, noise=0.01)
    profile = identify.prediction_profile(
        _model(),
        {"light": cond},
        dict(TRUE),
        prediction=identify.Prediction("x", time=2.5),
        parallel=False,
        max_steps=8,
    )
    expected = _values(sc, [2.5], **TRUE)["x"].loc[2.5]
    assert _rel(profile.value, expected) < 0.05
    assert profile.ci_lower < profile.value < profile.ci_upper


def test_prediction_band_in_a_scenario() -> None:
    """A band in another scenario than the data's, through `Prediction.at`."""
    sc = _scenarios()["light"]
    rng = np.random.default_rng(1)
    data = _values(sc, TIMES)
    data += rng.normal(0, 0.01, data.shape)
    bolus = _scenarios()["bolus"]
    times = [5.0, 6.0, 7.0]
    band = identify.prediction_band(
        _model(),
        {"light": fit.Condition(data, scenario=sc, noise=0.01)},
        dict(TRUE),
        prediction=identify.Prediction("x", scenario=bolus),
        times=times,
        method="pointwise",
        parallel=False,
        max_steps=6,
    )
    expected = _values(bolus, times)["x"].loc[times]
    assert _rel(band.value, expected) < 0.05
    assert (band.lower.to_numpy() < band.value.to_numpy()).all()
    assert (band.value.to_numpy() < band.upper.to_numpy()).all()


###############################################################################
# Ensemble and carousel fits
###############################################################################


def _picklable_model() -> Model:
    """`_model()` with module-level rate functions, for parallel fits."""
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "s_in": 1.0, "k_y": 0.3})
    m.add_variables({"x": 0.0, "y": 0.0})
    m.add_reaction("v_in", fns.mul, args=["k_in", "s_in"], stoichiometry={"x": 1})
    m.add_reaction(
        "v_xy", fns.mass_action_1s, args=["x", "k_out"], stoichiometry={"x": -1, "y": 1}
    )
    m.add_reaction(
        "v_y", fns.mass_action_1s, args=["y", "k_y"], stoichiometry={"y": -1}
    )
    return m


def _edited_scenarios() -> dict[str, analysis.Scenario]:
    """A root with edits and values, a time course and a steady state continuing from it."""
    return _with(
        edited_root={
            "edits": [{"addParameter": "extra", "value": 1.0}],
            "parameters": {"s_in": 2.0},
            "pre": [{"kind": "steadyState"}],
        },
        edited_light={
            "from": "edited_root",
            "parameters": {"s_in": 3.0},
            "simulate": {"kind": "timeCourse", "tEval": list(TIMES)},
        },
        edited_steady={
            "from": "edited_root",
            "parameters": {"s_in": 3.0},
            "simulate": {"kind": "steadyState"},
        },
    )


START = {"k_in": 2.0, "k_out": 0.9}


def test_ensemble_time_course_recovers_parameters_from_a_scenario() -> None:
    sc = _edited_scenarios()["edited_light"]
    events: list[fit.FitEvent] = []
    res = fit.ensemble_time_course(
        [_model(), _model().update_parameter("k_out", 2.0)],
        p0=dict(START),
        data=fit.Condition(_values(sc, TIMES), scenario=sc, noise=0.01),
        minimizer=fit.LocalScipyMinimizer(),
        parallel=False,
        callback=events.append,
    )
    assert len(res.fits) == 2
    for f in res.fits:
        for k, v in TRUE.items():
            assert abs(f.best_pars[k] - v) / v < 1e-3, k
        # the unedited member with its fitted values
        assert "extra" not in f.model.get_parameter_names()
        assert f.model.get_parameter_values()["s_in"] == 1.0
        for k, v in f.best_pars.items():
            assert f.model.get_parameter_values()[k] == v
        assert f.loss < 1e-6
    assert [e.start for e in events if e.kind == "finished"] == ["0", "1"]


def test_ensemble_steady_state_with_scenario_and_parameters() -> None:
    sc = _edited_scenarios()["edited_steady"]
    m = _model()
    m.update_parameter("k_out", 0.7)
    res = _conditions.simulate(m, sc, None, default_runner(m)).unwrap_or_err()
    data = res.get_variables()[["x", "y"]].iloc[-1]
    fits = fit.ensemble_steady_state(
        [_model()],
        p0={"k_in": 2.0},
        data=fit.Condition(data, scenario=sc, parameters={"k_out": 0.7}),
        minimizer=fit.LocalScipyMinimizer(),
        parallel=False,
    )
    best = fits.get_best_fit()
    assert abs(best.best_pars["k_in"] - 1.0) < 1e-3
    assert best.model.get_parameter_values()["k_out"] == 0.7


def test_carousel_protocol_time_course_from_a_scenario_in_parallel() -> None:
    """Members are fitted in worker processes: conditions with scenarios pickle."""
    from mxlpy.carousel import (  # noqa: PLC0415
        Carousel,
        ReactionTemplate,
        carousel_protocol_time_course,
    )

    sc = _scenarios()["steps"]
    times = np.linspace(0.5, 3, 6)
    m = _picklable_model()
    sim = _conditions.simulate(m, sc, times, default_runner(m)).unwrap_or_err()
    data = sim.get_variables().loc[times, ["x", "y"]]
    carousel = Carousel(
        _picklable_model(),
        {
            "v_xy": [
                ReactionTemplate(fns.mass_action_1s, ["x", "k_out"]),
                ReactionTemplate(fns.mass_action_2s, ["x", "f", "k_out"], {"f": 1.0}),
            ]
        },
    )
    res = carousel_protocol_time_course(
        carousel,
        p0=dict(START),
        data=fit.Condition(data, scenario=sc, noise=0.01),
        minimizer=fit.LocalScipyMinimizer(),
    )
    assert len(res.fits) == 2
    best = res.get_best_fit()
    for k, v in TRUE.items():
        assert abs(best.best_pars[k] - v) / v < 1e-3, k


def test_ensemble_scenario_checks() -> None:
    scenarios = _steady()
    light = fit.Condition(
        _values(scenarios["light"], TIMES), scenario=scenarios["light"]
    )
    steps_data = _values(scenarios["steps"], [1.0, 2.0]).loc[[1.0, 2.0]]
    steps = fit.Condition(steps_data, scenario=scenarios["steps"])
    steady = fit.Condition(
        _values(scenarios["light"], TIMES).iloc[-1], scenario=scenarios["high"]
    )
    kwargs: dict[str, Any] = {
        "p0": dict(START),
        "minimizer": fit.LocalScipyMinimizer(),
        "parallel": False,
    }
    with pytest.raises(
        ValueError, match="records a steadyState, fit it with ensemble_steady_state"
    ):
        fit.ensemble_time_course([_model()], data=steady, **kwargs)
    with pytest.raises(
        ValueError, match="records a timeCourse, fit it with ensemble_time_course"
    ):
        fit.ensemble_protocol_time_course([_model()], data=light, **kwargs)
    with pytest.raises(ValueError, match="fit it with ensemble_protocol_time_course"):
        fit.ensemble_time_course([_model()], data=steps, **kwargs)
    with pytest.raises(ValueError, match="own residual"):
        fit.ensemble_time_course(
            [_model()],
            data=light,
            residual_fn=fit.residuals.scenario_residual,
            **kwargs,
        )
    with pytest.raises(ValueError, match="takes its y0 and protocol"):
        fit.ensemble_time_course([_model()], data=light, y0={"x": 1.0}, **kwargs)
    with pytest.raises(ValueError, match="takes its y0 and protocol"):
        fit.ensemble_protocol_time_course(
            [_model()], data=steps, protocol=steps_data, **kwargs
        )
    with pytest.raises(ValueError, match="set by the condition"):
        fit.ensemble_time_course(
            [_model()],
            data=fit.Condition(
                light.data, scenario=light.scenario, parameters={"k_in": 1.0}
            ),
            **kwargs,
        )


def test_carousel_names_itself_in_kind_errors() -> None:
    from mxlpy.carousel import (  # noqa: PLC0415
        Carousel,
        ReactionTemplate,
        carousel_steady_state,
    )

    sc = _scenarios()["light"]
    carousel = Carousel(
        _picklable_model(),
        {"v_xy": [ReactionTemplate(fns.mass_action_1s, ["x", "k_out"])]},
    )
    with pytest.raises(TypeError, match="steady-state data"):
        carousel_steady_state(
            carousel,
            p0=dict(START),
            data=fit.Condition(_values(sc, TIMES).iloc[-1], scenario=sc),
            minimizer=fit.LocalScipyMinimizer(),
        )
    steady = _steady()["high"]
    from mxlpy.carousel import carousel_time_course  # noqa: PLC0415

    with pytest.raises(ValueError, match="fit it with carousel_steady_state"):
        carousel_time_course(
            carousel,
            p0=dict(START),
            data=fit.Condition(_values(sc, TIMES).iloc[-1], scenario=steady),
            minimizer=fit.LocalScipyMinimizer(),
        )


###############################################################################
# Loss gradients from scenario pullbacks (#294 Phase 2d)
###############################################################################


def _scenario_joint(derivatives: str, start: dict[str, float]) -> Any:
    """The joint residual of the light and bolus conditions (sharing `dark`)."""
    from mxlpy.fit._problem import _joint  # noqa: PLC0415
    from mxlpy.runners import KineticRunner  # noqa: PLC0415

    scenarios = _scenarios()
    data = {
        name: fit.Condition(_values(scenarios[name], t), scenario=scenarios[name])
        for name, t in [("light", TIMES), ("bolus", [5.0, 5.5, 6.0, 7.0])]
    }
    problem = setup_problem(
        _model(),
        data,
        start,
        loss_fn=fit.mean_squared,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=KineticRunner(derivatives=derivatives),  # type: ignore[arg-type]
        bounds=None,
        prior=None,
        penalty=None,
        transform=None,
        postprocess_fn=None,
        standard_scale=False,
    )
    parts, sources = problem._settings(problem.model, list(start), {})
    return _joint(parts, sources, start)


def _loss_fd(residual: Any, p: dict[str, float]) -> np.ndarray:
    out = []
    for k, v in p.items():
        h = 1e-5 * v
        out.append((residual(p | {k: v + h}) - residual(p | {k: v - h})) / (2 * h))
    return np.array(out)


def test_conditions_sharing_a_root_take_one_tree_pullback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mxlpy.runners import KineticRunner  # noqa: PLC0415

    start = {"k_in": 1.4, "k_out": 0.7}
    residual = _scenario_joint("adjoint", start)
    assert [group for group, _ in residual.trees] == [[0, 1]]
    calls: list[list[str]] = []
    original = KineticRunner.scenario_pullback

    def spy(self: Any, model: Any, scenarios: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(sorted(scenarios))
        return original(self, model, scenarios, *args, **kwargs)

    monkeypatch.setattr(KineticRunner, "scenario_pullback", spy)
    loss = residual(start)
    gradient = residual.gradient(start)
    # One simulation of both conditions for the loss and its gradient
    assert calls == [["0", "1"]]
    assert loss == pytest.approx(residual.loss(start), rel=1e-6)
    monkeypatch.undo()
    # max |g - fd| / max |fd|
    assert _rel(gradient, _loss_fd(residual, start)) < 1e-5


def test_condition_values_differing_keep_their_own_gradients() -> None:
    start = {"k_in": 1.4, "k_out": 0.7}
    residual = _scenario_joint("adjoint", start)
    tree = residual.trees[0][1]
    tree.parts[1].settings.model.update_parameter("s_in", 1.5)
    subs = [residual._sub(i, start) for i in range(2)]
    assert tree._pullback(subs) is None
    # max |g - fd| / max |fd|
    assert _rel(residual.gradient(start), _loss_fd(residual, start)) < 1e-5


def test_condition_pullbacks_keep_their_tapes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 3-condition protocol fit on Native: one taped forward per condition and
    gradient, none re-run for the backwards (each tree keeps its own C tape)."""
    from functools import partial  # noqa: PLC0415

    from mxlpy import make_protocol  # noqa: PLC0415
    from mxlpy.adjoint_sensitivities._native_tree import NativeTree  # noqa: PLC0415
    from mxlpy.fit._problem import _joint  # noqa: PLC0415
    from mxlpy.integrators import Native  # noqa: PLC0415
    from mxlpy.runners import KineticRunner  # noqa: PLC0415

    pytest.importorskip("mxlpy_native")
    data = _values(_scenarios()["light"], TIMES).iloc[1:]
    conditions = {
        name: fit.Condition(
            data,
            protocol=make_protocol([(1.0, {"s_in": s}), (4.0, {"s_in": 2 * s})]),
        )
        for name, s in [("a", 1.0), ("b", 1.5), ("c", 2.0)]
    }
    start = {"k_in": 1.4, "k_out": 0.7}
    problem = setup_problem(
        _model(),
        conditions,
        start,
        loss_fn=fit.mean_squared,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=KineticRunner(  # type: ignore[arg-type]
            integrator=partial(Native, rtol=1e-10, atol=1e-12),
            derivatives="adjoint",
        ),
        bounds=None,
        prior=None,
        penalty=None,
        transform=None,
        postprocess_fn=None,
        standard_scale=False,
    )
    parts, sources = problem._settings(problem.model, list(start), {})
    residual = _joint(parts, sources, start)
    trees: list[NativeTree] = []
    original = NativeTree.forward

    def spy(self: NativeTree) -> Any:
        trees.append(self)
        return original(self)

    monkeypatch.setattr(NativeTree, "forward", spy)
    before = NativeTree.reforwards
    residual(start)
    gradient = residual.gradient(start)
    assert len(trees) == len(conditions)
    assert NativeTree.reforwards == before
    # Freed tapes re-run their forwards (the one-tape-per-library behaviour)
    for tree in trees:
        tree.release()
    np.testing.assert_allclose(residual.gradient(start), gradient, rtol=1e-12, atol=0)
    assert NativeTree.reforwards == before + len(conditions)


@pytest.mark.parametrize("name", ["light", "bolus", "steps"])
def test_single_scenario_gradient_from_its_pullback(name: str) -> None:
    from mxlpy.fit._gradient import GradientResidual  # noqa: PLC0415
    from mxlpy.fit.abstract import _Settings  # noqa: PLC0415
    from mxlpy.fit.residuals import scenario_residual  # noqa: PLC0415
    from mxlpy.runners import KineticRunner  # noqa: PLC0415

    sc = _scenarios()[name]
    times = {"light": TIMES, "bolus": [5.0, 5.5, 6.0, 7.0], "steps": [0.5, 1.5, 3.0]}
    data = _values(sc, times[name])
    start = {"k_in": 1.4, "k_out": 0.7}
    model = _model()
    settings = _Settings(
        model=model,
        data=data,
        y0=None,
        p_names=list(start),
        v_names=[],
        runner=KineticRunner(derivatives="adjoint"),  # type: ignore[arg-type]
        loss_fn=fit.mean_squared,
        standard_scale=False,
        scenario=sc,
    )
    residual = GradientResidual(scenario_residual, settings)
    assert residual.uses_pullback(start)
    residual(start)
    assert residual._pullback is not None
    assert residual._pullback.method != "finite_difference"
    # max |g - fd| / max |fd|
    assert _rel(residual.gradient(start), _loss_fd(residual, start)) < 1e-5
