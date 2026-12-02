# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Analysis scenarios as fit conditions (`fit.Condition(scenario=...)`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from mxlpy import Model, Simulator, analysis, fit, identify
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
