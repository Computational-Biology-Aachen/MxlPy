# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Executing analyses: lowering, `from` continuation, failures and specs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import Model, Simulator, analysis
from mxlpy._steady_state_builder import SteadyStateModelBuilder

TIMES = [0.0, 0.5, 1.0, 2.0, 5.0]


def _model() -> Model:
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "s_in": 1.0, "broken": 0.0})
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
    m.add_reaction(
        "v_y",
        lambda y, b: 0.3 * y if b == 0 else float("nan"),
        args=["y", "broken"],
        stoichiometry={"y": -1},
    )
    return m


def _analysis(scenarios: dict[str, Any], **extra: Any) -> analysis.Analysis:
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [{"id": "a", "scenarios": scenarios, **extra}],
        }
    )
    return a


def _rel(a: Any, b: Any) -> float:
    """max |a - b| / max |b|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / np.abs(b).max())


def _steady(m: Model) -> dict[str, float]:
    res = Simulator(m).simulate_to_steady_state().get_result().unwrap_or_err()
    return {k: float(v) for k, v in res.get_new_y0().items()}


def _pulse(y0: dict[str, float], times: list[float], **parameters: float) -> Any:
    m = _model()
    m.update_variables(y0)
    m.update_parameters(parameters)
    res = Simulator(m).simulate_time_course(np.array(times)).get_result()
    return res.unwrap_or_err().get_variables()[["x", "y"]]


SCENARIOS: dict[str, Any] = {
    "dark": {"pre": [{"kind": "steadyState"}]},
    "light": {
        "from": "dark",
        "parameters": {"s_in": 3.0},
        "simulate": {"kind": "timeCourse", "tEval": TIMES},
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
        "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]},
    },
}


def test_from_continues_from_the_final_state() -> None:
    model = _model()
    res = analysis.execute(model, _analysis(SCENARIOS))

    dark = _steady(_model())
    light = _pulse(dark, TIMES, s_in=3.0)
    assert _rel(res.scenarios["light"][["x", "y"]], light) < 1e-6
    np.testing.assert_allclose(res.scenarios["light"].index, TIMES)

    # the pure prefix records one row at its final state
    assert len(res.scenarios["dark"]) == 1
    assert _rel(res.scenarios["dark"][["x", "y"]].iloc[0], list(dark.values())) < 1e-6

    # a child's clock starts at 0, its output continues the parent's
    end = light.iloc[-1].to_dict()
    bolus = _pulse({"x": 2 * end["x"], "y": end["y"]}, [0.0, 1.0], s_in=3.0)
    np.testing.assert_allclose(res.scenarios["bolus"].index, [5.0, 6.0])
    assert _rel(res.scenarios["bolus"][["x", "y"]], bolus) < 1e-6

    # the model passed in is unchanged
    assert model.get_parameter_values()["s_in"] == 1.0
    assert model.get_initial_conditions() == {"x": 0.0, "y": 0.0}


def test_shared_prefix_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = Simulator.simulate_to_steady_state

    def counted(self: Simulator, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Simulator, "simulate_to_steady_state", counted)
    scenarios = SCENARIOS | {
        "light2": {
            "from": "dark",
            "parameters": {"s_in": 2.0},
            "simulate": {"kind": "timeCourse", "tEval": TIMES},
        }
    }
    res = analysis.execute(_model(), _analysis(scenarios))
    assert len(calls) == 1

    dark = _steady(_model())
    expected = _pulse(dark, TIMES, s_in=2.0)
    assert _rel(res.scenarios["light2"][["x", "y"]], expected) < 1e-6


def test_parameters_of_one_scenario_dont_leak_into_another() -> None:
    scenarios = {
        "high": {
            "parameters": {"s_in": 3.0},
            "simulate": {"kind": "steadyState"},
        },
        "base": {"simulate": {"kind": "steadyState"}},
    }
    res = analysis.execute(_model(), _analysis(scenarios))
    assert _rel(res.scenarios["base"]["x"], [2.0]) < 1e-6
    assert _rel(res.scenarios["high"]["x"], [6.0]) < 1e-6


def test_allow_failure_gives_nan() -> None:
    failing = {
        "parameters": {"broken": 1.0},
        "simulate": {"kind": "timeCourse", "tEval": TIMES},
    }
    res = analysis.execute(
        _model(),
        _analysis({"bad": failing | {"allowFailure": True}, "ok": SCENARIOS["dark"]}),
    )
    assert res.scenarios["bad"].isna().all().all()
    with pytest.raises(Exception, match="bad"):
        analysis.execute(_model(), _analysis({"bad": failing}))


def test_steady_state_model_divides_by_zero_like_js() -> None:
    m = SteadyStateModelBuilder()
    m.add_parameters({"a": 1.0, "b": 0.0})
    m.add_derived("ratio", lambda a, b: a / b, args=["a", "b"])
    scenarios = {
        "zero": {"simulate": {"kind": "steadyState"}},
        "two": {"parameters": {"b": 2.0}, "simulate": {"kind": "steadyState"}},
    }
    res = analysis.execute(m, _analysis(scenarios))
    assert np.isinf(res.scenarios["zero"]["ratio"].iloc[0])
    assert res.scenarios["two"]["ratio"].iloc[0] == 0.5


@pytest.mark.parametrize(
    ("scenarios", "match"),
    [
        ({"a": {"from": "b"}, "b": {"from": "a"}}, "cycle"),
        ({"a": {"from": "missing"}}, "missing"),
        (
            {
                "a": {"pre": [{"kind": "steadyState"}]},
                "b": {"from": "a", "edits": [{"removeReaction": "v_y"}]},
            },
            "edits",
        ),
    ],
)
def test_invalid_from(scenarios: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _analysis(scenarios)


def test_check_against_golden() -> None:
    a = _analysis(
        SCENARIOS,
        golden={
            "light_x": {
                "x": {"type": "Name", "value": "light.time"},
                "y": {"type": "Name", "value": "light.x"},
            }
        },
    )
    res = analysis.execute(_model(), a)
    x = res.scenarios["light"]["x"]
    golden = {"a": {"light_x": {"x": list(x.index), "y": list(x.to_numpy())}}}
    checked = analysis.check(res, golden)
    assert checked.loc["light_x", "error"] < 1e-12
    assert checked.loc["light_x", "passed"]
    shifted = {"a": {"light_x": {"x": list(x.index), "y": list(x.to_numpy() * 1.1)}}}
    assert not analysis.check(res, shifted).loc["light_x", "passed"]


def test_scenario_tables_are_indexed_by_time() -> None:
    res = analysis.execute(_model(), _analysis(SCENARIOS))
    assert isinstance(res.scenarios["light"], pd.DataFrame)
    assert res.scenarios["light"].index.name == "time"


def test_initial_assignments_and_division_by_zero() -> None:
    from mxlpy import fns  # noqa: PLC0415
    from mxlpy.types import InitialAssignment  # noqa: PLC0415

    m = _model()
    m.add_parameter("twice_k", InitialAssignment(fn=fns.twice, args=["k_in"]))
    m.add_parameter("zero", 0.0)
    m.add_derived("inv", fns.div, args=["x", "zero"])
    scenarios = {
        "base": {
            "parameters": {
                "s_in": {"type": "Name", "value": "param.twice_k"},
            },
            "simulate": {"kind": "steadyState"},
        }
    }
    res = analysis.execute(m, _analysis(scenarios))
    assert _rel(res.scenarios["base"]["x"], [4.0]) < 1e-6
    assert np.isinf(res.scenarios["base"]["inv"].iloc[0])


def _total(spectrum: pd.Series) -> float:
    return np.sum(spectrum)


def _uptake(light: float, x: float) -> float:
    return light * x


def test_set_data_reads_the_analysis_data_on_native() -> None:
    """The C executor's eligibility check builds edited models with the file's data."""
    native = pytest.importorskip("mxlpy.integrators").Native
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_data("spectrum", pd.Series(np.ones(3)))
        .add_derived("light", _total, args=["spectrum"])
        .add_reaction("v", _uptake, args=["light", "x"], stoichiometry={"x": -1})
    )
    a = _analysis(
        {
            "dim": {
                "edits": [
                    {"setData": "spectrum", "to": {"type": "Name", "value": "data.dim"}}
                ],
                "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]},
            }
        },
        data={"dim": [0.1, 0.2, 0.2]},
    )
    x = analysis.execute(model, a, integrator=native).scenarios["dim"]["x"]
    assert x.iloc[-1] == pytest.approx(np.exp(-0.5), rel=1e-5)
