# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Simulator, fit, fns

T = np.linspace(0.5, 6.0, 12)
SIGMA = 0.01
TRUE = {"kin": 1.0, "k": 0.5}


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"kin": 0.3, "k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("v_in", fns.constant, args=["kin"], stoichiometry={"x": 1})
        .add_reaction(
            "v_out", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
        )
    )


def _time_course(protocol: pd.DataFrame | None = None) -> pd.DataFrame:
    sim = Simulator(_model().update_parameters(TRUE).update_variable("x", 2.0))
    if protocol is None:
        sim.simulate_time_course(T)
    else:
        sim.simulate_protocol_time_course(protocol, T)
    return sim.get_result().unwrap_or_err().variables.loc[T, ["x"]]


def _protocol() -> pd.DataFrame:
    return pd.DataFrame({"kin": [1.0, 2.0]}, index=pd.Index([3.0, 6.0], name="time"))


MINIMIZER = fit.LocalScipyMinimizer()


def test_ensemble_time_course_with_condition_and_callback() -> None:
    events: list[fit.FitEvent] = []
    condition = fit.Condition(
        _time_course(), y0={"x": 2.0}, parameters={"kin": 1.0}, noise=SIGMA
    )
    res = fit.ensemble_time_course(
        [_model(), _model().update_parameter("k", 2.0)],
        p0={"k": 1.0},
        data=condition,
        minimizer=MINIMIZER,
        parallel=False,
        callback=events.append,
    )
    assert len(res.fits) == 2
    for f in res.fits:
        assert f.best_pars["k"] == pytest.approx(0.5, rel=1e-3)
        # the condition's parameters are set in every member
        assert f.model.get_parameter_values()["kin"] == 1.0
    assert {e.start for e in events} == {"0", "1"}
    assert [e.start for e in events if e.kind == "finished"] == ["0", "1"]


def test_ensemble_without_callback_or_condition() -> None:
    res = fit.ensemble_time_course(
        [_model().update_parameter("kin", 1.0)],
        p0={"k": 1.0},
        data=_time_course(),
        y0={"x": 2.0},
        loss_fn=fit.GaussianNll(SIGMA),
        minimizer=MINIMIZER,
        parallel=False,
    )
    assert res.get_best_fit().best_pars["k"] == pytest.approx(0.5, rel=1e-3)


def test_ensemble_protocol_time_course_condition_protocol() -> None:
    protocol = _protocol()
    condition = fit.Condition(_time_course(protocol), y0={"x": 2.0}, protocol=protocol)
    res = fit.ensemble_protocol_time_course(
        [_model()],
        p0={"k": 1.0},
        data=condition,
        minimizer=MINIMIZER,
        parallel=False,
    )
    assert res.get_best_fit().best_pars["k"] == pytest.approx(0.5, rel=1e-3)
    with pytest.raises(ValueError, match="Pass a protocol"):
        fit.ensemble_protocol_time_course(
            [_model()], p0={"k": 1.0}, data=_time_course(), minimizer=MINIMIZER
        )
    with pytest.raises(ValueError, match="fit it with ensemble_protocol_time_course"):
        fit.ensemble_time_course(
            [_model()], p0={"k": 1.0}, data=condition, minimizer=MINIMIZER
        )
    steady = fit.Condition(pd.Series({"x": 2.0}), protocol=protocol)
    with pytest.raises(ValueError, match="steady-state fits don't take"):
        fit.ensemble_steady_state(
            [_model()], p0={"k": 1.0}, data=steady, minimizer=MINIMIZER
        )


def test_ensemble_steady_state_condition() -> None:
    events: list[fit.FitEvent] = []
    res = fit.ensemble_steady_state(
        [_model()],
        p0={"k": 1.0},
        data=fit.Condition(pd.Series({"x": 4.0}), parameters={"kin": 2.0}),
        minimizer=MINIMIZER,
        parallel=False,
        callback=events.append,
    )
    assert res.get_best_fit().best_pars["k"] == pytest.approx(0.5, rel=1e-3)
    assert events[-1].kind == "finished"
    assert events[-1].start == "0"


@pytest.mark.parametrize(
    ("condition", "match"),
    [
        ({"parameters": {"k": 1.0}}, "set by the condition"),
        ({"local": {"k": "k_mut"}}, "several data sets"),
    ],
)
def test_ensemble_condition_checks(condition: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        fit.ensemble_time_course(
            [_model()],
            p0={"k": 1.0},
            data=fit.Condition(_time_course(), **condition),
            minimizer=MINIMIZER,
        )
