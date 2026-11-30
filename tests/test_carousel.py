# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""
FIXME: needs testing
"""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Simulator, fit, fns
from mxlpy.carousel import (
    Carousel,
    ReactionTemplate,
    carousel_steady_state,
    carousel_time_course,
)


def test_carousel_protocol() -> None:
    # FIXME: implement this
    assert True


def test_carousel_protocol_time_course() -> None:
    # FIXME: implement this
    assert True


def test_carousel_steady_state() -> None:
    # FIXME: implement this
    assert True


def test_carousel_time_course(tmp_path: Path) -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"kin": 0.3, "k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("v_in", fns.constant, args=["kin"], stoichiometry={"x": 1})
        .add_reaction(
            "v_out", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
        )
    )
    times = np.linspace(0.5, 6.0, 12)
    truth = deepcopy(model).update_parameters({"kin": 1.0, "k": 0.5})
    res = Simulator(truth, y0={"x": 2.0}).simulate_time_course(times)
    data = res.get_result().unwrap_or_err().variables.loc[times, ["x"]]
    carousel = Carousel(
        model,
        {
            "v_out": [
                ReactionTemplate(fns.mass_action_1s, ["x", "k"]),
                ReactionTemplate(
                    fns.michaelis_menten_1s, ["x", "k", "km"], {"km": 1.0}
                ),
            ]
        },
    )
    log = tmp_path / "events.jsonl"
    fits = carousel_time_course(
        carousel,
        p0={"k": 1.0},
        data=fit.Condition(data, y0={"x": 2.0}, parameters={"kin": 1.0}, noise=0.01),
        minimizer=fit.LocalScipyMinimizer(),
        callback=fit.JsonlCallback(log),
    )
    assert len(fits.fits) == 2
    assert abs(fits.get_best_fit().best_pars["k"] - 0.5) < 1e-3
    # the variants are fitted in parallel, each tagged with its index
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert {e["start"] for e in events if e["kind"] == "finished"} == {"0", "1"}

    # serially, an in-memory callback collects the events
    collected: list[fit.FitEvent] = []
    carousel_time_course(
        carousel,
        p0={"k": 1.0},
        data=fit.Condition(data, y0={"x": 2.0}, parameters={"kin": 1.0}, noise=0.01),
        minimizer=fit.LocalScipyMinimizer(),
        parallel=False,
        callback=collected.append,
    )
    assert [e.start for e in collected if e.kind == "finished"] == ["0", "1"]

    protocol = pd.DataFrame({"kin": [1.0]}, index=pd.Index([6.0], name="time"))
    with pytest.raises(ValueError, match="fit it with carousel_protocol_time_course"):
        carousel_time_course(
            carousel,
            p0={"k": 1.0},
            data=fit.Condition(data, protocol=protocol),
            minimizer=fit.LocalScipyMinimizer(),
        )
    with pytest.raises(ValueError, match="steady-state fits don't take"):
        carousel_steady_state(
            carousel,
            p0={"k": 1.0},
            data=fit.Condition(data.iloc[-1], protocol=protocol),
            minimizer=fit.LocalScipyMinimizer(),
        )


def test_carouselsteadystate_get_variables_by_model() -> None:
    # FIXME: implement this
    assert True


def test_carouseltimecourse_get_variables_by_model() -> None:
    # FIXME: implement this
    assert True
