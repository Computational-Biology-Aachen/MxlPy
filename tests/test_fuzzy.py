# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pandas as pd

from mxlpy import KineticModelBuilder, Simulator, fns
from mxlpy.fuzzy import ThompsonState, _thompson_worker, thompson_sampling
from mxlpy.runners import KineticRunner


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_variable("S", 1.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1})
    )


def _data(times: list[float]) -> pd.DataFrame:
    unique = np.unique(times)
    res = (
        Simulator(_model().update_parameter("k", 0.5))
        .simulate_time_course(unique)
        .get_result()
        .unwrap_or_err()
    )
    return res.variables.loc[times, ["S"]]


def test_thompson_worker_replicates_and_unsorted() -> None:
    times = [2.0, 0.0, 1.0, 1.0, 0.0, 3.0]
    data = _data(times)
    _, pred = _thompson_worker(
        ({"k": 0}, {"k": 0.5}), _model(), data, runner=KineticRunner()
    )
    assert pred is not None
    assert list(pred.index) == times
    np.testing.assert_allclose(pred["S"], data["S"], rtol=1e-6)


def test_thompson_sampling_with_replicates() -> None:
    data = _data([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    state = ThompsonState.from_parameter_values({"k": [0.5, 5.0]})
    state.rng = np.random.default_rng(0)
    state = thompson_sampling(
        _model(), data, state, rtol=1e-3, n=10, parallel=False, disable_tqdm=True
    )
    k = state.state["k"]
    # the true value succeeds, the wrong one fails
    assert k.loc[0, "success"] > 1
    assert k.loc[1, "success"] == 1
    assert int(k[["success", "fail"]].to_numpy().sum()) == 10 + 4


def test_thompsonstate_update() -> None:
    state = ThompsonState.from_parameter_values({"k": [1.0, 2.0]})
    data = pd.DataFrame({"S": [1.0]})
    state.update({"k": 0}, data, data, rtol=1e-3)
    state.update({"k": 1}, None, data, rtol=1e-3)
    assert list(state.state["k"]["success"]) == [2, 1]
    assert list(state.state["k"]["fail"]) == [1, 2]
