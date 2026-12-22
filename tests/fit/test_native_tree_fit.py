# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Scenario fit conditions in the compiled loop: op-tree fits (#296).

Conditions with `from` chains run as one op-tree fit in C (`mxn_fit_init_tree`,
each shared prefix once per evaluation); a condition the executor can't run
is a host experiment of the same session, its residuals from the Python
executor; a moving switch time is one re-lowered at every θ and run on the
C executor. Both reach the optimum the scipy backend finds.
"""

from __future__ import annotations

import logging
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import Derived, Simulator, fit
from mxlpy.analysis import _conditions as ac
from mxlpy.analysis import _ops
from mxlpy.analysis._native_tree import OT_SWITCH
from mxlpy.fit import _native
from mxlpy.fit import _native_tree as native_tree
from mxlpy.fit._problem import setup_problem
from mxlpy.integrators import Native
from mxlpy.integrators._native.backends import problem
from mxlpy.runners import KineticRunner, default_runner

sys.path.insert(0, str(Path(__file__).parent))
import test_scenario_condition as sc

pytestmark = pytest.mark.skipif(
    problem("llvm") is not None and problem("wasm") is not None,
    reason="needs a Native backend",
)

NATIVE = fit.LeastSquaresMinimizer(method="lm", backend="native")
SCIPY = fit.LeastSquaresMinimizer(method="lm")
START = {"k_in": 2.0, "k_out": 0.9}
RUNNER_TOL = {"rtol": 1e-10, "atol": 1e-12}


@pytest.fixture(autouse=True)
def _reset_warnings() -> None:
    _native._WARNED.clear()


def _runner() -> KineticRunner:
    return KineticRunner(integrator=partial(Native, **RUNNER_TOL))


def _moving() -> dict[str, Any]:
    """A protocol whose second step lasts 2 * `param.s_in` (an expression duration)."""
    two_s_in = {
        "type": "Mul",
        "children": [
            {"type": "Name", "value": "param.s_in"},
            {"type": "Num", "value": 2},
        ],
    }
    return {
        "moving": {
            "from": "dark",
            "simulate": {
                "kind": "protocol",
                "steps": [
                    {"duration": 1, "set": {}},
                    {"duration": two_s_in, "set": {}},
                ],
            },
        }
    }


def _conditions(names: list[tuple[str, Any]], **extra: Any) -> dict[str, fit.Condition]:
    scenarios = sc._scenarios(**extra)
    return {
        name: fit.Condition(sc._values(scenarios[name], t), scenario=scenarios[name])
        for name, t in names
    }


def _fit(
    conditions: dict[str, fit.Condition],
    minimizer: Any,
    *,
    start: dict[str, float] = START,
    allow_failure: bool = False,
    postprocess_fn: Any = None,
    model: Any = None,
    loss_fn: Any = fit.mean_squared,
) -> Any:
    p = setup_problem(
        sc._model() if model is None else model,
        conditions,
        start,
        loss_fn=loss_fn,
        minimizer=minimizer,
        y0=None,
        protocol=None,
        runner=_runner(),
        bounds=None,
        prior=None,
        penalty=None,
        transform=None,
        postprocess_fn=postprocess_fn,
        standard_scale=False,
    )
    res = p.fit(p.model, {}, start)
    if allow_failure and res is None:
        return None
    assert res is not None
    return res[1]


class _Spy:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.fits: list[Any] = []
        original = _native._run_tree

        def run(fit_: Any, *args: Any, **kwargs: Any) -> Any:
            self.fits.append(fit_)
            return original(fit_, *args, **kwargs)

        monkeypatch.setattr(_native, "_run_tree", run)


def test_scenario_conditions_fit_in_the_compiled_tree(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    spy = _Spy(monkeypatch)
    conditions = _conditions(
        [
            ("light", sc.TIMES),
            ("bolus", [5.0, 5.5, 6.0, 7.0]),
            ("steps", [0.5, 1, 2, 3]),
        ]
    )
    with caplog.at_level(logging.WARNING):
        got = _fit(conditions, NATIVE)
    assert "scipy" not in caplog.text
    [tree] = spy.fits
    assert tree.hosts == []
    # dark is shared by all three, light by bolus: 2 prefix nodes + 3 conditions
    assert len(tree.wire.parent) == 5
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6


def test_single_scenario_condition_fits_in_the_compiled_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _Spy(monkeypatch)
    got = _fit(_conditions([("bolus", [5.0, 5.5, 6.0, 7.0])]), NATIVE)
    assert len(spy.fits) == 1
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6


def test_moving_switch_time_runs_on_the_native_host(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    spy = _Spy(monkeypatch)
    conditions = _conditions(
        [("light", sc.TIMES), ("moving", [0.5, 1.0, 1.5, 2.0])], **_moving()
    )
    with caplog.at_level(logging.INFO, logger="mxlpy.fit._native_tree"):
        got = _fit(conditions, NATIVE)
    [tree] = spy.fits
    assert [(p.reason, p.native) for p in tree.hosts] == [(native_tree.MOVING, True)]
    assert "Fit condition moving is evaluated re-lowered at every θ" in caplog.text
    want = _fit(conditions, SCIPY)
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6
        assert abs(got[k] - want[k]) / v < 1e-6


###############################################################################
# A fitted switch time (moving step boundaries, re-lowered at every θ)
###############################################################################

SWITCH_TRUE = {"k_in": 1.0, "k_out": 0.5, "t_sw": 1.2}
SWITCH_TIMES = [0.5, 1.0, 1.5, 2.0, 2.5]


def _switch_model() -> Any:
    m = sc._model()
    m.add_parameter("t_sw", SWITCH_TRUE["t_sw"])
    return m


def _switch_scenario(*, scaled_k_in: bool = False) -> dict[str, Any]:
    """Light (s_in = 2) for `t_sw`, then dim light (s_in = 0.5) for 2.

    `scaled_k_in`: the second step also sets the fitted k_in (to 1.5 k_in).
    """
    second: dict[str, Any] = {"s_in": 0.5}
    if scaled_k_in:
        second["k_in"] = {
            "type": "Mul",
            "children": [
                {"type": "Name", "value": "param.k_in"},
                {"type": "Num", "value": 1.5},
            ],
        }
    return {
        "switch": {
            "from": "dark",
            "simulate": {
                "kind": "protocol",
                "steps": [
                    {
                        "duration": {"type": "Name", "value": "param.t_sw"},
                        "set": {"s_in": 2.0},
                    },
                    {"duration": 2, "set": second},
                ],
            },
        }
    }


def _switch_conditions(**kwargs: Any) -> dict[str, fit.Condition]:
    scenarios = sc._scenarios(**_switch_scenario(**kwargs))
    m = _switch_model()
    out = {}
    for name, t in [("light", sc.TIMES), ("switch", SWITCH_TIMES)]:
        res = ac.simulate(m, scenarios[name], np.asarray(t), default_runner(m))
        data = cast("pd.DataFrame", res.unwrap_or_err().get_variables()[["x", "y"]])
        out[name] = fit.Condition(data, scenario=scenarios[name])
    return out


def _switch_fit(
    conditions: dict[str, fit.Condition], minimizer: Any, t_sw: float
) -> dict[str, float]:
    start = {"k_in": 2.0, "k_out": 0.9, "t_sw": t_sw}
    return _fit(conditions, minimizer, start=start, model=_switch_model())


def _max_rel(got: dict[str, float], want: dict[str, float]) -> float:
    """max over θ of |got - want| / |want|."""
    return max(abs(got[k] - v) / abs(v) for k, v in want.items())


def test_fitted_switch_time_crossing_an_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """From t_sw = 0.9 the boundary crosses the observation at 1.0 to 1.2."""
    spy = _Spy(monkeypatch)
    conditions = _switch_conditions()
    got = _switch_fit(conditions, NATIVE, 0.9)
    [tree] = spy.fits
    assert [p.native for p in tree.hosts] == [True]
    assert _max_rel(got, SWITCH_TRUE) < 1e-6
    want = _switch_fit(conditions, SCIPY, 0.9)
    assert _max_rel(got, want) < 1e-6


def test_fit_starting_on_an_observation_time_converges() -> None:
    """t_sw = 1.0 puts the boundary on the observation at 1.0 (a kink)."""
    got = _switch_fit(_switch_conditions(), NATIVE, 1.0)
    assert _max_rel(got, SWITCH_TRUE) < 1e-6


def test_moving_condition_that_also_sets_a_fitted_rate_constant() -> None:
    """Every fitted name is bound at θ, also k_in the second step scales."""
    got = _switch_fit(_switch_conditions(scaled_k_in=True), NATIVE, 0.9)
    assert _max_rel(got, SWITCH_TRUE) < 1e-6


def test_moving_jacobian_matches_central_differences() -> None:
    """Forward sensitivities with the shift terms against central FD.

    Near (not on) a crossing: t_sw = 0.98, the observation at 1.0 just
    after the boundary; h keeps both sides of the difference there.
    Max-abs relative error over the observations, per parameter.
    """
    m = _switch_model()
    point = {"k_in": 1.3, "k_out": 0.6, "t_sw": 0.98}
    m.update_parameters(point)
    scenario = sc._scenarios(**_switch_scenario())["switch"]
    times = np.asarray(SWITCH_TIMES)
    sens = ac.sensitivities(m, scenario, times, list(point), default_runner(m))
    derivatives = sens.unwrap_or_err().derivatives

    def values(**updates: float) -> np.ndarray:
        mm = _switch_model()
        mm.update_parameters(point | updates)
        res = ac.simulate(mm, scenario, times, default_runner(mm))
        frame = res.unwrap_or_err().get_variables()[["x", "y"]]
        return np.asarray(frame.loc[times], dtype=float)

    for k, v in point.items():
        h = 1e-6 * v
        fd = (values(**{k: v + h}) - values(**{k: v - h})) / (2 * h)
        got = np.asarray(derivatives[k].loc[times, ["x", "y"]], dtype=float)
        assert np.abs(got - fd).max() / np.abs(fd).max() < 1e-4, k


@pytest.mark.parametrize("jacobian", [False, True])
def test_host_exception(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, *, jacobian: bool
) -> None:
    """A failed trial point is a rejected step, a failed Jacobian ends the fit.

    Zero rows in its place would let the fit stop as if it had converged.
    """
    original = _native._host_rows
    raised: list[bool] = []

    def host_rows(*args: Any, **kwargs: Any) -> Any:
        evaluate = original(*args, **kwargs)
        seen: list[bool] = []

        def flaky(part: int, updates: Any, want_jac: bool) -> Any:  # noqa: FBT001
            # after the start's evaluations and its Jacobian: a trial point
            if not raised and want_jac == jacobian and (jacobian or any(seen)):
                raised.append(want_jac)
                msg = "a host failure"
                raise RuntimeError(msg)
            seen.append(want_jac)
            return evaluate(part, updates, want_jac)

        return flaky

    monkeypatch.setattr(_native, "_host_rows", host_rows)
    start = {"k_in": 2.0, "k_out": 0.9, "t_sw": 0.9}
    got = _fit(
        _switch_conditions(),
        NATIVE,
        start=start,
        model=_switch_model(),
        allow_failure=jacobian,
    )
    assert raised == [jacobian]
    if jacobian:
        assert got is None
        assert "last in experiment switch" in caplog.text
    else:
        assert _max_rel(got, SWITCH_TRUE) < 1e-6


def test_moving_duration_past_the_data_at_the_start_names_the_condition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """t_sw = 0.2 ends the run at 2.2, before the observation at 2.5."""
    failures: list[str] = []
    original = _native._run_tree

    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except _native._StartFailed as e:
            failures.append(str(e))
            raise

    monkeypatch.setattr(_native, "_run_tree", run)
    start = {"k_in": 2.0, "k_out": 0.9, "t_sw": 0.2}
    got = _fit(
        _switch_conditions(),
        NATIVE,
        start=start,
        model=_switch_model(),
        allow_failure=True,
    )
    assert got is None
    want = (
        "the model can't be simulated at the start values (switch): the data"
        " times [2.5] are past the run's end"
    )
    assert failures == [want]


def test_compiled_tree_equals_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off the truth (perturbed data): both backends reach the same optimum."""
    spy = _Spy(monkeypatch)
    conditions = _conditions([("light", sc.TIMES), ("steps", [0.5, 1, 2, 3])])
    rng = np.random.default_rng(1)
    for c in conditions.values():
        data: pd.DataFrame = c.data  # type: ignore[assignment]
        data *= 1 + 0.05 * rng.standard_normal(data.shape)
    got = _fit(conditions, NATIVE)
    assert len(spy.fits) == 1
    want = _fit(conditions, SCIPY)
    for k in sc.TRUE:
        assert abs(got[k] - want[k]) / abs(want[k]) < 1e-5


def test_only_python_host_conditions_fall_back_to_scipy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    want = _fit(_conditions([("light", sc.TIMES)]), SCIPY, postprocess_fn=lambda d: d)
    with caplog.at_level(logging.WARNING):
        got = _fit(
            _conditions([("light", sc.TIMES)]), NATIVE, postprocess_fn=lambda d: d
        )
    assert "no condition runs in the compiled tree" in caplog.text
    assert _max_rel(got, want) < 1e-6


def test_moving_conditions_alone_fit_in_the_compiled_loop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A tree without nodes: the native hosts are its only rows."""
    spy = _Spy(monkeypatch)
    conditions = _switch_conditions()
    del conditions["light"]
    with caplog.at_level(logging.WARNING):
        got = _switch_fit(conditions, NATIVE, 0.9)
    assert "scipy" not in caplog.text
    [tree] = spy.fits
    assert tree.wire.parent == []
    assert [p.native for p in tree.hosts] == [True]
    assert _max_rel(got, SWITCH_TRUE) < 1e-6


def _assigned_switch_model() -> Any:
    """`_switch_model` whose x starts at 3 k_in, by an initial assignment."""
    from mxlpy import InitialAssignment, fns  # noqa: PLC0415

    m = _switch_model()
    m.add_parameter("three", 3.0)
    m.update_variable("x", InitialAssignment(fn=fns.mul, args=["three", "k_in"]))
    return m


def _mixed_outputs(df: pd.DataFrame) -> pd.DataFrame:
    """Nonlinear, across columns and across rows; changes its argument in place."""
    df["x"] = df["x"] * df["y"] / df["y"].max()
    df["y"] = df["y"].diff()
    return df


SWITCH_START = {"k_in": 2.0, "k_out": 0.9, "t_sw": 0.9}


def test_structures_of_a_chain_keep_the_models_defaults() -> None:
    """A later node adding k_out back takes the model's value, not the one a parent set."""
    raw = {
        "lead": {
            "parameters": {"k_out": 0.9},
            "stages": [
                {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}},
                {
                    "edits": [DROP_K_OUT],
                    "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]},
                },
            ],
        },
        "back": {
            "from": "lead",
            "stages": [
                {
                    "edits": [{"addParameter": "spare", "value": 1.0}],
                    "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0]},
                }
            ],
        },
    }
    scenarios = sc._scenarios(**raw)
    chain = {k: scenarios[k] for k in raw}
    m = sc._model()
    times = np.array([2.0, 3.0, 4.0])
    got = ac.simulate(m, chain["back"], times, _runner()).unwrap_or_err()
    want = _ops.Executor(m, lambda _: partial(Native, **RUNNER_TOL)).execute(
        _ops.lower(chain), {"back"}
    )["back"]
    assert want is not None
    a = got.get_variables().loc[times, ["x", "y"]].to_numpy()
    b = want[["x", "y"]].to_numpy()
    assert np.abs(a - b).max() / np.abs(b).max() < 1e-8


@pytest.mark.parametrize("falls_back", [False, True])
@pytest.mark.parametrize("native", [True, False])
def test_default_rows_are_at_the_models_values(
    monkeypatch: pytest.MonkeyPatch, *, falls_back: bool, native: bool
) -> None:
    """y0 = k_out² of a child adding y back, after a parent set k_out: central differences.

    `falls_back`: C refuses every node, after its leading ops ran.
    """
    from mxlpy import InitialAssignment  # noqa: PLC0415
    from mxlpy.analysis import _native_tree  # noqa: PLC0415

    if falls_back:

        def refuse(*_: Any, **__: Any) -> Any:
            msg = "refused"
            raise _native_tree.NativeUnsupported(msg)

        monkeypatch.setattr(_native_tree, "call_tree", refuse)
    original = _ops.Executor.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **(kwargs | {"native": native}))

    monkeypatch.setattr(_ops.Executor, "__init__", init)
    clamp = [{"clampVariable": "y", "to": 0.5}]
    spare = [{"addParameter": "spare", "value": 1.0}]

    def run(*t: float) -> dict[str, Any]:
        return {"kind": "timeCourse", "tEval": list(t)}

    lead = {
        "parameters": {"k_out": 0.9},
        "stages": [
            {"simulate": run(0.0, 1.0)},
            {"edits": clamp, "simulate": run(0.0, 1.0)},
        ],
    }
    scenarios = sc._scenarios(
        lead=lead,
        base={"from": "lead", "stages": [{"simulate": run(0.0, 1.0, 2.0)}]},
        edited={
            "from": "lead",
            "stages": [{"edits": spare, "simulate": run(0.0, 1.0, 2.0)}],
        },
    )
    times = np.array([3.0, 4.0])
    point = {"k_in": 1.3, "k_out": 0.6}

    def model(**updates: float) -> Any:
        m = sc._model()
        m.update_variable("y", InitialAssignment(fn=lambda k: k * k, args=["k_out"]))
        m.update_parameters(point | updates)
        return m

    def values(name: str, **updates: float) -> np.ndarray:
        res = ac.simulate(model(**updates), scenarios[name], times, _runner())
        frame = res.unwrap_or_err().get_variables()
        return np.asarray(frame.loc[times, ["x", "y"]], dtype=float)

    for name in ("base", "edited"):
        sens = ac.sensitivities(
            model(), scenarios[name], times, list(point), _runner()
        ).unwrap_or_err()
        got = np.asarray(sens.derivatives["k_out"].loc[times, ["x", "y"]], dtype=float)
        h = 1e-5
        fd = (values(name, k_out=0.6 + h) - values(name, k_out=0.6 - h)) / (2 * h)
        assert np.abs(got - fd).max() / np.abs(fd).max() < 1e-5, name


def _switch_data(
    model: Any, postprocess_fn: Any = None, *, root: bool = False
) -> dict[str, fit.Condition]:
    """The moving condition alone, its data simulated on `model`.

    `root`: from the model's initial values instead of a steady state.
    """
    raw = _switch_scenario()
    if root:
        del raw["switch"]["from"]
    scenario = sc._scenarios(**raw)["switch"]
    res = ac.simulate(model, scenario, np.asarray(SWITCH_TIMES), _runner())
    data = cast("pd.DataFrame", res.unwrap_or_err().get_combined())
    if postprocess_fn is not None:
        data = postprocess_fn(data.copy())
    return {"switch": fit.Condition(data[["x", "y"]], scenario=scenario)}


@pytest.mark.parametrize(
    ("make", "postprocess_fn", "start"),
    [
        (_assigned_switch_model, None, SWITCH_START),
        (_switch_model, _mixed_outputs, SWITCH_START),
        (_switch_model, None, {"k_in": 1.2, "k_out": 0.6, "t_sw": 1.1, "x": 0.5}),
        (_assigned_switch_model, _mixed_outputs, SWITCH_START),
    ],
    ids=["initial assignment", "postprocess", "fitted y0", "both"],
)
def test_moving_condition_with_another_host_reason_is_native(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    make: Any,
    postprocess_fn: Any,
    start: dict[str, float],
) -> None:
    """Exact Jacobians in the compiled loop, against central differences."""
    spy = _Spy(monkeypatch)
    evaluators: list[Any] = []
    original = _native._host_rows

    def host_rows(*args: Any, **kwargs: Any) -> Any:
        evaluators.append(original(*args, **kwargs))
        return evaluators[-1]

    monkeypatch.setattr(_native, "_host_rows", host_rows)
    m = make()
    truth = {
        k: float((m.get_parameter_values() | m.get_initial_conditions())[k])
        for k in start
    }
    conditions = _switch_data(make(), postprocess_fn, root=True)
    with caplog.at_level(logging.WARNING):
        got = _fit(
            conditions, NATIVE, start=start, model=m, postprocess_fn=postprocess_fn
        )
    assert caplog.text == ""
    [tree] = spy.fits
    assert [(p.reason, p.native) for p in tree.hosts] == [(native_tree.MOVING, True)]
    for k, v in truth.items():
        assert abs(got[k] - v) / max(abs(v), 1.0) < 1e-6, k

    [evaluate] = evaluators
    _, jac = evaluate(0, start, True)  # noqa: FBT003
    for j, (k, v) in enumerate(start.items()):
        h = 1e-3 * v  # below, the solver's noise dominates the difference
        up, _ = evaluate(0, start | {k: v + h}, False)  # noqa: FBT003
        down, _ = evaluate(0, start | {k: v - h}, False)  # noqa: FBT003
        fd = (up - down) / (2 * h)
        # max |jac - fd| / max |fd|
        assert np.abs(jac[:, j] - fd).max() / np.abs(fd).max() < 1e-5, k


def test_moving_condition_fitting_initial_values_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No fitted parameter: the session's one model has no directions."""
    spy = _Spy(monkeypatch)
    m = _switch_model()
    truth = float(m.get_initial_conditions()["x"])
    got = _fit(
        _switch_data(_switch_model(), root=True), NATIVE, start={"x": 0.5}, model=m
    )
    [tree] = spy.fits
    assert [p.native for p in tree.hosts] == [True]
    assert abs(got["x"] - truth) / max(abs(truth), 1.0) < 1e-6


def test_postprocess_fn_with_a_one_sided_domain() -> None:
    """A derivative where only one side of the difference is finite, and none."""

    class Sens:
        simulated = pd.DataFrame({"x": [1.0, 4.0], "gone": [np.nan, 1.0]})
        derivatives: ClassVar = {
            "k": pd.DataFrame({"x": [1.0, 1.0], "gone": [np.nan, 0.0]})
        }

    part = object.__new__(_native._ExactJacobian)
    part.names = ["x"]
    part._columns = ["x", "gone"]
    part._predict = lambda *_, **__: None  # type: ignore[method-assign]

    def only_from(limit: float) -> Any:
        return lambda df: df.assign(x=np.where(df["x"] >= limit, df["x"] ** 2, np.nan))

    part.settings = SimpleNamespace(postprocess_fn=only_from(1.0))  # type: ignore[assignment]
    d = part._derivative(cast("Any", Sens), "k", {"k": 1.0})
    assert np.abs(d["x"].to_numpy() / [2.0, 8.0] - 1).max() < 1e-5

    part.settings = SimpleNamespace(  # type: ignore[assignment]
        postprocess_fn=lambda df: df.assign(x=np.where(df["x"] == 1.0, 1.0, np.nan))
    )
    with pytest.raises(ValueError, match=r"no finite derivative w\.r\.t\. 'k'"):
        part._derivative(cast("Any", Sens), "k", {"k": 1.0})


def test_moving_conditions_without_exact_jacobians_stay_python_hosts() -> None:
    """Values without sensitivities: named derived parameters, terms."""
    from mxlpy import fns  # noqa: PLC0415
    from mxlpy.fit._gradient import GradientResidual  # noqa: PLC0415

    def inexact(m: Any, names: list[str], postprocess_fn: Any) -> str | None:
        part = object.__new__(GradientResidual)
        part.kind, part.names = "scenario", names
        part.settings = cast(
            "Any",
            SimpleNamespace(model=m, runner=_runner(), postprocess_fn=postprocess_fn),
        )
        return native_tree._inexact(part)

    m = _switch_model()
    m.add_derived("ratio", fn=fns.div, args=["k_in", "k_out"])
    for function in (None, lambda df: df):
        assert inexact(m, ["x"], function) is None
        assert "['ratio']" in str(inexact(m, ["x", "ratio"], function))
    m.add_term("leak", fns.mul, args=["k_out", "x"], target="x", mechanism="additive")
    assert inexact(m, ["x"], None) is None
    assert "['leak']" in str(inexact(m, ["leak"], None))
    assert "term contributions" in str(inexact(m, ["x"], lambda df: df))


def test_data_of_a_derived_parameter_fits_by_finite_differences() -> None:
    """Forward sensitivities have no derived parameters: `GradientResidual` falls back."""

    def make() -> Any:
        m = _switch_model()
        m.add_derived("ratio", fn=lambda a, b: a / b, args=["k_in", "k_out"])
        return m

    [(name, c)] = _switch_data(make()).items()
    data = cast("pd.DataFrame", c.data).assign(ratio=2.0)
    conditions = {name: fit.Condition(data, scenario=c.scenario)}
    for minimizer in (NATIVE, SCIPY):
        got = _fit(conditions, minimizer, start=SWITCH_START, model=make())
        assert _max_rel(got, SWITCH_TRUE) < 1e-5


def test_moving_condition_whose_sensitivities_run_in_python_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A step sets s_in, which an initial assignment reads: Python's carrier, once warned."""
    from mxlpy import InitialAssignment, fns  # noqa: PLC0415

    spy = _Spy(monkeypatch)
    m = _switch_model()
    m.add_parameter("s_twice", InitialAssignment(fn=fns.twice, args=["s_in"]))
    with caplog.at_level(logging.WARNING):
        got = _fit(_switch_data(_switch_model()), NATIVE, start=SWITCH_START, model=m)
    [tree] = spy.fits
    assert [p.native for p in tree.hosts] == [True]
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1
    assert "Scenario 'switch' of a fit's moving condition runs" in warned[0]
    assert _max_rel(got, SWITCH_TRUE) < 1e-6


def _above_one(x: float) -> float:
    return x - 1.0


def _uncompilable(x: float) -> float:
    return float(np.linalg.norm([x, 1.0])) - 2.0


def test_hosts_of_models_with_events_keep_their_runner() -> None:
    """Events Native can't compile: the runner isn't replaced by the tree's Native."""

    def moved(part: Any) -> bool:
        return _native._on_native(part, tree_backend, 0, 1e-8, 1e-8) is not part

    [tree_backend] = [b for b in ("llvm", "wasm") if problem(b) is None][:1]
    model = sc._model()
    settings = SimpleNamespace(runner=_runner(), model=model)
    part = SimpleNamespace(settings=settings, fn=SimpleNamespace(func=None))
    [x, *_] = model.get_variable_names()
    half = {x: Derived(fn=_above_one, args=[x])}
    model.add_event("compiles", _above_one, trigger_args=[x], assignments=half)
    assert not _native._uncompiled_events(cast("Any", part), tree_backend)
    model.add_event("doesn't", _uncompilable, trigger_args=[x], assignments=half)
    assert not moved(cast("Any", part))


def test_moving_condition_with_a_finite_difference_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner's finite differences: a Python host, not a native one."""
    spy = _Spy(monkeypatch)
    runner = KineticRunner(
        integrator=partial(Native, **RUNNER_TOL), derivatives="finite_difference"
    )
    monkeypatch.setattr(sys.modules[__name__], "_runner", lambda: runner)
    got = _switch_fit(_switch_conditions(), NATIVE, 0.9)
    [tree] = spy.fits
    assert [p.native for p in tree.hosts] == [False]
    assert _max_rel(got, SWITCH_TRUE) < 1e-5


_NEEDS = {
    "llvm": "needs the llvm backend (mxlpy[native])",
    "wasm": "needs the wasm backend (wasmtime and solvers.wasm)",
}


@pytest.fixture(
    params=[
        pytest.param(b, marks=pytest.mark.skipif(problem(b) is not None, reason=why))
        for b, why in _NEEDS.items()
    ]
)
def backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Native's "auto" picks this backend."""
    from mxlpy.integrators import int_native  # noqa: PLC0415

    monkeypatch.setattr(int_native, "_pick_backend", lambda: request.param)
    return cast(str, request.param)


def test_host_experiments_on_both_backends(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host function is a ctypes callback (llvm) or a wasm table entry."""
    spy = _Spy(monkeypatch)
    conditions = _conditions(
        [("light", sc.TIMES), ("moving", [0.5, 1.0, 2.0, 3.0])], **_moving()
    )
    got = _fit(conditions, NATIVE)
    [tree] = spy.fits
    assert tree.backend == backend
    assert len(tree.hosts) == 1
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6
    if backend == "wasm":
        # one table entry per runtime, reused by the next fit and released
        slots = list(native_tree._SLOTS.values())
        assert len(slots) == 1
        assert slots[0].host is None
        index = slots[0].index
        _fit(conditions, NATIVE)
        assert [s.index for s in native_tree._SLOTS.values()] == [index]


def test_conditions_with_their_own_parameters_get_their_own_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different fixed k_out: the dark prefix can't be shared."""
    spy = _Spy(monkeypatch)
    light = sc._scenarios()["light"]
    conditions = {
        f"k_out={v}": fit.Condition(
            sc._values(light, sc.TIMES, k_out=v),
            parameters={"k_out": v},
            scenario=light,
        )
        for v in (0.5, 0.8)
    }
    got = _fit(conditions, NATIVE, start={"k_in": 2.0})
    [tree] = spy.fits
    assert tree.hosts == []
    assert sum(p < 0 for p in tree.wire.parent) == 2
    assert abs(got["k_in"] - 1.0) < 1e-6


def test_condition_specific_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """`local`: one condition's k_out is the fitted k_out_mut."""
    spy = _Spy(monkeypatch)
    light = sc._scenarios()["light"]
    conditions = {
        "wt": fit.Condition(sc._values(light, sc.TIMES), scenario=light),
        "mut": fit.Condition(
            sc._values(light, sc.TIMES, k_out=0.8),
            local={"k_out": "k_out_mut"},
            scenario=light,
        ),
    }
    start = START | {"k_out_mut": 0.6}
    got = _fit(conditions, NATIVE, start=start)
    [tree] = spy.fits
    assert tree.hosts == []
    want = {"k_in": 1.0, "k_out": 0.5, "k_out_mut": 0.8}
    for k, v in want.items():
        assert abs(got[k] - v) / v < 1e-6


def test_derived_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _Spy(monkeypatch)
    scenarios = sc._scenarios()
    m = sc._model()

    res = ac.simulate(
        m, scenarios["steps"], np.array([0.5, 1, 2, 3]), default_runner(m)
    )
    data = res.unwrap_or_err().get_combined()[["x", "v_xy"]]
    got = _fit({"steps": fit.Condition(data, scenario=scenarios["steps"])}, NATIVE)
    [tree] = spy.fits
    assert tree.handles[0].derived == ["v_xy"]
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6


def test_steady_state_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Series data of steady-state scenarios: one emitted row each."""
    spy = _Spy(monkeypatch)
    scenarios = sc._scenarios(
        **{
            f"ss{v}": {
                "from": "dark",
                "parameters": {"s_in": v},
                "simulate": {"kind": "steadyState"},
            }
            for v in (3.0, 0.5)
        }
    )
    m = sc._model()
    conditions = {}
    for name in ("ss3.0", "ss0.5"):
        res = ac.simulate(m, scenarios[name], None, default_runner(m)).unwrap_or_err()
        row = res.get_variables().iloc[-1][["x", "y"]]
        conditions[name] = fit.Condition(row, scenario=scenarios[name])
    got = _fit(conditions, NATIVE)
    [tree] = spy.fits
    assert tree.hosts == []
    assert tree.obs_n.count(1) == 2
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6


def test_start_failure_is_a_fit_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        msg = "the model can't be simulated at the start values (light)"
        raise _native._StartFailed(msg)

    monkeypatch.setattr(_native, "_run_tree", failing)
    conditions = _conditions([("light", sc.TIMES), ("steps", [0.5, 1, 2, 3])])
    assert _fit(conditions, NATIVE, allow_failure=True) is None


def test_host_reasons(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A condition without a scenario is a host experiment of the tree fit."""
    spy = _Spy(monkeypatch)
    scenarios = sc._scenarios()
    plain = (
        Simulator(sc._model())
        .simulate_time_course(sc.TIMES)
        .get_result()
        .unwrap_or_err()
        .get_variables()[["x", "y"]]
    )
    conditions = {
        "light": fit.Condition(
            sc._values(scenarios["light"], sc.TIMES),
            scenario=scenarios["light"],
        ),
        "plain": fit.Condition(plain),
    }
    with caplog.at_level(logging.INFO, logger="mxlpy.fit._native_tree"):
        got = _fit(conditions, NATIVE)
    [tree] = spy.fits
    assert [p.reason for p in tree.hosts] == ["it isn't an analysis scenario"]
    assert (
        "Fit condition plain is evaluated in Python: it isn't an analysis scenario"
        in caplog.text
    )
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"postprocess_fn": lambda df: df}, "a postprocess_fn can't be compiled"),
        ({"start": START | {"x": 0.1}}, "initial values are fitted"),
    ],
)
def test_host_reason_per_setting(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], reason: str
) -> None:
    """Every part has the reason: no condition runs in C, the fit is scipy's."""
    calls: list[Any] = []
    build = native_tree.build

    def spy(*args: Any, **kw: Any) -> Any:
        try:
            return build(*args, **kw)
        except Exception as e:
            calls.append(e)
            raise

    monkeypatch.setattr(native_tree, "build", spy)
    conditions = _conditions([("light", sc.TIMES), ("steps", [0.5, 1, 2, 3])])
    _fit(conditions, NATIVE, allow_failure=True, **kwargs)
    [e] = calls
    assert reason in str(e)


def test_relative_noise_is_a_host_experiment_with_two_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-constant noise: two residual rows per data point on the host."""
    spy = _Spy(monkeypatch)
    scenarios = sc._scenarios()
    conditions = {
        "light": fit.Condition(
            sc._values(scenarios["light"], sc.TIMES), scenario=scenarios["light"]
        ),
        "steps": fit.Condition(
            sc._values(scenarios["steps"], [0.5, 1, 2, 3]),
            scenario=scenarios["steps"],
            noise=fit.Noise(absolute=0.01, relative=0.05),
        ),
    }
    loss = fit.GaussianNll(0.01)
    got = _fit(conditions, NATIVE, loss_fn=loss)
    [tree] = spy.fits
    [host] = tree.hosts
    assert host.rows == 4 * 2 * 2  # 4 times x 2 columns, two blocks each
    want = _fit(conditions, SCIPY, loss_fn=loss)
    for k in sc.TRUE:
        assert abs(got[k] - want[k]) / abs(want[k]) < 1e-5


def test_initial_assignments_are_host_experiments(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every condition on such a model is: the fit falls back to scipy."""
    from mxlpy import InitialAssignment, fns  # noqa: PLC0415

    calls: list[Exception] = []
    build = native_tree.build

    def spy(*args: Any, **kw: Any) -> Any:
        try:
            return build(*args, **kw)
        except Exception as e:
            calls.append(e)
            raise

    monkeypatch.setattr(native_tree, "build", spy)
    m = sc._model()
    m.add_parameter("s_twice", InitialAssignment(fn=fns.twice, args=["s_in"]))
    conditions = _conditions([("light", sc.TIMES), ("steps", [0.5, 1, 2, 3])])
    with caplog.at_level(logging.WARNING):
        got = _fit(conditions, NATIVE, model=m)
    [e] = calls
    assert "the model has initial assignments" in str(e)
    assert "scipy" in caplog.text
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6


# Edits in a `from` prefix: SWITCHes in the compiled tree (#299) ##############

DROP_K_OUT = {"parameterToAssignment": "k_out", "to": {"type": "Num", "value": 0.5}}


def _staged(*edits: list[dict[str, Any]]) -> dict[str, Any]:
    """A prefix of stages (the first without edits, then one per `edits`), and a condition."""
    stages = [{"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0]}}]
    stages += [
        {"edits": e, "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}}
        for e in edits
    ]
    return {
        "staged": {"from": "dark", "stages": stages},
        "after": {
            "from": "staged",
            "parameters": {"s_in": 2.0},
            "simulate": {"kind": "timeCourse", "tEval": [0.0, 0.5, 1.0, 2.0]},
        },
    }


@pytest.mark.parametrize(
    "edits",
    [[{"removeReaction": "v_y"}], [DROP_K_OUT]],
    ids=["remove_reaction", "drop_fitted"],
)
def test_prefix_edits_are_switches_of_the_compiled_tree(
    monkeypatch: pytest.MonkeyPatch, edits: list[dict[str, Any]]
) -> None:
    """A stage edit of a prefix is a SWITCH; dropping a fitted parameter: aug_general."""
    spy = _Spy(monkeypatch)
    conditions = _conditions(
        [("light", sc.TIMES), ("after", [3.0, 3.5, 4.0, 5.0])], **_staged(edits)
    )
    got = _fit(conditions, NATIVE)
    [tree] = spy.fits
    assert tree.hosts == []
    assert OT_SWITCH in tree.wire.op_code
    assert len(tree.handles) == 2
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6
    want = _fit(conditions, SCIPY)
    for k in sc.TRUE:
        assert abs(got[k] - want[k]) / abs(want[k]) < 1e-5


def _c_and_python_rows(
    args: tuple[Any, ...], kwargs: dict[str, Any], theta: dict[str, float]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per part (C, Python) rows at θ: the residual, then its derivatives.

    `args` / `kwargs` are `_run_tree`'s. C: a fit started at θ. Python: what
    would run each condition as a host experiment.
    """
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    tree, residual, parts = args
    names, n_t, n_theta = tree.theta, len(tree.targets), len(tree.theta)
    start = [theta[k] for k in names]
    settings = (tree.backend, kwargs["solver"], kwargs["rtol"], kwargs["atol"])
    adapter = _native._adapter(tree.backend)
    m = n_t * sum(tree.obs_n)
    pred, jac = np.zeros(m), np.zeros(m * n_theta)
    with _LOCK:
        handles = native_tree.register(tree, adapter.call)
        try:
            empty = [("i", 0), *[("ints", [])] * 2, *[("doubles", [])] * 4]
            assert adapter.set_priors(empty) == 0
            init = native_tree.init_args(
                tree,
                handles,
                start,
                [0] * n_theta,
                solver=settings[1],
                rtol=settings[2],
                atol=settings[3],
            )
            assert int(adapter.call("mxn_fit_init_tree", init)) == 0
            adapter.call("mxn_fit_predictions", [("out", pred)])
            adapter.call("mxn_fit_jacobian", [("out", jac)])
        finally:
            adapter.free()
            for h in handles:
                adapter.call("mxn_model_remove", [("i", h)])
    jac = jac.reshape(n_theta, m)
    evaluate = _native._host_rows(
        residual,
        parts,
        [native_tree.HostPart(i, 0, "") for i in range(len(parts))],
        settings,
    )
    out = []
    offset = 0
    for n, data in zip(tree.obs_n, tree.node_data, strict=True):
        if data is not None:
            part, values = data
            own = [t for t in range(n_t) if tree.targets[t][0] == part]
            # (time, target), as Python's rows
            at = np.array(
                [[n_t * offset + t * n + r for t in own] for r in range(n)]
            ).ravel()
            scale = np.tile([tree.target_scale[t] for t in own], n)
            res = (pred[at] - np.asarray(values, dtype=float).ravel()) / scale
            c = np.column_stack([res, jac[:, at].T])
            want, want_jac = evaluate(part, theta, True)  # noqa: FBT003
            out.append((c, np.column_stack([want, want_jac])))
        offset += n
    return out


def _added_back(how: str) -> tuple[dict[str, fit.Condition], dict[str, float]]:
    """Conditions whose prefix drops k_out and has it again, and θ_true."""
    scenarios = sc._scenarios(**_staged([DROP_K_OUT], []))
    light, after = scenarios["light"], scenarios["after"]
    times = [4.0, 4.5, 5.0, 6.0]
    conditions = {"light": fit.Condition(sc._values(light, sc.TIMES), scenario=light)}
    truth = dict(sc.TRUE)
    if how == "fitted":
        second = fit.Condition(sc._values(after, times), scenario=after)
    else:
        values = sc._values(after, times, k_out=0.8)
        if how == "parameters":
            # its own k_out: no θ feeds it, also when it comes back
            second = fit.Condition(values, parameters={"k_out": 0.8}, scenario=after)
        else:
            second = fit.Condition(values, local={"k_out": "k_mut"}, scenario=after)
            truth["k_mut"] = 0.8
    return conditions | {"after": second}, truth


@pytest.mark.parametrize("how", ["fitted", "parameters", "local"])
def test_prefix_edit_adding_back_a_fitted_parameter(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """θ feeds the name where the structure has it again (no host experiment)."""
    runs: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    original = _native._run_tree

    def spy(*args: Any, **kwargs: Any) -> Any:
        runs.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(_native, "_run_tree", spy)
    conditions, truth = _added_back(how)
    start = {k: v * 1.6 for k, v in truth.items()}
    got = _fit(conditions, NATIVE, start=start)
    [(args, kwargs)] = runs
    assert args[0].hosts == []
    assert OT_SWITCH in args[0].wire.op_code
    want = _fit(conditions, SCIPY, start=start)
    for k, v in truth.items():
        assert abs(got[k] - v) / v < 1e-6
        assert abs(got[k] - want[k]) / abs(want[k]) < 1e-5
    # away from the start, whose values the wire holds
    for factor in (0.6, 1.0, 1.3):
        theta = {k: v * factor for k, v in truth.items()}
        rows = _c_and_python_rows(args, kwargs, theta)
        assert len(rows) == 2
        scale = max(float(np.abs(python).max()) for _, python in rows)
        for c, python in rows:
            # max |C - Python| / max |Python| over residuals and derivatives
            assert float(np.abs(c - python).max()) / scale <= 1e-6


def test_data_of_a_target_the_run_lacks_is_a_host_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C refuses data of a target no row's model has (fit_tree.c): Python decides."""
    trees: list[Any] = []

    def capture(fit_: Any, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        trees.append(fit_)
        msg = "captured"
        raise _native._StartFailed(msg)

    monkeypatch.setattr(_native, "_run_tree", capture)
    scenarios = sc._scenarios(**_staged([{"clampVariable": "x", "to": 1.0}]))
    import pandas as pd  # noqa: PLC0415

    data = pd.DataFrame({"x": [1.0, 1.0], "y": [0.5, 0.6]}, index=[3.5, 4.0])
    conditions = {
        "light": fit.Condition(
            sc._values(scenarios["light"], sc.TIMES), scenario=scenarios["light"]
        ),
        "after": fit.Condition(data, scenario=scenarios["after"]),
    }
    assert _fit(conditions, NATIVE, allow_failure=True) is None
    [tree] = trees
    assert [p.reason for p in tree.hosts] == ["the run's model has no 'x'"]


@pytest.mark.parametrize("backend", ["llvm", "wasm"])
def test_keyboard_interrupt_in_a_host_condition_stops_the_fit(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host callback can't raise into C: it records the interrupt, the cancel
    hook stops the compiled loop, and the fit re-raises it."""
    from mxlpy.integrators._native.backends import problem as backend_problem  # noqa: PLC0415

    if backend_problem(backend) is not None:
        pytest.skip(f"no {backend} backend")
    calls = [0]
    original = _native._host_rows

    def host_rows(*args: Any, **kwargs: Any) -> Any:
        evaluate = original(*args, **kwargs)

        def stub(part: int, updates: dict[str, float], want_jac: bool) -> Any:  # noqa: FBT001
            calls[0] += 1
            if calls[0] == 3:
                raise KeyboardInterrupt
            return evaluate(part, updates, want_jac)

        return stub

    monkeypatch.setattr(_native, "_host_rows", host_rows)
    monkeypatch.setattr(
        sys.modules[__name__], "_runner",
        lambda: KineticRunner(integrator=partial(Native, backend=backend, **RUNNER_TOL)),
    )  # fmt: skip
    conditions = _switch_conditions()
    del conditions["light"]
    with pytest.raises(KeyboardInterrupt):
        _switch_fit(conditions, NATIVE, 0.9)
    assert calls[0] == 3
    assert not native_tree.interrupted()
