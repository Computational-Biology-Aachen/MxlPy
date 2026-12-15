# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Scenario fit conditions in the compiled loop: op-tree fits (#296).

Conditions with `from` chains run as one op-tree fit in C (`mxn_fit_init_tree`,
each shared prefix once per evaluation); a condition the executor can't run
is a host experiment of the same session, its residuals from the Python
executor. Both reach the optimum the scipy backend finds.
"""

from __future__ import annotations

import logging
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from mxlpy import Simulator, fit
from mxlpy.analysis import _conditions as ac
from mxlpy.fit import _native
from mxlpy.fit import _native_tree as native_tree
from mxlpy.fit._problem import setup_problem
from mxlpy.integrators import Native
from mxlpy.integrators._native.backends import problem
from mxlpy.runners import KineticRunner, default_runner

if TYPE_CHECKING:
    import pandas as pd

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


def test_moving_switch_time_is_a_host_experiment(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    spy = _Spy(monkeypatch)
    conditions = _conditions(
        [("light", sc.TIMES), ("moving", [0.5, 1.0, 1.5, 2.0])], **_moving()
    )
    with caplog.at_level(logging.INFO, logger="mxlpy.fit._native_tree"):
        got = _fit(conditions, NATIVE)
    [tree] = spy.fits
    assert [p.reason for p in tree.hosts] == [
        "a step duration is an expression (moving switch times)"
    ]
    assert "Fit condition moving is evaluated in Python" in caplog.text
    want = _fit(conditions, SCIPY)
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6
        assert abs(got[k] - want[k]) / v < 1e-6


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


def test_only_host_conditions_fall_back_to_scipy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        got = _fit(_conditions([("moving", [0.5, 1.0])], **_moving()), NATIVE)
    assert "no condition runs in the compiled tree" in caplog.text
    assert np.isfinite(list(got.values())).all()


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
    assert native_tree.nt.OT_SWITCH in tree.wire.op_code
    assert len(tree.handles) == 2
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6
    want = _fit(conditions, SCIPY)
    for k in sc.TRUE:
        assert abs(got[k] - want[k]) / abs(want[k]) < 1e-5


def test_prefix_edit_adding_back_a_fitted_parameter_is_a_host_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its default would be θ's start in C (θ goes into the roots only): Python runs it."""
    spy = _Spy(monkeypatch)
    conditions = _conditions(
        [("light", sc.TIMES), ("after", [4.0, 4.5, 5.0, 6.0])],
        **_staged([DROP_K_OUT], []),
    )
    got = _fit(conditions, NATIVE)
    [tree] = spy.fits
    assert [p.reason for p in tree.hosts] == [
        "an edit adds back the fitted parameters ['k_out']"
    ]
    want = _fit(conditions, SCIPY)
    for k, v in sc.TRUE.items():
        assert abs(got[k] - v) / v < 1e-6
        assert abs(got[k] - want[k]) / abs(want[k]) < 1e-5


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
