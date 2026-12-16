# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Differentiable switch times: expression step durations (#288 Phase 3b, #294)."""

from __future__ import annotations

import functools
import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import Model, adjoint_sensitivities, analysis
from mxlpy.analysis import _conditions
from mxlpy.analysis._switch_times import bind_durations, duration_values, moves
from mxlpy.integrators import Native, Scipy
from mxlpy.runners import KineticRunner

T1 = {"type": "Name", "value": "param.t1"}
# 2 t1: a duration reading the switch parameter with a factor
TWICE_T1 = {"type": "Mul", "children": [{"type": "Num", "value": 2}, T1]}
WRT = ["k_in", "k_out", "t1"]
SCIPY = functools.partial(Scipy, rtol=1e-11, atol=1e-12)
NATIVE = functools.partial(Native, rtol=1e-11, atol=1e-12)


def _model() -> Model:
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "s_in": 1.0, "t1": 1.2})
    m.add_variables({"x": 0.5, "y": 0.0})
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


def _scenarios() -> dict[str, analysis.Scenario]:
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "dark": {"pre": [{"kind": "steadyState"}]},
                        "steps": {
                            "from": "dark",
                            "simulate": {
                                "kind": "protocol",
                                "tEval": [0.5, 1.0, 2.0, 3.0],
                                "steps": [
                                    {"duration": 1, "set": {"s_in": 2.0}},
                                    {"duration": 2, "set": {"s_in": 0.5}},
                                ],
                            },
                        },
                        "lead": {
                            "from": "dark",
                            "simulate": {
                                "kind": "protocol",
                                "steps": [
                                    {"duration": 1, "set": {"s_in": 2.0}},
                                    {"duration": 1, "set": {"s_in": 0.2}},
                                ],
                            },
                        },
                        "after": {
                            "from": "lead",
                            "parameters": {"s_in": 1.0},
                            "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]},
                        },
                        "primed": {
                            "pre": [
                                {
                                    "kind": "protocol",
                                    "steps": [{"duration": 1, "set": {"s_in": 3.0}}],
                                }
                            ],
                            "simulate": {"kind": "timeCourse", "tEval": [0.5, 1.5]},
                        },
                    },
                }
            ],
        }
    )
    sc = dict(a.scenarios)
    # analysis files take numbers only; Python-built scenarios take expressions
    _set_durations(sc["steps"], [T1, 2])
    _set_durations(sc["lead"], [T1, TWICE_T1])
    pre = dict(sc["primed"].pre[0])
    pre["steps"] = [{**pre["steps"][0], "duration": T1}]
    object.__setattr__(sc["primed"], "pre", (pre,))
    return sc


def _set_durations(s: analysis.Scenario, durations: list[Any]) -> None:
    sim = dict(s.simulate or {})
    sim["steps"] = [
        {**step, "duration": d} for step, d in zip(sim["steps"], durations, strict=True)
    ]
    object.__setattr__(s, "simulate", sim)


CASES = {
    # a moving switch inside a protocol, observations fixed
    "steps": ({"steps"}, {"steps": [0.5, 1.0, 2.0, 3.0]}),
    # a moving prefix end shifts its continuation's clock (output 3 t1 + ...)
    "offset": ({"after"}, {"after": [3.7, 4.0, 4.5]}),
    # a `pre` run's duration only changes the state it hands on
    "pre": ({"primed"}, {"primed": [0.5, 1.5]}),
}


def _pullbacks(case: str, integrator: Any, method: str) -> tuple[Any, Any]:
    names, times = CASES[case]
    sc = _scenarios()
    chosen = {n: sc[n] for n in names}
    kwargs: dict[str, Any] = {"columns": ["x", "y"], "integrator": integrator}
    pb = adjoint_sensitivities.scenario_pullback(
        _model(),
        chosen,
        times,
        WRT,
        method=method,  # type: ignore[arg-type]
        **kwargs,
    ).unwrap_or_err()
    fd = adjoint_sensitivities.scenario_pullback(
        _model(),
        chosen,
        times,
        WRT,
        method="finite_difference",
        displacement=1e-5,
        **kwargs,
    ).unwrap_or_err()
    return pb, fd


def _cotangents(simulated: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    return {
        k: pd.DataFrame(rng.normal(size=v.shape), index=v.index, columns=v.columns)
        for k, v in simulated.items()
    }


def _at(df: Any, times: np.ndarray) -> np.ndarray:
    """The rows at the output `times` (results contain step ends as well)."""
    rows = [int(np.argmin(np.abs(df.index.to_numpy(dtype=float) - t))) for t in times]
    return df.iloc[rows].to_numpy(dtype=float)


def _rel(a: pd.Series, b: pd.Series) -> float:
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize(
    ("integrator", "method", "tol"),
    [
        (SCIPY, "adjoint", 1e-6),
        (SCIPY, "forward", 1e-6),
        (NATIVE, "discrete_adjoint", 1e-4),
    ],
    ids=["scipy-continuous", "scipy-forward", "native-discrete"],
)
def test_switch_time_gradient_matches_finite_differences(
    case: str, integrator: Any, method: str, tol: float
) -> None:
    pb, fd = _pullbacks(case, integrator, method)
    cot = _cotangents(pb.simulated)
    grad = pb(cot).unwrap_or_err().gradient
    ref = fd(cot).unwrap_or_err().gradient
    assert abs(ref["t1"]) > 1e-3 * ref.abs().max()
    # max |g - fd| / max |fd| over k_in, k_out, t1
    assert _rel(grad, ref) < tol, (grad, ref)


@pytest.mark.parametrize("case", sorted(CASES))
def test_forward_sensitivities_of_switch_times(case: str) -> None:
    names, times = CASES[case]
    [name] = names
    sc = _scenarios()[name]
    t = np.asarray(times[name])
    model = _model()
    runner = KineticRunner(integrator=SCIPY)  # type: ignore[arg-type]
    sens = _conditions.sensitivities(model, sc, t, WRT, runner).unwrap_or_err()

    def values(**p: float) -> np.ndarray:
        m = _model()
        m.update_parameters(p)
        res = _conditions.simulate(m, sc, t, runner).unwrap_or_err()
        return _at(res.get_variables()[["x", "y"]], t)

    base = model.get_parameter_values()
    for k in WRT:
        h = 1e-5 * base[k]
        fd = (values(**{k: base[k] + h}) - values(**{k: base[k] - h})) / (2 * h)
        got = _at(sens.derivatives[k][["x", "y"]], t)
        # max |S - fd| / max |fd|
        assert float(np.abs(got - fd).max() / np.abs(fd).max()) < 1e-5, k


def _forward(case: str, monkeypatch: pytest.MonkeyPatch, *, c: bool) -> Any:
    """Forward sensitivities of `case` with Native; `c`: every node in C, else Python."""
    from mxlpy.analysis import _native_tree  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import NativeUnsupported  # noqa: PLC0415

    names, times = CASES[case]
    [name] = names
    ran: list[str] = []
    original = _native_tree.run_forward

    def spy(executor: Any, node: Any, cp: Any) -> Any:
        if not c:
            msg = "the Python reference"
            raise NativeUnsupported(msg)
        end = original(executor, node, cp)
        ran.append(node.scenario.name)
        return end

    monkeypatch.setattr(_native_tree, "run_forward", spy)
    runner = KineticRunner(integrator=NATIVE)  # type: ignore[arg-type]
    sens = _conditions.sensitivities(
        _model(), _scenarios()[name], np.asarray(times[name]), WRT, runner
    ).unwrap_or_err()
    if c:
        assert name in ran
    return sens


@pytest.mark.parametrize("case", sorted(CASES))
def test_forward_switch_times_in_c_equal_python(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C's op_tau rows (MxlPy #302) shift S as `ForwardCarrier` does."""
    c = _forward(case, monkeypatch, c=True)
    py = _forward(case, monkeypatch, c=False)
    for k in WRT:
        a = c.derivatives[k][["x", "y"]].to_numpy(dtype=float)
        b = py.derivatives[k][["x", "y"]].to_numpy(dtype=float)
        # max |S_C - S_Python| / max |S_Python|
        assert float(np.abs(a - b).max() / np.abs(b).max()) < 1e-7, k


@pytest.mark.parametrize("case", sorted(CASES))
def test_c_tree_adjoint_of_switch_times_equals_the_per_op_path(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The taped C tree with op_tau rows and the per-op discrete adjoint agree."""
    from mxlpy.adjoint_sensitivities import _tree  # noqa: PLC0415

    c, _ = _pullbacks(case, NATIVE, "discrete_adjoint")
    assert c._native is not None
    with monkeypatch.context() as mp:
        mp.setattr(_tree, "_native_pullback", lambda *_, **__: None)
        py, _ = _pullbacks(case, NATIVE, "discrete_adjoint")
    assert py._native is None
    cot = _cotangents(c.simulated)
    got, want = c(cot).unwrap_or_err(), py(cot).unwrap_or_err()
    # max |g_C - g_per-op| / max |g_per-op| over k_in, k_out, t1
    assert _rel(got.gradient, want.gradient) < 1e-7


def test_bind_durations_keeps_scenarios_without_expressions() -> None:
    sc = _scenarios()
    bound = bind_durations(sc, _model())
    assert bound["dark"] is sc["dark"]
    assert bound["steps"] is not sc["steps"]
    assert bound["after"].from_ is bound["lead"]
    step = (bound["steps"].simulate or {})["steps"][0]
    assert step["duration"] == pytest.approx(1.2)
    assert step["durationExpr"] == T1
    # binding again re-evaluates the expression
    m = _model()
    m.update_parameter("t1", 0.7)
    again = bind_durations(bound, m)
    assert (again["steps"].simulate or {})["steps"][0]["duration"] == pytest.approx(0.7)
    assert moves(sc["after"])
    assert not moves(sc["dark"])


def test_negative_durations_are_rejected() -> None:
    from mxlpy.analysis._model import Ids  # noqa: PLC0415

    model = _model()
    with pytest.raises(ValueError, match="finite and >= 0"):
        duration_values([T1, -1.0], {"t1": 1.0}, {}, Ids.of(model))


@pytest.mark.parametrize("derivatives", ["forward", "adjoint"])
def test_fitting_a_switch_time(derivatives: str) -> None:
    """A fitted name read by a step duration: loss gradients through the jump terms."""
    from mxlpy import fit  # noqa: PLC0415
    from mxlpy.fit._gradient import GradientResidual  # noqa: PLC0415
    from mxlpy.fit.abstract import _Settings  # noqa: PLC0415
    from mxlpy.fit.residuals import scenario_residual  # noqa: PLC0415

    sc = _scenarios()["steps"]
    times = np.array([0.5, 1.0, 2.0, 3.0])
    runner = KineticRunner(integrator=SCIPY, derivatives=derivatives)  # type: ignore[arg-type]
    truth = _conditions.simulate(_model(), sc, times, runner).unwrap_or_err()
    data = pd.DataFrame(_at(truth.get_variables()[["x", "y"]], times), index=times)
    data.columns = ["x", "y"]
    start = {"k_out": 0.6, "t1": 1.4}
    settings = _Settings(
        model=_model(),
        data=data,
        y0=None,
        p_names=list(start),
        v_names=[],
        runner=runner,  # type: ignore[arg-type]
        loss_fn=fit.mean_squared,
        standard_scale=False,
        scenario=sc,
    )
    residual = GradientResidual(scenario_residual, settings)
    grad = residual.gradient(start)
    fd = []
    for k, v in start.items():
        h = 1e-5 * v
        fd.append(
            (residual(start | {k: v + h}) - residual(start | {k: v - h})) / (2 * h)
        )
    ref = np.array(fd)
    # max |g - fd| / max |fd|
    assert float(np.abs(grad - ref).max() / np.abs(ref).max()) < 1e-5, (grad, ref)


@pytest.mark.parametrize("order", [["lead", "other"], ["other", "lead"]])
def test_a_siblings_moving_end_doesnt_shift_a_branch(order: list[str]) -> None:
    """The output offset of `lead`'s moving end applies to its children only."""
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "base": {
                            "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}
                        },
                        "lead": {
                            "from": "base",
                            "simulate": {
                                "kind": "protocol",
                                "steps": [{"duration": 1, "set": {"s_in": 2.0}}],
                            },
                        },
                        "other": {
                            "from": "base",
                            "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]},
                        },
                    },
                }
            ],
        }
    )
    sc = dict(a.scenarios)
    _set_durations(sc["lead"], [T1])
    chosen = {k: sc[k] for k in order}
    times = {"other": [1.5, 2.0]}
    grads = {}
    for method in ("continuous_adjoint", "finite_difference"):
        pb = adjoint_sensitivities.scenario_pullback(
            _model(),
            chosen,
            times,
            WRT,
            columns=["x", "y"],
            integrator=SCIPY,
            method=method,
        ).unwrap_or_err()
        w = pb.simulated["other"] * 0 + 1.0
        grads[method] = pb({"other": w}).unwrap_or_err().gradient
    # max |g - fd| / max |fd|; t1 doesn't reach `other`
    assert _rel(grads["continuous_adjoint"], grads["finite_difference"]) < 1e-5
    assert abs(grads["continuous_adjoint"]["t1"]) < 1e-8


def test_forward_sensitivities_after_a_pre_set_expression() -> None:
    """A `pre` run's parameter sets (and their chain rows) end with it."""
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "c": {
                            "pre": [
                                {
                                    "kind": "timeCourse",
                                    "tEval": [0.0, 1.0],
                                    "set": {
                                        "s_in": {
                                            "type": "Mul",
                                            "children": [
                                                {"type": "Num", "value": 2},
                                                {"type": "Name", "value": "param.k_in"},
                                            ],
                                        }
                                    },
                                }
                            ],
                            "simulate": {"kind": "timeCourse", "tEval": [0.5, 1.5]},
                        }
                    },
                }
            ],
        }
    )
    sc = a.scenarios["c"]
    t = np.array([0.5, 1.5])
    runner = KineticRunner(integrator=SCIPY)
    wrt = ["k_in", "k_out"]
    sens = _conditions.sensitivities(_model(), sc, t, wrt, runner).unwrap_or_err()

    def values(k: str, v: float) -> np.ndarray:
        m = _model()
        m.update_parameter(k, v)
        sim = _conditions.simulate(m, sc, t, runner).unwrap_or_err()
        return _at(sim.get_variables()[["x", "y"]], t)

    base = _model().get_parameter_values()
    for k in wrt:
        h = 1e-5 * base[k]
        fd = (values(k, base[k] + h) - values(k, base[k] - h)) / (2 * h)
        s = _at(sens.derivatives[k][["x", "y"]], t)
        # max |S - fd| / max |fd|
        assert np.max(np.abs(s - fd)) / np.max(np.abs(fd)) < 1e-5


def test_durations_reading_a_set_parameter_are_rejected() -> None:
    """Durations read the model's values, not those its scenario sets."""
    sc = _scenarios()
    s = sc["steps"]
    _set_durations(s, [T1, 2.0])
    object.__setattr__(s, "parameters", {"t1": TWICE_T1})
    with pytest.raises(ValueError, match=r"step durations read \['t1'\]"):
        bind_durations({"steps": s}, _model())


# Models that read time (#307) #################################################
#
# Every run restarts the model's time at 0, so a moving run end shifts the later
# runs' rows on the output clock, not their states. The drive decays: the `pre`
# steady state needs it.


def _wave(t: float) -> float:
    return math.sin(2 * t) * math.exp(-0.3 * t)


def _with_wave(x: float, w: float) -> float:
    return w * (1 + x)


def _inflow_at(k: float, s: float, w: float) -> float:
    return k * s * (1 + 0.8 * w)


def _saturated(k: float, x: float) -> float:
    return k * x / (1 + 0.2 * x)


def _loss_of(y: float) -> float:
    return 0.3 * y


# a reset timer: its slope is 1 almost everywhere
def _timer(t: float, w: float) -> float:
    return (t if t < 0.8 else t - 0.8) + w


TIMED = ["x", "y", "wave", "through", "timer", "v_in", "v_xy"]


def _timed_model() -> Model:
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "s_in": 1.0, "t1": 1.2})
    m.add_variables({"x": 0.5, "y": 0.0})
    m.add_derived("wave", _wave, args=["time"])
    # reads time only through another derived value
    m.add_derived("through", _with_wave, args=["x", "wave"])
    m.add_derived("timer", _timer, args=["time", "wave"])
    m.add_reaction(
        "v_in", _inflow_at, args=["k_in", "s_in", "wave"], stoichiometry={"x": 1}
    )
    m.add_reaction(
        "v_xy", _saturated, args=["k_out", "x"], stoichiometry={"x": -1, "y": 1}
    )
    m.add_reaction("v_y", _loss_of, args=["y"], stoichiometry={"y": -1})
    return m


def _timed_scenarios() -> dict[str, analysis.Scenario]:
    """`_scenarios` and a chain of stages, the first two ending at t1 and 3 t1."""
    sc = _scenarios()

    def until(duration: Any) -> dict[str, Any]:
        step = {"duration": duration, "set": {"s_in": 2.0}}
        return {"simulate": {"kind": "protocol", "steps": [step]}}

    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "staged": {
                            "stages": [
                                until(T1),
                                until(TWICE_T1),
                                {
                                    "simulate": {
                                        "kind": "timeCourse",
                                        "tEval": [0.0, 2.0],
                                    }
                                },
                            ]
                        }
                    },
                }
            ],
        }
    )
    switched = replace(
        a.scenarios["staged"],
        name="switched",
        stages=(
            *a.scenarios["staged"].stages[:2],  # type: ignore[index]
            {
                "edits": [{"clampVariable": "y", "to": 0.2}],
                "simulate": {"kind": "timeCourse", "tEval": [0.0, 2.0]},
            },
        ),
    )
    return {**sc, **a.scenarios, "switched": switched}


# scenario, output times off every run boundary (f and time jump there) and off
# the timer's reset
# ("switched": the last stage clamps y, so its structure has other states and
# derived values)
TIMED_CASES = {
    "steps": [0.5, 1.0, 2.0, 2.9],
    "after": [3.7, 4.0, 4.5],
    "primed": [0.5, 1.5],
    "staged": [0.5, 1.5, 3.1, 4.0, 5.2],
    "switched": [0.5, 1.5, 3.1, 4.0, 5.2],
}


def _timed_fd(case: str, runner: Any) -> dict[str, np.ndarray]:
    """Central differences (h = 1e-4 relative) of every timed output."""
    sc = _timed_scenarios()[case]
    t = np.asarray(TIMED_CASES[case])

    def values(**p: float) -> np.ndarray:
        m = _timed_model()
        m.update_parameters(p)
        res = _conditions.simulate(m, sc, t, runner).unwrap_or_err()
        return _at(res.get_args(include_variables=True)[TIMED], t)

    base = _timed_model().get_parameter_values()
    out = {}
    for k in WRT:
        h = 1e-4 * base[k]
        d = (values(**{k: base[k] + h}) - values(**{k: base[k] - h})) / (2 * h)
        # (a clamped variable has no values)
        out[k] = np.nan_to_num(d)
    return out


@pytest.mark.parametrize("case", sorted(TIMED_CASES))
@pytest.mark.parametrize("path", ["scipy", "native-c", "native-python"])
def test_forward_sensitivities_of_a_time_reading_model(
    case: str, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mxlpy.analysis import _native_tree  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import NativeUnsupported  # noqa: PLC0415

    ran: list[str] = []
    original = _native_tree.run_forward

    def spy(executor: Any, node: Any, cp: Any) -> Any:
        if path == "native-python":
            msg = "the Python reference"
            raise NativeUnsupported(msg)
        end = original(executor, node, cp)
        ran.append(node.scenario.name)
        return end

    monkeypatch.setattr(_native_tree, "run_forward", spy)
    runner = KineticRunner(integrator=SCIPY if path == "scipy" else NATIVE)  # type: ignore[arg-type]
    t = np.asarray(TIMED_CASES[case])
    sens = _conditions.sensitivities(
        _timed_model(), _timed_scenarios()[case], t, WRT, runner
    ).unwrap_or_err()
    assert bool(ran) == (path == "native-c")
    fd = _timed_fd(case, KineticRunner(integrator=SCIPY))  # type: ignore[arg-type]
    for k in WRT:
        got = np.nan_to_num(_at(sens.derivatives[k][TIMED], t))
        for i, name in enumerate(TIMED):
            scale = np.abs(fd[k]).max()
            # max |S - fd| over the rows of an output / max |fd| of the parameter
            assert float(np.abs(got - fd[k])[:, i].max() / scale) < 1e-5, (k, name)


def _per_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the per-op Python adjoint (no taped C run)."""
    from mxlpy.adjoint_sensitivities import _tree  # noqa: PLC0415

    monkeypatch.setattr(_tree, "_native_pullback", lambda *_, **__: None)


@pytest.mark.parametrize(
    ("case", "in_c"),
    # per-op adjoints of protocol steps that read time fall back (`TimeDependent`)
    [
        ("after", True),
        ("primed", True),
        ("steps", True),
        ("staged", True),
        ("switched", True),
        ("primed", False),
    ],
)
def test_discrete_adjoint_of_a_time_reading_model(
    case: str,
    in_c: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not in_c:
        _per_op(monkeypatch)
    t = np.asarray(TIMED_CASES[case])
    pb = adjoint_sensitivities.scenario_pullback(
        _timed_model(),
        {case: _timed_scenarios()[case]},
        {case: t},
        WRT,
        method="discrete_adjoint",
        columns=TIMED,
        integrator=NATIVE,  # type: ignore[arg-type]
    ).unwrap_or_err()
    # not finite differences (`TimeDependent`)
    assert pb.method == "discrete_adjoint"
    assert (pb._native is not None) == in_c
    fd = _timed_fd(case, KineticRunner(integrator=SCIPY))  # type: ignore[arg-type]
    cot = np.random.default_rng(2).normal(size=(len(t), len(TIMED)))
    weights = {case: pd.DataFrame(cot, index=t, columns=TIMED)}
    grad = pb(weights).unwrap_or_err().gradient
    ref = pd.Series({k: float((cot * fd[k]).sum()) for k in WRT})
    assert abs(ref["t1"]) > 1e-3 * ref.abs().max()
    # max |g - fd| / max |fd| over k_in, k_out, t1
    assert _rel(grad, ref) < 1e-4, (grad, ref)


# A run of duration t1, continued on its own clock (no op starts at t != 0, so
# the per-op adjoint runs too)
LEAD_ONLY = {"kind": "protocol", "steps": [{"duration": T1, "set": {"s_in": 2.0}}]}


def _lead_and(child: dict[str, Any]) -> dict[str, analysis.Scenario]:
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "lead": {"simulate": LEAD_ONLY},
                        "child": {"from": "lead", **child},
                    },
                }
            ],
        }
    )
    return a.scenarios


ONE_RUN = {"simulate": {"kind": "timeCourse", "tEval": [0.0, 2.0]}}


@pytest.mark.parametrize("path", ["c", "per-op", "continuous"])
@pytest.mark.parametrize("sets_t1", [False, True])
def test_adjoint_after_a_moving_run_that_reads_time(
    path: str,
    sets_t1: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Also if the child sets the parameter the parent's duration read."""
    if path == "per-op":
        _per_op(monkeypatch)
    sc = _lead_and({**ONE_RUN, **({"parameters": {"t1": 5.0}} if sets_t1 else {})})
    times = {"child": np.array([1.6, 2.3, 3.0])}

    def pullback(integrator: Any, method: str) -> Any:
        return adjoint_sensitivities.scenario_pullback(
            _timed_model(),
            {"child": sc["child"]},
            times,  # type: ignore[arg-type]
            WRT,
            method=method,  # type: ignore[arg-type]
            columns=TIMED,
            integrator=integrator,
            displacement=1e-4,
        ).unwrap_or_err()

    continuous = path == "continuous"
    pb = pullback(
        SCIPY if continuous else NATIVE,
        "continuous_adjoint" if continuous else "discrete_adjoint",
    )
    assert pb.method != "finite_difference"
    # C refuses a duration over a parameter its scenario's chain sets
    assert (pb._native is not None) == (path == "c" and not sets_t1)
    cot = {
        "child": pd.DataFrame(
            np.random.default_rng(4).normal(size=(3, len(TIMED))),
            index=times["child"],
            columns=TIMED,
        )
    }
    fd = pullback(SCIPY, "finite_difference")(cot).unwrap_or_err().gradient
    assert abs(fd["t1"]) > 1e-2 * fd.abs().max()
    # max |g - fd| / max |fd|
    assert _rel(pb(cot).unwrap_or_err().gradient, fd) < 1e-4


def _x_root_of_time(x: float, t: float) -> float:
    return x * math.sqrt(t)


def test_time_derivatives_that_are_infinite_where_nothing_weights_them() -> None:
    """∂h/∂t of h = x sqrt(time) is infinite at a run's first row, times 0 there."""
    m = _timed_model()
    m.add_derived("h", _x_root_of_time, args=["x", "time"])
    sc = _lead_and(ONE_RUN)
    # the child's first row is at the lead's end, 1.2
    times = {"lead": np.array([0.0, 1.2]), "child": np.array([2.0, 3.0])}
    grads = {}
    for name, integrator, method in (
        ("c", NATIVE, "discrete_adjoint"),
        ("continuous", SCIPY, "continuous_adjoint"),
        ("fd", SCIPY, "finite_difference"),
    ):
        pb = adjoint_sensitivities.scenario_pullback(
            m,
            sc if method != "finite_difference" else {"child": sc["child"]},
            times if method != "finite_difference" else {"child": times["child"]},  # type: ignore[arg-type]
            WRT,
            method=method,  # type: ignore[arg-type]
            columns=["x", "h"],
            integrator=integrator,  # type: ignore[arg-type]
            displacement=1e-4,
        ).unwrap_or_err()
        cot = {"child": pd.DataFrame({"h": [1.0, 0.5]}, index=times["child"])}
        grads[name] = pb(cot).unwrap_or_err().gradient
        if method != "finite_difference":
            # the lead's offset doesn't move: h at its t = 0 is 0 for every parameter
            at_0 = {"lead": pd.DataFrame({"h": [1.0]}, index=[0.0])}
            assert pb(at_0).unwrap_or_err().gradient.abs().max() < 1e-12
    for name in ("c", "continuous"):
        assert _rel(grads[name], grads["fd"]) < 1e-4, name

    # forward: only t1's column of the first row is infinite
    for integrator in (SCIPY, NATIVE):
        sens = _conditions.sensitivities(
            m,
            sc["child"],
            np.array([1.2, 2.0]),
            WRT,
            KineticRunner(integrator=integrator),  # type: ignore[arg-type]
        ).unwrap_or_err()
        assert sens.derivatives["k_in"]["h"].iloc[0] == 0.0
        assert np.isfinite(sens.derivatives["t1"]["h"].iloc[1])


@pytest.mark.parametrize(
    ("integrator", "method"),
    [
        (NATIVE, "discrete_adjoint"),
        (SCIPY, "continuous_adjoint"),
        (SCIPY, "forward"),
        (SCIPY, "finite_difference"),
    ],
)
def test_stage_chain_output_at_its_moving_end(integrator: Any, method: str) -> None:
    """A row on a chain's moving end: the last step's (left limit), by every method."""
    run = {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}}
    raw = {"chain": {"stages": [run, {"simulate": LEAD_ONLY}]}}
    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": raw}]}
    )
    pb = adjoint_sensitivities.scenario_pullback(
        _timed_model(),
        a.scenarios,
        {"chain": [0.5, 2.2]},
        WRT,
        method=method,  # type: ignore[arg-type]
        integrator=integrator,
        displacement=1e-4,
    ).unwrap_or_err()
    assert pb.method == method
    grad = pb({"chain": pd.DataFrame({"x": [1.0]}, index=[2.2])}).unwrap_or_err()
    # x there doesn't depend on when the step ends
    assert abs(grad.gradient["t1"]) < 1e-5 * grad.gradient.abs().max()
