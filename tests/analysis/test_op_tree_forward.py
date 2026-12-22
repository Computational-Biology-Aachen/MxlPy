# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Forward sensitivities and tree splitting in the C op-tree executor (#296).

Fit conditions (`_conditions.sensitivities`) carry S and dp/dθ through
`_native_tree.run_forward` when their integrator is `Native`. The gate: on
every golden condition the C rows equal the Python executor's AND both equal
central finite differences of the values (a bug both share fails the
second). Every reason `eligible` / `forward_eligible` / `run_forward` gives
for running in Python has a test that it does.
"""

from __future__ import annotations

import logging
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from mxlpy import Derived, Model, analysis
from mxlpy.analysis import _conditions, _native_tree, _ops
from mxlpy.analysis._ops import (
    Edit,
    Emit,
    ForwardCarrier,
    IntegrateTo,
    NoDerivatives,
    Pop,
    Push,
    Restart,
    SetValues,
    ToSteadyState,
    TreeNode,
)
from mxlpy.analysis._spec import Scenario
from mxlpy.integrators import Native, Scipy
from mxlpy.integrators._native.backends import problem
from mxlpy.integrators._native.compiled import NativeUnsupported
from mxlpy.runners import KineticRunner

if TYPE_CHECKING:
    import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import test_golden_executor as golden

pytestmark = pytest.mark.skipif(
    problem("llvm") is not None and problem("wasm") is not None,
    reason="no Native backend",
)

RUNNER_TOL = {"rtol": 1e-10, "atol": 1e-12}


def _runner(method: str = "Radau", **kwargs: Any) -> KineticRunner:
    return KineticRunner(
        integrator=partial(Native, method=method, **RUNNER_TOL, **kwargs)
    )


def _rel(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """max |a - b| / max |b| over the frame (columns of b)."""
    x = a[b.columns].to_numpy(dtype=float)
    y = b.to_numpy(dtype=float)
    return float(np.abs(x - y).max()) / max(float(np.abs(y).max()), 1e-12)


def _central(
    name: str, times: Any, k: str, runner: Any, *, assigned: bool
) -> pd.DataFrame:
    scenarios = golden._scenarios()
    values = []
    v = golden._model(assigned=assigned).get_parameter_values()[k]
    h = 1e-5 * max(abs(v), 1.0)
    for sign in (1, -1):
        m = golden._model(assigned=assigned)
        m.update_parameter(k, v + sign * h)
        res = _conditions.simulate(m, scenarios[name], times, runner)
        values.append(res.unwrap_or_err().get_combined())
    return (values[0] - values[1]) / (2 * h)


@pytest.mark.parametrize("method", ["Radau", "LSODA", "CVODE_BDF"])
@pytest.mark.parametrize("assigned", [False, True])
@pytest.mark.parametrize("name", list(golden.CONDITIONS))
def test_forward_in_c_equals_python_and_central_differences(
    method: str,
    assigned: bool,  # noqa: FBT001
    name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = golden.CONDITIONS[name]
    t = None if times is None else np.asarray(times)
    scenario = golden._scenarios()[name]
    runner = _runner(method)
    ran: list[str] = []
    original = _native_tree.run_forward

    def spy(executor: Any, node: TreeNode, cp: Any) -> Any:
        end = original(executor, node, cp)
        ran.append(node.scenario.name)
        return end

    monkeypatch.setattr(_native_tree, "run_forward", spy)
    c = _conditions.sensitivities(
        golden._model(assigned=assigned),
        scenario,
        t,
        golden.WRT,
        runner,
    ).unwrap_or_err()
    # every node of the chain ran in C
    assert ran
    assert ran[-1] == name

    def python(*_: Any) -> Any:
        msg = "the Python reference"
        raise NativeUnsupported(msg)

    monkeypatch.setattr(_native_tree, "run_forward", python)
    py = _conditions.sensitivities(
        golden._model(assigned=assigned),
        scenario,
        t,
        golden.WRT,
        runner,
    ).unwrap_or_err()
    assert _rel(c.simulated, py.simulated) <= 1e-8
    for k in golden.WRT:
        np.testing.assert_array_equal(c.derivatives[k].index, py.derivatives[k].index)
        assert _rel(c.derivatives[k], py.derivatives[k]) <= 1e-7, k
        fd = _central(name, t, k, runner, assigned=assigned)
        common = c.derivatives[k].index.intersection(fd.index)
        assert len(common) > 0
        fd = fd.loc[common, [col for col in fd.columns if col in c.derivatives[k]]]
        assert _rel(c.derivatives[k].loc[common], fd) <= 1e-5, k
        assert _rel(py.derivatives[k].loc[common], fd) <= 1e-5, k


# Eligibility #################################################################


def _decay() -> Model:
    m = Model()
    m.add_parameters({"k": 0.5, "s": 1.0})
    m.add_variables({"x": 1.0})
    m.add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    m.add_reaction("w", lambda s: s, args=["s"], stoichiometry={"x": 1})
    return m


def _run(*ops: Any, name: str = "a") -> TreeNode:
    return TreeNode(
        Scenario(name=name),
        [Edit(()), SetValues(initialise=True), *ops],
    )


RUN = (Restart(), IntegrateTo(1.0, steps=2), Emit("a"))


def _forward_executor(integrator: Any = None) -> _ops.Executor:
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    m = _decay()
    setup = _setup(m, ["k"], [], y0_from_model=True, displacement=1e-3)
    return _ops.Executor(
        m,
        lambda _: integrator or partial(Native, **RUNNER_TOL),
        carrier=ForwardCarrier(setup=setup, wrt=["k"]),
        in_place=True,
    )


@pytest.mark.parametrize(
    ("node", "reason"),
    [
        (_run(Restart(), SetValues(initialise=True), *RUN[1:]), "initialise"),
        (_run(IntegrateTo(1.0), Emit("a")), "continuing the parent's clock"),
        (_run(Pop(), *RUN), "Pop of a parent's Push"),
        (_run(Push(), *RUN), "Push without Pop"),
    ],
)
def test_forward_eligible_reasons(node: TreeNode, reason: str) -> None:
    assert reason in str(_native_tree.forward_eligible(_forward_executor(), node))


def test_forward_eligible_needs_native() -> None:
    ex = _forward_executor(partial(Scipy))
    assert _native_tree.forward_eligible(ex, _run(*RUN)) is not None
    analytic = partial(Native, jacobian_method="analytic")
    ex = _forward_executor(analytic)
    assert "finite-difference" in str(_native_tree.forward_eligible(ex, _run(*RUN)))
    ex = _forward_executor()
    assert _native_tree.forward_eligible(ex, _run(*RUN)) is None


def test_forward_eligible_takes_moving_step_boundaries() -> None:
    # expression durations are op_tau rows (MxlPy #302), a moving end before
    # the node only its output offset
    ex = _forward_executor()
    assert isinstance(ex.carrier, ForwardCarrier)
    ex.carrier._clock = np.zeros(1)
    moving = IntegrateTo(1.0, steps=2, end={"type": "Name", "value": "param.k"})
    assert _native_tree.forward_eligible(ex, _run(Restart(), moving, Emit("a"))) is None


def test_forward_eligible_needs_a_forward_carrier() -> None:
    ex = _ops.Executor(_decay(), lambda _: Native)
    assert "values or forward" in str(_native_tree.forward_eligible(ex, _run(*RUN)))


@pytest.mark.parametrize(
    ("ops", "reason"),
    [
        # a parameter an initial assignment reads, set after the node's first op
        (
            (Push(), SetValues({"k": 0.7}), Restart(), IntegrateTo(1.0), Pop(), *RUN),
            "initial assignment reads",
        ),
        ((Restart(), Emit("a")), "without a simulation"),
        ((Restart(), IntegrateTo(2.0, t_eval=(0.0, 1.0)), Emit("a")), "end before"),
        ((Restart(), IntegrateTo(1.0, t_eval=(0.5, 0.2, 1.0)), Emit("a")), "order"),
        ((Restart(), SetValues({"nope": 1.0}), *RUN[1:]), "nope"),
        # a duration over a parameter the node sets: its row isn't known before
        (
            (
                Restart(),
                SetValues({"s": 2.0}),
                IntegrateTo(1.0, steps=2, end={"type": "Name", "value": "param.s"}),
                Emit("a"),
            ),
            "moving step boundary over parameters the scenario sets",
        ),
    ],
)
def test_run_forward_raises_for_python(ops: tuple[Any, ...], reason: str) -> None:
    from mxlpy import InitialAssignment, fns  # noqa: PLC0415
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    m = _decay()
    m.add_parameter("k2", InitialAssignment(fn=fns.twice, args=["k"]))
    setup = _setup(m, ["k"], [], y0_from_model=True, displacement=1e-3, also=["k"])
    carrier = ForwardCarrier(setup=setup, wrt=["k"])
    ex = _ops.Executor(
        m, lambda _: partial(Native, **RUNNER_TOL), carrier=carrier, in_place=True
    )
    before = dict(vars(carrier))
    with pytest.raises(NativeUnsupported, match=reason):
        _native_tree.run_forward(ex, _run(*ops), ex.initial())
    # the carrier is untouched, so the node can run in Python
    assert carrier.s is before["s"]
    assert carrier.recorded == before["recorded"]


def test_events_never_run_in_python() -> None:
    """The Python carrier has no jumps: it refuses instead of leaving them out."""
    ex = _forward_executor()
    ex.model.add_event(  # type: ignore[attr-defined]
        "e",
        lambda t: t - 0.5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=lambda x: x + 1, args=["x"])},
    )
    ex.native = False
    with pytest.raises(_ops.NoEventSensitivities, match="run in Python"):
        ex.run(_run(*RUN), ex.initial(), None, record=True)


def test_singular_steady_state_runs_in_python(caplog: pytest.LogCaptureFixture) -> None:
    """An ODE model's conserved total: no link matrix, C fails singular, Python solves it."""
    from mxlpy import fns  # noqa: PLC0415
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    m = Model()
    m.add_parameters({"kf": 1.0, "kr": 0.5})
    m.add_variables({"A": 1.0, "B": 0.0})
    m.add_reaction(
        "v",
        fns.mass_action_1s_1p,
        args=["A", "B", "kf", "kr"],
        stoichiometry={"A": -1, "B": 1},
    )
    setup = _setup(m, ["kf"], [], y0_from_model=True, displacement=1e-3)
    carrier = ForwardCarrier(setup=setup, wrt=["kf"])
    ex = _ops.Executor(
        m, lambda _: partial(Native, **RUNNER_TOL), carrier=carrier, in_place=True
    )
    node = _run(Restart(), ToSteadyState(), Emit("a"))
    # the kinetic model has the link matrix: C solves it
    assert len(_native_tree._link_matrix(m, ["A", "B"])) == 1
    _native_tree.run_forward(ex, node, ex.initial())
    s_c = carrier.recorded[-1].derivatives["kf"]
    monkey = _native_tree._link_matrix
    try:
        _native_tree._link_matrix = lambda *_: np.zeros((0, 2))  # type: ignore[assignment]
        carrier2 = ForwardCarrier(setup=setup, wrt=["kf"])
        ex2 = _ops.Executor(
            m, lambda _: partial(Native, **RUNNER_TOL), carrier=carrier2, in_place=True
        )
        with caplog.at_level(logging.DEBUG, logger="mxlpy.analysis._ops"):
            ex2.run(node, ex2.initial(), None, record=True)
    finally:
        _native_tree._link_matrix = monkey  # type: ignore[assignment]
    assert "singular" in caplog.text
    s_py = carrier2.recorded[-1].derivatives["kf"]
    assert _rel(s_c, s_py) <= 1e-8


# Value-only trees (`eligible`) ###############################################


def _executor(integrator: Any = None) -> _ops.Executor:
    return _ops.Executor(_decay(), lambda _: integrator or Native)


def test_eligible_reasons() -> None:
    node = _run(*RUN)
    assert _native_tree.eligible(_executor(), node) is None
    assert _native_tree.eligible(_executor(partial(Scipy)), node) is not None
    # a method mxl-solvers has but Native doesn't offer
    dop853 = partial(Native, method="DOP853")  # type: ignore[arg-type]
    assert "LSODA" in str(_native_tree.eligible(_executor(dop853), node))
    analytic = partial(Native, jacobian_method="analytic")
    assert "finite-difference" in str(_native_tree.eligible(_executor(analytic), node))
    reuse = partial(Native, reuse_jacobian=True)
    assert "finite-difference" in str(_native_tree.eligible(_executor(reuse), node))
    rhs = TreeNode(Scenario(name="a", return_rhs=True), node.ops)
    assert "right-hand side" in str(_native_tree.eligible(_executor(), rhs))
    integrators = {"a": Native, "b": partial(Native, method="LSODA")}
    ex = _ops.Executor(_decay(), lambda s: integrators[s.name])
    parent = _run(*RUN)
    parent.children.append(TreeNode(Scenario(name="b"), list(RUN)))
    assert "different integrators" in str(_native_tree.eligible(ex, parent))
    ex = _executor()
    # events run in C, but no steady state with delayed ones
    # (the executor's working copy)
    ex.model_for(()).add_event(
        "e",
        _identity,
        trigger_args=["x"],
        assignments={"x": Derived(fn=_identity, args=["x"])},
        delay=1.0,
    )
    assert _native_tree.eligible(ex, node) is None
    steady = TreeNode(node.scenario, [*node.ops, _ops.ToSteadyState()])
    assert "delayed events" in str(_native_tree.eligible(ex, steady))
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    setup = _setup(_decay(), ["k"], [], y0_from_model=True, displacement=1e-3)
    ex = _ops.Executor(
        _decay(), lambda _: Native, carrier=ForwardCarrier(setup=setup, wrt=["k"])
    )
    assert "values only" in str(_native_tree.eligible(ex, node))
    assert isinstance(_executor().carrier, NoDerivatives)


def test_eligible_needs_a_lowerable_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: Any) -> Any:
        msg = "an array variable"
        raise NativeUnsupported(msg)

    monkeypatch.setattr(_native_tree, "lowered", fail)
    assert "array" in str(_native_tree.eligible(_executor(), _run(*RUN)))


def test_failing_stage_before_a_switch_skips_its_continuations() -> None:
    """A stage failing before an edit fails its scenario and every continuation."""
    m = _decay()
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "staged": {
                            "allowFailure": True,
                            "parameters": {"k": -1e3},
                            "stages": [
                                {"simulate": {"kind": "timeCourse", "tEval": [0, 50]}},
                                {
                                    "edits": [{"removeReaction": "w"}],
                                    "simulate": {"kind": "timeCourse", "tEval": [0, 1]},
                                },
                            ],
                        },
                        "after": {
                            "from": "staged",
                            "allowFailure": True,
                            "simulate": {"kind": "timeCourse", "tEval": [0, 1]},
                        },
                    },
                }
            ],
        }
    )
    ex = _ops.Executor(m, lambda _: partial(Native, nmax=50))
    with np.errstate(all="ignore"):
        out = ex.execute(_ops.lower(a.scenarios), set(a.scenarios))
    assert out == {"staged": None, "after": None}


def test_stage_chain_with_an_edit_runs_in_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    original = _native_tree.call_tree

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(len(args[2].parent))
        return original(*args, **kwargs)

    monkeypatch.setattr(_native_tree, "call_tree", counted)
    m = golden._model()
    scenarios = golden._scenarios()
    picked = {k: scenarios[k] for k in ("dark", "staged", "unstaged")}
    ex = _ops.Executor(m, lambda _: Native)
    out = ex.execute(_ops.lower(picked), set(picked))
    # dark, staged (its edit a SWITCH) and unstaged: one call, no split
    assert calls == [3]
    assert out["unstaged"] is not None
    assert out["unstaged"].index[0] == 3.0
    ex = _ops.Executor(m, lambda _: Native, native=False)
    want = ex.execute(_ops.lower(picked), set(picked))
    for name, frame in want.items():
        got = out[name]
        assert frame is not None
        assert got is not None
        np.testing.assert_allclose(got.to_numpy(), frame.to_numpy(), rtol=1e-6)


def test_root_edit_with_from_branches_runs_in_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root's own edit (in Python, `_root_start`) doesn't split it from its branches."""
    calls: list[int] = []
    original = _native_tree.call_tree

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(len(args[2].parent))
        return original(*args, **kwargs)

    monkeypatch.setattr(_native_tree, "call_tree", counted)
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "edited": {
                            "edits": [{"removeReaction": "v_y"}],
                            "simulate": {"kind": "timeCourse", "tEval": [0, 1, 2]},
                        },
                        "b1": {
                            "from": "edited",
                            "parameters": {"s_in": 2.0},
                            "simulate": {"kind": "timeCourse", "tEval": [0, 1]},
                        },
                        "b2": {
                            "from": "edited",
                            "simulate": {"kind": "timeCourse", "tEval": [0, 1]},
                        },
                    },
                }
            ],
        }
    )
    m = golden._model()
    out = _ops.Executor(m, lambda _: Native).execute(
        _ops.lower(a.scenarios), set(a.scenarios)
    )
    assert calls == [3]
    want = _ops.Executor(m, lambda _: Native, native=False).execute(
        _ops.lower(a.scenarios), set(a.scenarios)
    )
    for name, frame in want.items():
        assert frame is not None
        got = out[name]
        assert got is not None
        assert list(got.columns) == list(frame.columns)
        np.testing.assert_allclose(got.to_numpy(), frame.to_numpy(), rtol=1e-6)


# Fallbacks across a SWITCH (#299) ############################################

EDIT_W = ('{"removeReaction": "w"}',)
# a SWITCH with a Push open across it, with rows pending at it
PUSH_OPEN = (
    Restart(),
    Push(),
    Edit(EDIT_W),
    Pop(),
    Restart(),
    IntegrateTo(1.0, steps=2),
    Emit("a"),
)
ROWS_PENDING = (
    Restart(),
    IntegrateTo(1.0, steps=2),
    Edit(EDIT_W),
    Restart(),
    IntegrateTo(1.0, steps=2),
    Emit("a"),
)


@pytest.mark.parametrize("ops", [PUSH_OPEN, ROWS_PENDING], ids=["push", "pending"])
def test_values_bad_switch_runs_in_python(
    ops: tuple[Any, ...],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C refuses the tree (OT_BAD_TREE); Python runs it, as the reference."""
    calls: list[int] = []
    original = _native_tree.call_tree

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_native_tree, "call_tree", counted)
    # a second root C runs: a refused call retries each root on its own
    other = _run(*RUN, name="b")
    other.ops[-1] = Emit("b")
    roots = [_run(*ops), other]
    with caplog.at_level(logging.DEBUG, logger="mxlpy.analysis._native_tree"):
        got = _executor().execute(roots, {"a", "b"})
    assert "a bad op tree" in caplog.text
    assert len(calls) == 3
    want = _ops.Executor(_decay(), lambda _: Native, native=False).execute(
        roots, {"a", "b"}
    )
    for name in ("a", "b"):
        g, w = got[name], want[name]
        assert g is not None
        assert w is not None
        np.testing.assert_allclose(g.to_numpy(), w.to_numpy(), rtol=1e-6)


def _forward_run(
    node: TreeNode, *, native: bool, wrt: tuple[str, ...] = ("k",)
) -> ForwardCarrier:
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    m = _decay()
    setup = _setup(m, list(wrt), [], y0_from_model=True, displacement=1e-3)
    carrier = ForwardCarrier(setup=setup, wrt=list(wrt))
    ex = _ops.Executor(
        m,
        lambda _: partial(Native, **RUNNER_TOL),
        carrier=carrier,
        in_place=True,
        native=native,
    )
    ex.run(node, ex.initial(), None, record=True)
    return carrier


def _same_forward(got: ForwardCarrier, want: ForwardCarrier) -> None:
    assert len(got.recorded) == len(want.recorded)
    for a, b in zip(got.recorded, want.recorded, strict=True):
        assert _rel(a.simulated, b.simulated) <= 1e-8
        for k, d in b.derivatives.items():
            assert _rel(a.derivatives[k], d) <= 1e-7, k


@pytest.mark.parametrize("ops", [PUSH_OPEN, ROWS_PENDING], ids=["push", "pending"])
def test_forward_bad_switch_runs_in_python(
    ops: tuple[Any, ...],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[int] = []
    original = _native_tree.call_tree
    monkeypatch.setattr(
        _native_tree, "call_tree", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    with caplog.at_level(logging.DEBUG, logger="mxlpy.analysis._ops"):
        got = _forward_run(_run(*ops), native=True)
    assert calls == [1]
    assert "a bad op tree" in caplog.text
    _same_forward(got, _forward_run(_run(*ops), native=False))


def test_forward_chain_across_a_switch_runs_in_python(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """dp/dθ of a carried parameter the target has no direction for: OT_CHAIN, Python.

    `ForwardCarrier.switched_wrt` keeps every carried direction, so scenario
    lowering doesn't reach it; a target compiled without k's direction does.
    """
    node = _run(*RUN, Edit(("{}",)), *RUN)
    original = _native_tree.model_sens

    def without_k(mo: Any, names: list[str], n_wrt: int, backend: str) -> Any:
        if mo.structure:
            names = [k for k in names if k != "k"]
        return original(mo, names, n_wrt, backend)

    monkeypatch.setattr(_native_tree, "model_sens", without_k)
    monkeypatch.setattr(_ops, "apply_edits", lambda model, *_: _ops.ieee_copy(model))
    with caplog.at_level(logging.DEBUG, logger="mxlpy.analysis._ops"):
        got = _forward_run(node, native=True)
    assert "without a sensitivity direction" in caplog.text
    _same_forward(got, _forward_run(node, native=False))


# Structure switches in the Python reference (#299) ###########################


def _pools() -> Model:
    m = Model()
    m.add_parameters({"k": 0.5, "s": 1.0})
    m.add_variables({"x": 1.0, "y": 2.0})
    m.add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    m.add_reaction(
        "w", lambda s, y: s * y, args=["s", "y"], stoichiometry={"x": 1, "y": -1}
    )
    return m


CLAMP = ('{"clampVariable": "y", "to": 0.5}',)


def _switch_chain() -> list[TreeNode]:
    run = (Restart(), IntegrateTo(1.0, steps=3), Emit("a"))
    return [
        TreeNode(Scenario(name="a"), [Edit(()), SetValues(initialise=True), *run]),
        TreeNode(Scenario(name="a"), [Edit(CLAMP), *run]),
        TreeNode(Scenario(name="a"), [Edit(()), *run]),
    ]


def _python_forward(m: Model, wrt: list[str]) -> ForwardCarrier:
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    setup = _setup(m, wrt, [], y0_from_model=True, displacement=1e-3)
    carrier = ForwardCarrier(setup=setup, wrt=wrt)
    ex = _ops.Executor(
        m,
        lambda _: partial(Native, **RUNNER_TOL),
        carrier=carrier,
        in_place=True,
        native=False,
    )
    cp = ex.initial()
    for node in _switch_chain():
        cp = ex.run(node, cp, None, record=True)
    return carrier


def test_python_forward_carries_s_across_a_switch() -> None:
    """S across a clamp (drops y) and back (y re-added at its default): central differences."""
    wrt = ["k", "s", "y"]
    carrier = _python_forward(_pools(), wrt)
    assert [list(r.simulated.columns)[:2] for r in carrier.recorded] == [
        ["x", "y"],
        ["x", "v"],
        ["x", "y"],
    ]
    for name in wrt:
        frames = []
        for sign in (1, -1):
            m = _pools()
            if name == "y":
                m.update_variable("y", 2.0 + sign * 1e-5)
            else:
                m.update_parameter(name, m.get_parameter_values()[name] + sign * 1e-5)
            frames.append(_python_forward(m, ["k"]).recorded)
        for i, rec in enumerate(carrier.recorded):
            cols = [c for c in ("x", "y") if c in rec.simulated.columns]
            plus, minus = frames[0][i].simulated, frames[1][i].simulated
            fd = (plus.loc[:, cols] - minus.loc[:, cols]) / 2e-5
            assert _rel(rec.derivatives[name].loc[:, cols], fd) <= 1e-6, (name, i)
    # the re-added y starts from its default initial value, which k doesn't move
    last = carrier.recorded[2]
    assert np.abs(last.derivatives["k"]["y"].to_numpy()).max() == 0.0


def _switch_node() -> TreeNode:
    """`_switch_chain` as one node: a stage chain, its edits SWITCHes in C."""
    run = (Restart(), IntegrateTo(1.0, steps=3), Emit("a"))
    return TreeNode(
        Scenario(name="a"),
        [Edit(()), SetValues(initialise=True), *run, Edit(CLAMP), *run, Edit(()), *run],
    )


def _c_forward(m: Model, wrt: list[str]) -> ForwardCarrier:
    from mxlpy.forward_sensitivities._core import _setup  # noqa: PLC0415

    setup = _setup(m, wrt, [], y0_from_model=True, displacement=1e-3)
    carrier = ForwardCarrier(setup=setup, wrt=wrt)
    ex = _ops.Executor(
        m, lambda _: partial(Native, **RUNNER_TOL), carrier=carrier, in_place=True
    )
    ex.run(_switch_node(), ex.initial(), None, record=True)
    return carrier


def test_c_forward_carries_s_across_a_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """S across SWITCHes in C (a clamp drops y, undoing it re-adds y): central differences.

    y's initial value is fitted, so the re-added y's default row is a unit row.
    """
    original = _native_tree.run_forward
    ran: list[int] = []

    def spy(*args: Any) -> Any:
        end = original(*args)
        ran.append(1)
        return end

    monkeypatch.setattr(_native_tree, "run_forward", spy)
    wrt = ["k", "s", "y"]
    carrier = _c_forward(_pools(), wrt)
    assert ran == [1]
    assert [list(r.simulated.columns)[:2] for r in carrier.recorded] == [
        ["x", "y"],
        ["x", "v"],
        ["x", "y"],
    ]
    monkeypatch.setattr(_native_tree, "run_forward", original)
    reference = _python_forward(_pools(), wrt)
    for got, want in zip(carrier.recorded, reference.recorded, strict=True):
        assert _rel(got.simulated, want.simulated) <= 1e-8
        for name in wrt:
            assert _rel(got.derivatives[name], want.derivatives[name]) <= 1e-7
    for name in wrt:
        frames = []
        for sign in (1, -1):
            m = _pools()
            if name == "y":
                m.update_variable("y", 2.0 + sign * 1e-5)
            else:
                m.update_parameter(name, m.get_parameter_values()[name] + sign * 1e-5)
            frames.append(_c_forward(m, ["k"]).recorded)
        for i, rec in enumerate(carrier.recorded):
            cols = [c for c in ("x", "y") if c in rec.simulated.columns]
            plus, minus = frames[0][i].simulated, frames[1][i].simulated
            fd = (plus.loc[:, cols] - minus.loc[:, cols]) / 2e-5
            assert _rel(rec.derivatives[name].loc[:, cols], fd) <= 1e-6, (name, i)
    # the re-added y starts from its fitted default: a unit row
    assert carrier.recorded[2].derivatives["y"]["y"].iloc[0] == 1.0


def _identity(x: float) -> float:
    return x
