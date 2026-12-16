# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Adjoints over the op tree (`adjoint_sensitivities.scenario_pullback`, #294).

Gradients are checked against whole-tree central differences of the same
values; errors are max |adjoint - fd| / max |fd| over the gradient. Tight
integrator tolerances make the agreement meaningful: the adjoint is exact
for the computation split into ops, the differences for `Simulator`'s.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import Model, adjoint_sensitivities, analysis
from mxlpy.integrators import Scipy
from mxlpy.integrators.int_native import Native
from mxlpy.runners import KineticRunner

T = [0.0, 0.5, 1.0, 2.0, 3.0]
WRT = ["k_in", "k_out", "kf", "y", "a"]
COLUMNS = ["x", "y", "a", "b", "tot"]


def _model() -> Model:
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "s_in": 1.0, "kf": 2.0, "kr": 1.0})
    m.add_variables({"x": 0.0, "y": 0.0, "a": 1.0, "b": 0.5})
    m.add_reaction(
        "v_in", lambda k, s: k * s, args=["k_in", "s_in"], stoichiometry={"x": 1}
    )
    m.add_reaction(
        "v_xy", lambda k, x: k * x, args=["k_out", "x"], stoichiometry={"x": -1, "y": 1}
    )
    m.add_reaction("v_y", lambda y: 0.3 * y, args=["y"], stoichiometry={"y": -1})
    # a + b is conserved: the steady-state prefix's IFT needs the totals
    m.add_reaction(
        "v_ab",
        lambda kf, kr, a, b, x: kf * a * x - kr * b,
        args=["kf", "kr", "a", "b", "x"],
        stoichiometry={"a": -1, "b": 1},
    )
    m.add_derived("tot", lambda x, y: x + 2 * y, args=["x", "y"])
    return m


def _name(v: str) -> dict[str, Any]:
    return {"type": "Name", "value": v}


SCENARIOS: dict[str, Any] = {
    "dark": {"pre": [{"kind": "steadyState"}]},
    "light": {
        "from": "dark",
        "parameters": {"s_in": 3.0},
        "simulate": {"kind": "timeCourse", "tEval": T},
    },
    "bolus": {
        "from": "light",
        "initial": {
            "x": {
                "type": "Mul",
                "children": [
                    _name("init.x"),
                    _name("param.k_out"),
                    {"type": "Num", "value": 2},
                ],
            }
        },
        "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0]},
    },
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
    "pulsed": {
        "pre": [{"kind": "timeCourse", "tEval": [0.0, 1.0], "set": {"k_in": 3.0}}],
        "simulate": {"kind": "timeCourse", "tEval": T},
    },
    "settled": {
        "from": "light",
        "parameters": {"s_in": 2.0},
        "simulate": {"kind": "steadyState"},
    },
}
LEAVES = ["light", "bolus", "steps", "pulsed", "settled"]


def _scenarios() -> dict[str, analysis.Scenario]:
    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": SCENARIOS}]}
    )
    return a.scenarios


def _cotangents(
    simulated: dict[str, pd.DataFrame | pd.Series],
) -> dict[str, pd.DataFrame | pd.Series]:
    rng = np.random.default_rng(0)
    out: dict[str, pd.DataFrame | pd.Series] = {}
    for name, v in simulated.items():
        if isinstance(v, pd.Series):
            out[name] = pd.Series(rng.normal(size=len(v)), index=v.index)
        else:
            out[name] = pd.DataFrame(
                rng.normal(size=v.shape), index=v.index, columns=v.columns
            )
    return out


def _rel(a: pd.Series, b: pd.Series) -> float:
    return float((a - b).abs().max() / b.abs().max())


def _pullbacks(
    names: list[str], integrator: Any, method: str, displacement: float
) -> tuple[Any, Any]:
    sc = _scenarios()
    chosen = {n: sc[n] for n in names}
    times = dict.fromkeys(names)
    pb = adjoint_sensitivities.scenario_pullback(
        _model(),
        chosen,
        times,
        WRT,
        columns=COLUMNS,
        integrator=integrator,
        method=method,  # type: ignore[arg-type]
    ).unwrap_or_err()
    fd = adjoint_sensitivities.scenario_pullback(
        _model(),
        chosen,
        times,
        WRT,
        columns=COLUMNS,
        integrator=integrator,
        method="finite_difference",
        displacement=displacement,
    ).unwrap_or_err()
    return pb, fd


SCIPY = functools.partial(Scipy, rtol=1e-11, atol=1e-12)
NATIVE = functools.partial(Native, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize(
    ("integrator", "method", "expected", "displacement"),
    [
        (SCIPY, "adjoint", "continuous_adjoint", 1e-5),
        (SCIPY, "forward", "forward", 1e-5),
        # Native's solution is noisy beyond ~1e-5 relative steps
        (NATIVE, "discrete_adjoint", "discrete_adjoint", 1e-4),
        (NATIVE, "continuous_adjoint", "continuous_adjoint", 1e-4),
    ],
    ids=["scipy-continuous", "scipy-forward", "native-discrete", "native-continuous"],
)
def test_tree_gradient_matches_finite_differences(
    integrator: Any, method: str, expected: str, displacement: float
) -> None:
    """`from` branches, a steady-state prefix with a conserved moiety, an
    `init.` / `param.` expression, protocol steps, a `pre` run and a
    steady-state leaf, all in one tree."""
    pb, fd = _pullbacks(LEAVES, integrator, method, displacement)
    assert pb.method == expected
    cot = _cotangents(pb.simulated)
    for name in LEAVES:
        sim, ref = pb.simulated[name], fd.simulated[name]
        assert float(np.abs(np.asarray(sim) - np.asarray(ref)).max()) < 1e-7, name
    got = pb(cot).unwrap_or_err().gradient
    want = fd(cot).unwrap_or_err().gradient
    assert _rel(got, want) < 1e-6


def test_leaf_is_the_tree_with_one_cotangent() -> None:
    pb, _ = _pullbacks(LEAVES, SCIPY, "adjoint", 1e-5)
    cot = _cotangents(pb.simulated)
    leaf = pb.leaf("bolus")
    assert isinstance(leaf, adjoint_sensitivities.Pullback)
    one = leaf(cot["bolus"]).unwrap_or_err()
    tree = pb({"bolus": cot["bolus"]}).unwrap_or_err()
    pd.testing.assert_series_equal(one.gradient, tree.gradient)
    pd.testing.assert_frame_equal(one.simulated, pb.simulated["bolus"])  # type: ignore[arg-type]


def test_shared_prefix_sums_its_leaves() -> None:
    """The gradient of several leaves is the sum of each leaf's (linearity)."""
    pb, _ = _pullbacks(["light", "steps", "settled"], SCIPY, "adjoint", 1e-5)
    cot = _cotangents(pb.simulated)
    total = pb(cot).unwrap_or_err().gradient
    parts = sum(pb({k: v}).unwrap_or_err().gradient for k, v in cot.items())
    assert _rel(total, parts) < 1e-12  # type: ignore[arg-type]


def test_pure_prefix_cotangent_weights_its_state() -> None:
    pb, fd = _pullbacks(["dark", "light"], SCIPY, "adjoint", 1e-5)
    assert len(pb.simulated["dark"]) == 1
    cot = {
        "dark": pd.DataFrame(
            {"x": [1.0], "a": [-2.0]}, index=pb.simulated["dark"].index
        ),
        "light": _cotangents(pb.simulated)["light"],
    }
    assert (
        _rel(pb(cot).unwrap_or_err().gradient, fd(cot).unwrap_or_err().gradient) < 1e-6
    )


def test_output_times_retime_a_leaf_not_its_prefix() -> None:
    """A retimed leaf records at its output times; its prefix runs unchanged."""
    sc = _scenarios()
    times = {"light": [5.0, 6.0], "bolus": None}
    pb = adjoint_sensitivities.scenario_pullback(
        _model(),
        {"light": sc["light"], "bolus": sc["bolus"]},
        times,
        WRT,
        integrator=SCIPY,
    ).unwrap_or_err()
    np.testing.assert_allclose(pb.simulated["light"].index, [5.0, 6.0])
    # bolus continues from light's own end (t = 3), not from the retimed one
    np.testing.assert_allclose(pb.simulated["bolus"].index, [3.0, 4.0, 5.0])


def _stage_chain() -> dict[str, analysis.Scenario]:
    """Stages of 1, 1.5 and 2 after a prefix ending at 1; the second clamps b."""
    stages = [
        {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}},
        {
            "edits": [{"clampVariable": "b", "to": 0.4}],
            "simulate": {
                "kind": "protocol",
                "steps": [
                    {"duration": 0.5, "set": {"s_in": 3.0}},
                    {"duration": 1.0, "set": {"s_in": 0.5}},
                ],
            },
        },
        {"simulate": {"kind": "timeCourse", "tEval": [0.0, 0.7, 2.0]}},
    ]
    raw = {
        "lead": {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}},
        "chain": {"from": "lead", "stages": stages},
    }
    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": raw}]}
    )
    return {"chain": a.scenarios["chain"]}


# inside stages, on a step's end (2.5), on a stage's end (2 and 3.5: the earlier
# stage's row) and at both ends of the chain
CHAIN_TIMES = [1.0, 1.4, 2.0, 2.2, 2.5, 3.5, 4.1, 5.5]


@pytest.mark.parametrize(
    ("integrator", "method", "in_c", "rtol"),
    [
        (NATIVE, "discrete_adjoint", True, 1e-5),
        (NATIVE, "discrete_adjoint", False, 1e-5),
        (SCIPY, "continuous_adjoint", False, 1e-5),
        (SCIPY, "forward", False, 1e-5),
        (SCIPY, "finite_difference", False, 1e-12),
    ],
)
def test_output_times_of_a_stage_chain(
    integrator: Any,
    method: str,
    in_c: bool,  # noqa: FBT001
    rtol: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rows `_conditions.simulate` returns at the same times, and only those."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    columns = ["x", "y", "a"]

    def pullback(integrator: Any, method: str, displacement: float) -> Any:
        return adjoint_sensitivities.scenario_pullback(
            _model(),
            _stage_chain(),
            {"chain": CHAIN_TIMES[::-1]},
            WRT,
            columns=columns,
            integrator=integrator,
            method=method,  # type: ignore[arg-type]
            displacement=displacement,
        ).unwrap_or_err()

    if not in_c:
        _per_op(monkeypatch)
    pb = pullback(integrator, method, 1e-4)
    assert pb.method == method
    assert (pb._native is not None) == in_c
    got = pb.simulated["chain"]
    want = (
        _conditions.simulate(
            _model(),
            _stage_chain()["chain"],
            np.array(CHAIN_TIMES),
            KineticRunner(integrator=integrator),
        )
        .unwrap_or_err()
        .get_variables()[columns]
    )
    np.testing.assert_allclose(got.index, CHAIN_TIMES, rtol=1e-12)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)

    # cotangents at the requested times (not the index's rounding of them)
    values = np.random.default_rng(3).normal(size=got.shape)
    cot = {"chain": pd.DataFrame(values, index=CHAIN_TIMES, columns=columns)}
    grad = pb(cot).unwrap_or_err().gradient
    fd = pullback(SCIPY, "finite_difference", 1e-4)(cot).unwrap_or_err().gradient
    assert _rel(grad, fd) < rtol, (grad, fd)

    # 1.5 is inside a stage but wasn't asked for
    with pytest.raises(ValueError, match="weren't simulated"):
        pb({"chain": pd.DataFrame({"x": [1.0]}, index=[1.5])})


def test_stage_ends_not_asked_for_take_no_cotangents() -> None:
    """Every stage records its ends, which aren't among the requested rows."""
    pb = adjoint_sensitivities.scenario_pullback(
        _model(), _stage_chain(), {"chain": [1.4]}, WRT, integrator=NATIVE
    ).unwrap_or_err()
    np.testing.assert_allclose(pb.simulated["chain"].index, [1.4])
    with pytest.raises(ValueError, match="weren't simulated"):
        pb({"chain": pd.DataFrame({"x": [1.0]}, index=[2.0])})


@pytest.mark.parametrize("method", ["discrete_adjoint", "finite_difference"])
def test_output_times_outside_a_stage_chain_raise(method: str) -> None:
    with pytest.raises(ValueError, match="outside its stages"):
        adjoint_sensitivities.scenario_pullback(
            _model(),
            _stage_chain(),
            {"chain": [0.5, 2.0]},
            WRT,
            integrator=NATIVE,
            method=method,  # type: ignore[arg-type]
        )


def test_invalid_cotangents_raise() -> None:
    pb, _ = _pullbacks(["light", "settled"], SCIPY, "adjoint", 1e-5)
    with pytest.raises(ValueError, match="Unknown scenarios"):
        pb({"nope": pd.DataFrame()})
    with pytest.raises(ValueError, match="Unknown cotangent columns"):
        pb({"light": pd.DataFrame({"v_in": [1.0]}, index=[0.0])})
    with pytest.raises(TypeError, match="are a Series"):
        pb({"settled": pd.DataFrame({"x": [1.0]})})
    with pytest.raises(ValueError, match="weren't simulated"):
        pb({"light": pd.DataFrame({"x": [1.0]}, index=[0.25])})


def test_runner_forwards_to_scenario_pullback() -> None:
    sc = _scenarios()
    runner = KineticRunner(integrator=SCIPY)
    pb = runner.scenario_pullback(
        _model(), {"light": sc["light"]}, {"light": None}, ["k_in"]
    )
    gradient = (
        pb.unwrap_or_err()({"light": pd.DataFrame({"x": np.ones(len(T))}, index=T)})
        .unwrap_or_err()
        .gradient
    )
    assert gradient.index.tolist() == ["k_in"]
    assert np.isfinite(gradient.to_numpy()).all()


def test_time_dependent_model_falls_back_to_finite_differences(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Per-op pullbacks start at t = 0: a later protocol step can't read time."""
    m = _model()
    m.add_parameter("w", 0.4)
    m.add_reaction(
        "v_t", lambda w, t: w * t, args=["w", "time"], stoichiometry={"y": 1}
    )
    s = analysis.Scenario(
        name="steps",
        simulate={
            "kind": "protocol",
            "tEval": [0.5, 1.0, 2.0],
            "steps": [
                {"duration": 1, "set": {"s_in": 2.0}},
                {"duration": 1, "set": {"s_in": 0.5}},
            ],
        },
    )
    with caplog.at_level(logging.WARNING):
        pb = adjoint_sensitivities.scenario_pullback(
            m, {"steps": s}, {"steps": None}, ["k_in", "w"], integrator=SCIPY
        ).unwrap_or_err()
    assert pb.method == "finite_difference"
    assert "reads time" in caplog.text
    # a single time course starts at 0: adjoints are exact
    tc = analysis.Scenario(name="tc", simulate={"kind": "timeCourse", "tEval": T})
    pb = adjoint_sensitivities.scenario_pullback(
        m, {"tc": tc}, {"tc": None}, ["k_in", "w"], integrator=SCIPY, method="adjoint"
    ).unwrap_or_err()
    assert pb.method == "continuous_adjoint"


def test_protocol_ops_split_points_by_step() -> None:
    from mxlpy.analysis._ops import IntegrateTo, SetValues, protocol_ops  # noqa: PLC0415

    # step ends, with a zero-length step at 1.0
    protocol = pd.DataFrame(
        {"s_in": [2.0, 9.0, 0.5, 1.0]},
        index=pd.to_timedelta([1.0, 1.0, 3.0, 4.0], unit="s"),
    )
    ops = protocol_ops(protocol, np.array([0.0, 1.0, 2.0]))
    # zero-length and later steps are left out; a point on a step's end is that step's
    assert ops == [
        SetValues(parameters={"s_in": 2.0}),
        IntegrateTo(1.0, t_eval=(0.0, 1.0)),
        SetValues(parameters={"s_in": 0.5}),
        IntegrateTo(3.0, t_eval=(2.0, 3.0)),
    ]


def test_scenarios_are_reported_by_their_requested_names() -> None:
    sc = _scenarios()
    pb = adjoint_sensitivities.scenario_pullback(
        _model(), {"first": sc["light"], "second": sc["bolus"]}, {}, WRT
    ).unwrap_or_err()
    assert sorted(pb.simulated) == ["first", "second"]
    pb(_cotangents(pb.simulated)).unwrap_or_err()


@pytest.mark.parametrize("method", ["adjoint", "forward"])
def test_protocol_output_at_its_start_and_step_ends(method: str) -> None:
    """The start point is the incoming state, a step's end its left limit."""
    times = {"steps": [0.0, 0.5, 1.0, 2.0, 3.0]}
    sc = {"steps": _scenarios()["steps"]}
    pb = adjoint_sensitivities.scenario_pullback(
        _model(),
        sc,
        times,
        WRT,
        columns=COLUMNS,
        integrator=SCIPY,
        method=method,  # type: ignore[arg-type]
    ).unwrap_or_err()
    fd = adjoint_sensitivities.scenario_pullback(
        _model(),
        sc,
        times,
        WRT,
        columns=COLUMNS,
        integrator=SCIPY,
        method="finite_difference",
        displacement=1e-5,
    ).unwrap_or_err()
    pd.testing.assert_frame_equal(
        cast(pd.DataFrame, pb.simulated["steps"]),
        cast(pd.DataFrame, fd.simulated["steps"]),
        rtol=1e-9,
    )
    cot = _cotangents(pb.simulated)
    # max |g - fd| / max |fd|
    assert (
        _rel(pb(cot).unwrap_or_err().gradient, fd(cot).unwrap_or_err().gradient) < 1e-6
    )


def _per_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the per-op Python path (no taped C run)."""
    from mxlpy.adjoint_sensitivities import _tree  # noqa: PLC0415

    monkeypatch.setattr(_tree, "_native_pullback", lambda *_, **__: None)


@pytest.mark.parametrize("backend", ["llvm", "wasm"])
def test_c_tree_adjoint_equals_the_per_op_path(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The taped C run (#301) and the per-op discrete adjoint split the tree alike.

    Same ops, same solver: values and gradients agree to solver tolerance
    (rel. L∞ over the gradient), every leaf, the pure prefix and λ included.
    """
    from mxlpy.integrators._native.backends import problem  # noqa: PLC0415

    if problem(backend) is not None:
        pytest.skip(f"no {backend} backend")
    integrator = functools.partial(
        Native, rtol=1e-11, atol=1e-12, backend=cast("Any", backend)
    )
    names = ["dark", *LEAVES]
    c, _ = _pullbacks(names, integrator, "discrete_adjoint", 1e-4)
    assert c._native is not None
    with monkeypatch.context() as mp:
        _per_op(mp)
        py, _ = _pullbacks(names, integrator, "discrete_adjoint", 1e-4)
    assert py._native is None
    for name in names:
        np.testing.assert_allclose(
            np.asarray(c.simulated[name]), np.asarray(py.simulated[name]), rtol=1e-8,
            atol=1e-10,
        )  # fmt: skip
    cot = _cotangents(c.simulated)
    got, want = c(cot).unwrap_or_err(), py(cot).unwrap_or_err()
    assert _rel(got.gradient, want.gradient) < 1e-7
    assert got.adjoint is not None
    assert want.adjoint is not None
    pd.testing.assert_index_equal(got.adjoint.columns, want.adjoint.columns)
    np.testing.assert_allclose(got.adjoint, want.adjoint, rtol=1e-7, atol=1e-9)


def test_c_tree_adjoint_survives_a_later_taped_run() -> None:
    """One live tape per library: a replaced tape re-runs its forward before backward."""
    pb, _ = _pullbacks(["light", "bolus"], NATIVE, "discrete_adjoint", 1e-4)
    cot = _cotangents(pb.simulated)
    first = pb(cot).unwrap_or_err().gradient
    other, _ = _pullbacks(["steps"], NATIVE, "discrete_adjoint", 1e-4)
    other(_cotangents(other.simulated)).unwrap_or_err()
    pd.testing.assert_series_equal(pb(cot).unwrap_or_err().gradient, first)


def test_moving_boundaries_run_in_c() -> None:
    """Expression durations are C's τ rows (MxlPy #302; C vs per-op: test_switch_times)."""
    from mxlpy.adjoint_sensitivities._native_tree import (  # noqa: PLC0415
        adjoint_eligible,
    )
    from mxlpy.analysis._ops import Executor, IntegrateTo, TreeNode  # noqa: PLC0415
    from mxlpy.analysis._spec import Scenario  # noqa: PLC0415

    node = TreeNode(Scenario(name="s"), [IntegrateTo(1.0, end=_name("kf"))])
    ex = Executor(_model(), lambda _: NATIVE)
    assert adjoint_eligible(ex, [node]) is None


def test_c_tree_adjoint_recomputes_under_a_small_tape_limit() -> None:
    """Just under the tape's size, C re-records op by op: the same gradient."""
    import ctypes  # noqa: PLC0415

    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    mxlpy_native = pytest.importorskip("mxlpy_native")
    names = ["light", "steps"]
    pb, _ = _pullbacks(names, NATIVE, "discrete_adjoint", 1e-4)
    assert pb._native is not None
    assert pb._native.backend == "llvm"
    tape_bytes = mxlpy_native.load().mxn_tape_bytes
    tape_bytes.restype = ctypes.c_double
    with _LOCK:
        assert pb._native._tape.live
        total = float(tape_bytes(ctypes.c_int(pb._native._tape.id)))
    assert total > 0
    cot = _cotangents(pb.simulated)
    want = pb(cot).unwrap_or_err().gradient
    # The budget covers every live tape: free this one, so the next gets all of it
    pb._native.release()
    small = functools.partial(Native, max_tape_bytes=total * 0.999)
    pb2, _ = _pullbacks(names, small, "discrete_adjoint", 1e-4)
    assert pb2._native is not None
    pd.testing.assert_series_equal(pb2(cot).unwrap_or_err().gradient, want)


def test_dropping_a_c_tree_pullback_frees_its_tape() -> None:
    """The finalizer of a dropped pullback's tree frees its C tape and handles."""
    import gc  # noqa: PLC0415

    pb, _ = _pullbacks(["light"], NATIVE, "discrete_adjoint", 1e-4)
    assert pb._native is not None
    tape = pb._native._tape
    assert tape.live
    assert tape.handles
    del pb
    gc.collect()
    assert tape.id == -1
    assert tape.handles == []


def test_c_tree_pullbacks_keep_their_own_tapes() -> None:
    """Live pullbacks pull back without re-running their forward; after `release`
    they re-run it, to the same gradient."""
    from mxlpy.adjoint_sensitivities._native_tree import NativeTree  # noqa: PLC0415

    pbs = [_pullbacks([n], NATIVE, "discrete_adjoint", 1e-4)[0] for n in LEAVES[:3]]
    assert all(pb._native is not None for pb in pbs)
    assert len({pb._native._tape.id for pb in pbs}) == len(pbs)
    cots = [_cotangents(pb.simulated) for pb in pbs]
    before = NativeTree.reforwards
    # interleaved: each backward reads its own tape, not the last one recorded
    first = [pb(c).unwrap_or_err().gradient for pb, c in zip(pbs, cots, strict=True)]
    second = [pb(c).unwrap_or_err().gradient for pb, c in zip(pbs, cots, strict=True)]
    assert NativeTree.reforwards == before
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_series_equal(a, b, rtol=0, atol=0)
    for pb in pbs:
        pb._native.release()
        assert not pb._native._tape.live
    again = [pb(c).unwrap_or_err().gradient for pb, c in zip(pbs, cots, strict=True)]
    assert NativeTree.reforwards == before + len(pbs)
    for a, b in zip(again, first, strict=True):
        # max |a - b| / max |b|
        assert _rel(a, b) <= 1e-12


def test_c_tree_tapes_die_with_a_rebuilt_wasm_runtime() -> None:
    """A trap's rebuilt runtime lost every tape: the tree re-runs its forward,
    and nothing of the old instance is freed into the new one."""
    from mxlpy.adjoint_sensitivities._native_tree import NativeTree  # noqa: PLC0415
    from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

    pytest.importorskip("wasmtime")
    wasm = functools.partial(NATIVE, backend="wasm")
    pb, _ = _pullbacks(["light"], wasm, "discrete_adjoint", 1e-4)
    assert pb._native is not None
    assert pb._native.backend == "wasm"
    cot = _cotangents(pb.simulated)
    want = pb(cot).unwrap_or_err().gradient
    _runtime().rebuild()
    tape = pb._native._tape
    assert not tape.live
    before = NativeTree.reforwards
    got = pb(cot).unwrap_or_err().gradient
    assert NativeTree.reforwards == before + 1
    # max |got - want| / max |want|
    assert _rel(got, want) <= 1e-12
    assert tape.live
    _runtime().rebuild()
    pb._native.release()  # stale: frees nothing into the new instance
    assert tape.id == -1
    assert tape.handles == []


def _assigned(*, computed: bool) -> Model:
    """x0 = k a + 0.1 (an initial assignment), with `computed` k2 = 2 k as well."""
    from mxlpy.types import InitialAssignment  # noqa: PLC0415

    m = Model()
    m.add_parameters({"k": 1.0, "a": 0.7, "kd": 0.4})
    if computed:
        m.add_parameter("k2", InitialAssignment(fn=lambda k: 2 * k, args=["k"]))
    else:
        m.add_parameter("k2", 2.0)
    m.add_variable("x", InitialAssignment(fn=lambda k, a: k * a + 0.1, args=["k", "a"]))
    m.add_variable("y", 0.2)
    m.add_reaction(
        "v1", lambda kd, x: kd * x, args=["kd", "x"], stoichiometry={"x": -1, "y": 1}
    )
    m.add_reaction(
        "v2", lambda k2, y: 0.1 * k2 * y, args=["k2", "y"], stoichiometry={"y": -1}
    )
    return m


_TWO_A = {"type": "Mul", "children": [_name("param.a"), {"type": "Num", "value": 2}]}
_RUN = {"kind": "timeCourse", "tEval": [0.0, 0.5, 1.0, 2.0]}
_SETS: dict[str, dict[str, Any]] = {
    # a root's SetValues initialises: x0 and k2 read the set k
    "root-constant": {"s": {"parameters": {"k": 2.0}, "simulate": _RUN}},
    "root-expression": {"s": {"parameters": {"k": _TWO_A}, "simulate": _RUN}},
    # a `from` child's doesn't: only k2 reads it
    "child-expression": {
        "r": {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}},
        "s": {"from": "r", "parameters": {"k": _TWO_A}, "simulate": _RUN},
    },
}


@pytest.mark.parametrize("computed", [False, True], ids=["plain", "computed"])
@pytest.mark.parametrize("case", list(_SETS))
@pytest.mark.parametrize(
    ("integrator", "method", "displacement"),
    [
        (SCIPY, "adjoint", 1e-5),
        (SCIPY, "forward", 1e-5),
        (NATIVE, "discrete_adjoint", 1e-4),
    ],
    ids=["scipy-adjoint", "scipy-forward", "native-discrete"],
)
def test_set_parameter_read_by_initial_assignments(
    integrator: Any,
    method: str,
    displacement: float,
    case: str,
    computed: bool,  # noqa: FBT001
) -> None:
    """A set parameter's initial assignments differentiate through its value.

    A set k overrides θ_k (no direct term, also for k in wrt), and an
    expression set k = 2a passes d x0 / dk and d k2 / dk on to a. Without
    `computed` the native root runs in C (its root seeds come from the
    Python VJP of the leading SetValues).
    """
    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": _SETS[case]}]}
    )
    chosen = {"s": a.scenarios["s"]}
    wrt = ["k", "a", "kd"]

    def pullback(method: str, **kwargs: Any) -> Any:
        return adjoint_sensitivities.scenario_pullback(
            _assigned(computed=computed),
            chosen,
            {"s": None},
            wrt,
            columns=["x", "y"],
            integrator=integrator,
            method=method,  # type: ignore[arg-type]
            **kwargs,
        ).unwrap_or_err()

    pb = pullback(method)
    fd = pullback("finite_difference", displacement=displacement)
    if method == "discrete_adjoint" and not computed and case.startswith("root"):
        assert pb._native is not None
    cot = _cotangents(pb.simulated)
    got = pb(cot).unwrap_or_err().gradient
    want = fd(cot).unwrap_or_err().gradient
    assert _rel(got, want) < 1e-5


def test_scenario_pullback_recomputes_initial_assignments_of_set_parameters() -> None:
    """k2 = 2 k follows a root's k = 2a, as in `analysis` (not the checkpoint's k2)."""
    from mxlpy.analysis import _conditions  # noqa: PLC0415
    from mxlpy.runners import default_runner  # noqa: PLC0415

    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [{"id": "a", "scenarios": _SETS["root-expression"]}],
        }
    )
    s = a.scenarios["s"]
    times = np.array(_RUN["tEval"])
    want = (
        _conditions.simulate(
            _assigned(computed=True), s, times, default_runner(_assigned(computed=True))
        )
        .unwrap_or_err()
        .get_variables()[["x", "y"]]
    )
    pb = adjoint_sensitivities.scenario_pullback(
        _assigned(computed=True), {"s": s}, {"s": None}, ["a"], columns=["x", "y"],
        integrator=SCIPY,
    ).unwrap_or_err()  # fmt: skip
    np.testing.assert_allclose(np.asarray(pb.simulated["s"]), want, rtol=1e-6)
