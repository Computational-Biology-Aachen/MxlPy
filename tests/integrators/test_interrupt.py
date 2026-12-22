# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""A `CancelToken` stops a simulation that is still running (`_native.interrupt`).

The model is an undamped oscillator over a time span no solver finishes: a
solve either stops at the cancellation or uses up its step limit, far later.
"""

from __future__ import annotations

import threading
import time
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    Model,
    Simulator,
    adjoint_sensitivities,
    analysis,
    fit,
    forward_sensitivities,
)
from mxlpy.adjoint_sensitivities import _discrete
from mxlpy.adjoint_sensitivities._native_tree import NativeTree
from mxlpy.analysis import _native_tree, _ops
from mxlpy.analysis._ops import Edit, Emit, IntegrateTo, Restart, SetValues, TreeNode
from mxlpy.analysis._spec import Scenario
from mxlpy.integrators import Scipy
from mxlpy.lab._core import time_limit
from mxlpy.parallel import Cancelled, CancelToken, _active_token

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

pytest.importorskip("mxlpy.integrators.int_native")

from mxlpy.integrators import int_native
from mxlpy.integrators._native import interrupt
from mxlpy.integrators._native.backends import problem
from mxlpy.integrators.int_native import _LOCK, Native

FOREVER = 1e12
METHODS = ["Radau", "LSODA", "CVODE_BDF", "CVODE_Adams"]
# A solver step takes microseconds, while each solve below runs for several times
# this long if nothing stops it: one that finishes or fails by itself is too late
SOON = 1.0


@pytest.fixture(params=["llvm", "wasm"])
def backend(request: pytest.FixtureRequest) -> str:
    if problem(request.param) is not None:
        pytest.skip(f"Native's {request.param} backend isn't installed")
    return str(request.param)


def _native(backend: str, method: str = "Radau", **kwargs: Any) -> Any:
    return partial(Native, backend=backend, method=method, nmax=20_000_000, **kwargs)


def _oscillator(copies: int = 0) -> Model:
    """x'' = -w^2 x, with `copies` more oscillators making a step more expensive."""
    m = Model()
    m.add_parameters({"w": 1.0})
    m.add_variables({"x": 1.0, "y": 0.0})
    m.add_reaction("v1", lambda w, y: w * y, args=["w", "y"], stoichiometry={"x": 1})
    m.add_reaction("v2", lambda w, x: w * x, args=["w", "x"], stoichiometry={"y": -1})
    for i in range(copies):
        x, y = f"x{i}", f"y{i}"
        m.add_variables({x: 1.0, y: 0.0})
        m.add_reaction(f"a{i}", lambda w, y: w * y, args=["w", y], stoichiometry={x: 1})
        m.add_reaction(
            f"b{i}", lambda w, x: w * x, args=["w", x], stoichiometry={y: -1}
        )
    return m


def _stops(run: Callable[[], Any], *, native: bool = True) -> None:
    """`run` raises `Cancelled` soon after a cancellation during a solve.

    Another thread cancels 0.1 s after the first compiled solve has started
    (`native`), or 0.3 s after the start: never while compiling, where `Cancelled`
    would prove nothing.
    """
    token = CancelToken()
    cancelled_at: list[float] = []
    done = threading.Event()

    def cancel() -> None:
        while native and not interrupt._RUNNING:
            if done.wait(0.002):
                return
        done.wait(0.1 if native else 0.3)
        if not native or interrupt._RUNNING:
            cancelled_at.append(time.monotonic())
        token.cancel()

    thread = threading.Thread(target=cancel)
    thread.start()
    try:
        with token, pytest.raises(Cancelled):
            run()
        took = time.monotonic() - cancelled_at[0]
    finally:
        done.set()
        thread.join()
    assert took < SOON
    # nothing left behind for the next solve
    assert token._flags == []
    assert interrupt._RUNNING == []


def _simulate(integrator: Any, t_end: float = 10.0) -> pd.DataFrame:
    sim = Simulator(_oscillator(), integrator=integrator).simulate(t_end, steps=5)
    return sim.get_result().unwrap_or_err().variables


@pytest.mark.parametrize("method", METHODS)
def test_native_simulation(backend: str, method: str) -> None:
    integrator = _native(backend, method)
    before = _simulate(integrator)
    _stops(lambda: _simulate(integrator, FOREVER))
    # the library works as before, without and with a token
    pd.testing.assert_frame_equal(_simulate(integrator), before, check_exact=True)
    with CancelToken():
        pd.testing.assert_frame_equal(_simulate(integrator), before, check_exact=True)


def test_native_steady_state(backend: str) -> None:
    def run() -> None:
        Simulator(
            _oscillator(copies=10), integrator=_native(backend)
        ).simulate_to_steady_state()

    _stops(run)


@pytest.mark.parametrize("method", METHODS)
def test_native_forward_sensitivities(backend: str, method: str) -> None:
    _stops(
        lambda: forward_sensitivities.time_course(
            _oscillator(),
            [FOREVER],
            ["w"],
            integrator=_native(backend, method),
            method="forward",
        )
    )


@pytest.mark.parametrize("kind", ["adjoint", "discrete_adjoint"])
@pytest.mark.parametrize("method", METHODS)
def test_native_adjoints(backend: str, method: str, kind: Any) -> None:
    w = pd.DataFrame({"x": [1.0]}, index=[FOREVER])
    _stops(
        lambda: adjoint_sensitivities.time_course(
            _oscillator(),
            w,
            ["w"],
            integrator=_native(backend, method),
            method=kind,
        )
    )


def _tree(integrator: Any, t_end: float) -> pd.DataFrame:
    node = TreeNode(
        Scenario(name="a"),
        [
            Edit(()),
            SetValues(initialise=True),
            Restart(),
            IntegrateTo(t_end, steps=2),
            Emit("a"),
        ],
    )
    ex = _ops.Executor(_oscillator(), lambda _: integrator)
    frame = ex.execute([node], {"a"})["a"]
    assert frame is not None
    return frame


def test_native_op_tree(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    call_tree = _native_tree.call_tree

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return call_tree(*args, **kwargs)

    monkeypatch.setattr(_native_tree, "call_tree", spy)
    integrator = _native(backend)
    before = _tree(integrator, 10.0)
    _stops(lambda: _tree(integrator, FOREVER))
    pd.testing.assert_frame_equal(_tree(integrator, 10.0), before, check_exact=True)
    assert len(calls) == 3  # all in C


def _pullback(integrator: Any, t_end: float) -> Any:
    simulate = {"kind": "timeCourse", "tEval": [0.0, t_end]}
    spec = {"id": "a", "scenarios": {"s": {"simulate": simulate}}}
    [a] = analysis.from_file({"kind": "analysis", "analyses": [spec]})
    return adjoint_sensitivities.scenario_pullback(
        _oscillator(),
        a.scenarios,
        {"s": None},
        ["w"],
        columns=["x"],
        integrator=integrator,
        method="discrete_adjoint",
    )


def test_native_taped_op_tree(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    tapes: list[Any] = []
    forward = NativeTree.forward

    def spy(self: NativeTree) -> Any:
        try:
            return forward(self)
        finally:
            tapes.append(self._tape)

    monkeypatch.setattr(NativeTree, "forward", spy)
    _stops(lambda: _pullback(_native(backend), FOREVER))
    # the interrupted run's tape and handles are freed
    assert [(t.id, t.handles) for t in tapes] == [(-1, [])]
    assert _pullback(_native(backend), 1.0).unwrap_or_err() is not None
    assert len(tapes) == 2


def test_native_fit_inside_one_evaluation(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(int_native, "_pick_backend", lambda: backend)
    # C gives up a solve after 500 000 steps, which take long enough for this model
    data = pd.DataFrame({"x": [0.5, 0.1]}, index=[1.0, FOREVER])
    _stops(
        lambda: fit.time_course(
            _oscillator(copies=10),
            p0={"w": 1.1},
            data=data,
            minimizer=fit.LeastSquaresMinimizer(method="lm", backend="native"),
        )
    )


@pytest.mark.parametrize("integrator", [Scipy, partial(Scipy, method="Radau")])
def test_scipy(integrator: Any) -> None:
    before = _simulate(integrator)
    _stops(lambda: _simulate(integrator, 1e6), native=False)
    pd.testing.assert_frame_equal(_simulate(integrator), before, check_exact=True)


def test_sundials() -> None:
    pytest.importorskip("sundials4py")
    from mxlpy.integrators import Sundials  # noqa: PLC0415

    integrator = partial(Sundials, maxsteps=2_000_000_000)
    before = _simulate(integrator)
    _stops(lambda: _simulate(integrator, FOREVER), native=False)
    pd.testing.assert_frame_equal(_simulate(integrator), before, check_exact=True)


def test_assimulo() -> None:
    pytest.importorskip("assimulo")
    from mxlpy.integrators import Assimulo  # noqa: PLC0415

    before = _simulate(Assimulo)
    _stops(lambda: _simulate(Assimulo, 1e7), native=False)
    pd.testing.assert_frame_equal(_simulate(Assimulo), before, check_exact=True)


def test_time_limit_ends_a_hanging_simulation(backend: str) -> None:
    start = time.monotonic()
    with pytest.raises(Cancelled), time_limit(0.3) as expired:
        _simulate(_native(backend), FOREVER)
    assert expired()
    assert time.monotonic() - start < 0.3 + SOON


# The flag's life cycle ########################################################


@pytest.fixture
def solve(backend: str) -> Iterator[Callable[[], bool]]:
    """Runs a short solve under Native's lock; whether it finished."""
    native = _native(backend)(_oscillator(), (1.0, 0.0))

    def run() -> bool:
        return native._solve(np.array([0.0, 1.0])) is not None

    assert run()
    yield run
    assert interrupt._flag(backend)[0].value == 0
    assert run()


def test_a_cancelled_token_starts_no_solve(solve: Callable[[], bool]) -> None:
    token = CancelToken()
    token.cancel()
    with token, pytest.raises(Cancelled):
        solve()
    token.reset()
    with token:
        assert solve()


def test_a_reset_doesnt_hide_the_interruption(
    backend: str, solve: Callable[[], bool]
) -> None:
    """The solver was stopped, so its result can't be used, whatever the token says now."""
    assert solve()
    token = CancelToken()
    with token, _LOCK, pytest.raises(Cancelled), interrupt.interruptible(backend):  # noqa: PT012
        token.cancel()
        token.reset()


def test_a_late_cancel_leaves_the_next_solve_alone(
    backend: str, solve: Callable[[], bool]
) -> None:
    token = CancelToken()
    with token, _LOCK, interrupt.interruptible(backend):
        pass
    token.cancel()
    assert interrupt._flag(backend)[0].value == 0
    assert solve()
    with CancelToken():
        assert solve()


def test_cancelled_replaces_the_blocks_exception(
    backend: str, solve: Callable[[], bool]
) -> None:
    assert solve()
    token = CancelToken()
    with (  # noqa: PT012
        token,
        _LOCK,
        pytest.raises(Cancelled),
        interrupt.interruptible(backend),
    ):
        token.cancel()
        msg = "what the caller made of the solver's code"
        raise RuntimeError(msg)


def test_an_enclosing_solve_still_stops(
    backend: str, solve: Callable[[], bool]
) -> None:
    """A solve nested in another (a fit's host condition) under its own token."""
    outer, inner = CancelToken(), CancelToken()
    flag = interrupt._flag(backend)[0]
    with outer, _LOCK, pytest.raises(Cancelled):  # noqa: PT012, SIM117
        with interrupt.interruptible(backend):
            with inner:
                assert solve()
                assert flag.value == 0
                with pytest.raises(Cancelled), interrupt.interruptible(backend):
                    outer.cancel()
            assert _active_token() is outer
            assert flag.value == 1


def test_nested_solves_on_both_backends_reset_both_flags() -> None:
    if problem("llvm") is not None or problem("wasm") is not None:
        pytest.skip("needs both backends")
    with CancelToken() as token, _LOCK, pytest.raises(Cancelled):  # noqa: SIM117
        with interrupt.interruptible("llvm"), interrupt.interruptible("wasm"):
            token.cancel()
    assert interrupt._RUNNING == []
    for name in ("llvm", "wasm"):
        assert interrupt._flag(name)[0].value == 0
        _simulate(_native(name))


@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_discrete_backward_stops(
    backend: str, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backward sweep polls the flag, and the tape can be used again."""
    pullback = adjoint_sensitivities.time_course_pullback(
        _oscillator(),
        [1.0, 100.0],
        ["w"],
        columns=["x"],
        integrator=_native(backend, method),
        method="discrete_adjoint",
    ).unwrap_or_err()
    w = pd.DataFrame({"x": [1.0, 1.0]}, index=[1.0, 100.0])
    before = pullback(w).unwrap_or_err().gradient

    token = CancelToken()
    library = _discrete._backend(backend)
    backward, codes = library.backward, []

    def cancelled(*args: Any, **kwargs: Any) -> int:
        token.cancel()
        codes.append(backward(*args, **kwargs))
        return codes[-1]

    with monkeypatch.context() as mp:
        mp.setattr(library, "backward", cancelled)
        with token, pytest.raises(Cancelled):
            pullback(w)
    assert codes == [-97]
    pd.testing.assert_series_equal(
        pullback(w).unwrap_or_err().gradient, before, check_exact=True
    )


def test_a_cancel_after_a_wasm_trap_writes_to_no_dead_memory() -> None:
    if problem("wasm") is not None:
        pytest.skip("wasm backend not installed")
    from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

    token = CancelToken()
    with token, _LOCK, pytest.raises(Cancelled), interrupt.interruptible("wasm"):  # noqa: PT012
        _runtime().rebuild()
        token.cancel()
    assert interrupt._flag("wasm")[0].value == 0
    assert len(_simulate(_native("wasm"))) > 0


def test_wasm_flag_survives_memory_growth() -> None:
    if problem("wasm") is not None:
        pytest.skip("wasm backend not installed")
    from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

    rt = _runtime()
    flag, keep = interrupt._flag("wasm")
    size = rt.memory.data_len(rt.store)
    ptr = rt.malloc(size // 8 + 1)
    try:
        assert rt.memory.data_len(rt.store) > size
        flag.value = 1
        assert interrupt._flag("wasm")[0].value == 1
    finally:
        flag.value = 0
        rt.free(ptr)
    del keep


def test_cancelled_discrete_forward_frees_its_tape(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancellation right after the solve: no `Tape` owns the handle yet."""
    token = CancelToken()
    library = _discrete._backend(backend)
    handles, freed = [], []
    forward, free = library.forward, library.free

    def finished(*args: Any) -> Any:
        rc, handle = forward(*args)
        assert rc == 0
        handles.append(handle)
        token.cancel()
        return rc, handle

    monkeypatch.setattr(library, "forward", finished)
    monkeypatch.setattr(library, "free", lambda h: (freed.append(h), free(h)))
    with token, pytest.raises(Cancelled):
        adjoint_sensitivities.time_course(
            _oscillator(),
            pd.DataFrame({"x": [1.0]}, index=[1.0]),
            ["w"],
            integrator=_native(backend),
            method="discrete_adjoint",
        )
    assert handles
    assert freed == handles
