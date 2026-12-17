# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Reusable pools, cancellation and workers dying with their parent (#281)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from mxlpy import Model, fit, parallel
from mxlpy.parallel import (
    Cancelled,
    CancelToken,
    Pool,
    _executor_scope,
    _reusing,
    parallelise,
    parallelise_keyless,
)

if TYPE_CHECKING:
    from pathlib import Path


def _pid(_: object) -> int:
    return os.getpid()


def _sleep(seconds: float) -> float:
    time.sleep(seconds)
    return seconds


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        # os.kill(pid, 0) would terminate the process on Windows
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        query_limited_information, still_active = 0x1000, 259
        handle = kernel32.OpenProcess(query_limited_information, False, pid)  # noqa: FBT003
        if not handle:
            # Only an unknown pid means the process is gone, not e.g. access denied
            error_invalid_parameter = 87
            return kernel32.GetLastError() != error_invalid_parameter
        try:
            code = ctypes.c_ulong()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # Zombies are dead, they only wait for their (dead) parent's reaping
    try:
        with open(f"/proc/{pid}/stat") as f:  # noqa: PTH123
            return f.read().split()[2] != "Z"
    except OSError:
        return True


def _wait_dead(pids: list[int], seconds: float) -> list[int]:
    deadline = time.monotonic() + seconds
    while (alive := [p for p in pids if _alive(p)]) and time.monotonic() < deadline:
        time.sleep(0.1)
    return alive


def test_pool_reuses_its_workers_across_calls() -> None:
    with Pool(max_workers=2) as pool:
        a = set(parallelise_keyless(_pid, range(8), disable_tqdm=True))
        b = set(parallelise_keyless(_pid, range(8), disable_tqdm=True))
        assert b <= a  # same workers (one may do all the work)
        assert len(a) <= 2
        assert parallel._ACTIVE_POOL.get() is pool
    assert parallel._ACTIVE_POOL.get() is None
    assert "idle" in repr(pool)


def test_pool_ignores_max_workers_of_calls() -> None:
    with Pool(max_workers=1):
        pids = parallelise(
            _pid, [(i, i) for i in range(6)], max_workers=4, disable_tqdm=True
        )
    assert len({p for _, p in pids}) == 1


def test_pool_restarts_when_worker_state_changes() -> None:
    version = [0]
    entry = parallel._WorkerState(
        export=lambda: None, install=lambda _: None, version=lambda: version[0]
    )
    parallel._WORKER_STATE.append(entry)
    try:
        with Pool(max_workers=1):
            a = parallelise_keyless(_pid, [0], disable_tqdm=True)
            version[0] = 1
            b = parallelise_keyless(_pid, [0], disable_tqdm=True)
            c = parallelise_keyless(_pid, [0], disable_tqdm=True)
    finally:
        parallel._WORKER_STATE.remove(entry)
    assert a != b
    assert b == c


def test_timeout_in_pool_kills_and_respawns_workers() -> None:
    with Pool(max_workers=1):
        before = parallelise_keyless(_pid, [0], disable_tqdm=True)
        assert parallelise_keyless(_sleep, [30.0], timeout=0.5, disable_tqdm=True) == []
        t0 = time.monotonic()
        after = parallelise_keyless(_pid, [0], disable_tqdm=True)
        # The hung worker doesn't block the pool
        assert time.monotonic() - t0 < 20
    assert before != after
    assert _wait_dead(before, 10) == []


def test_reusing_opens_a_pool_only_without_an_active_one() -> None:
    with _reusing(2) as inner:
        assert parallel._ACTIVE_POOL.get() is inner
    assert parallel._ACTIVE_POOL.get() is None
    with Pool(1) as outer, _reusing(4) as inner:
        assert inner is outer
        assert parallel._ACTIVE_POOL.get() is outer


def test_cancel_stops_parallelise_and_kills_workers() -> None:
    token = CancelToken()
    with Pool(max_workers=2):
        pids = parallelise_keyless(_pid, range(4), disable_tqdm=True)
        threading.Timer(0.5, token.cancel).start()
        t0 = time.monotonic()
        with pytest.raises(Cancelled), token:
            parallelise_keyless(_sleep, [30.0, 30.0], disable_tqdm=True)
        assert time.monotonic() - t0 < 10
        token.reset()
        with token:
            assert parallelise_keyless(_sleep, [0.0], disable_tqdm=True) == [0.0]
    assert _wait_dead(pids, 10) == []


def test_cancel_stops_serial_work() -> None:
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled), token:
        parallelise_keyless(_sleep, [0.0], parallel=False)
    assert token.cancelled
    assert parallel._ACTIVE_TOKEN.get() is None


def test_cancelled_is_not_an_exception() -> None:
    assert not issubclass(Cancelled, Exception)


def _submit_and_fail() -> None:
    with _executor_scope() as ex:
        ex.submit(_sleep, 30.0)
        raise Cancelled


def test_executor_scope_kills_pool_workers_on_errors() -> None:
    with Pool(max_workers=1) as pool:
        pids = parallelise_keyless(_pid, [0], disable_tqdm=True)
        with pytest.raises(Cancelled):
            _submit_and_fail()
        assert "idle" in repr(pool)
    assert _wait_dead(pids, 10) == []


def _decay() -> tuple[Model, pd.DataFrame]:
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    )
    t = np.linspace(0, 5, 20)
    return model, pd.DataFrame({"x": np.exp(-0.5 * t)}, index=t)


def test_cancel_stops_a_fit_at_its_next_evaluation() -> None:
    model, data = _decay()
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled), token:
        fit.time_course(
            model, p0={"k": 2.0}, data=data, minimizer=fit.LocalScipyMinimizer()
        )
    token.reset()
    with token:
        res = fit.time_course(
            model, p0={"k": 2.0}, data=data, minimizer=fit.LocalScipyMinimizer()
        )
    assert res.unwrap_or_err().best_pars["k"] == pytest.approx(0.5, rel=1e-3)


def test_workers_die_with_a_killed_parent(tmp_path: Path) -> None:
    """Kill the parent (SIGKILL, like the OOM killer): no worker survives it."""
    # One file per worker: appends of several processes to one file aren't
    # atomic on Windows, so pids could get lost
    pids = tmp_path / "pids"
    pids.mkdir()
    script = textwrap.dedent(
        f"""
        import os, sys, time
        from mxlpy.parallel import parallelise_keyless

        def work(_):
            open(os.path.join({str(pids)!r}, str(os.getpid())), "w").close()
            time.sleep(60)

        print("ready", flush=True)
        if __name__ == "__main__":
            parallelise_keyless(work, range(3), max_workers=3, disable_tqdm=True)
        """
    )
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True
    )
    try:
        # Below pytest's timeout, so a failure reports the workers it found
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and len(list(pids.iterdir())) < 3:
            time.sleep(0.1)
        workers = [int(p.name) for p in pids.iterdir()]
        assert len(workers) == 3
        proc.kill()  # SIGKILL, TerminateProcess on Windows
        proc.wait(10)
        assert _wait_dead(workers, 10) == []
    finally:
        if proc.poll() is None:
            proc.kill()


def test_pool_grows_with_the_inputs_and_never_shrinks() -> None:
    with Pool(max_workers=3) as pool:
        parallelise_keyless(_pid, [0], disable_tqdm=True)
        assert pool._size == 1
        parallelise_keyless(_pid, range(2), disable_tqdm=True)
        assert pool._size == 2
        parallelise_keyless(_pid, range(10), disable_tqdm=True)
        assert pool._size == 3
        parallelise_keyless(_pid, [0], disable_tqdm=True)
        assert pool._size == 3


def test_tokens_pickle_as_new_tokens() -> None:
    import pickle  # noqa: PLC0415

    token = CancelToken()
    token.cancel()
    copy = pickle.loads(pickle.dumps(token))
    assert isinstance(copy, CancelToken)
    assert not copy.cancelled


def test_tokens_and_pools_can_be_entered_in_several_threads() -> None:
    token = CancelToken()
    pool = Pool(max_workers=1)
    inside = threading.Barrier(2)
    errors: list[BaseException] = []

    def enter() -> None:
        try:
            with token, pool:
                inside.wait(5)
                assert parallel._ACTIVE_POOL.get() is pool
            inside.wait(5)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=enter) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    assert parallel._ACTIVE_POOL.get() is None


def test_pool_keeps_its_size_after_a_restart() -> None:
    with Pool(max_workers=2) as pool:
        parallelise_keyless(_pid, range(2), disable_tqdm=True)
        pool.close()
        parallelise_keyless(_pid, [0], disable_tqdm=True)
        assert pool._size == 2


def test_pooled_entry_points_are_not_wrapped() -> None:
    """A wrapper frame would make their warnings point into mxlpy.parallel."""
    from mxlpy import identify, select  # noqa: PLC0415
    from mxlpy.symbolic.strikepy import strike_goldd  # noqa: PLC0415

    for fn in [
        select.run,
        select.condition_specific,
        identify.profile_likelihood,
        identify.profile_likelihood_2d,
        identify.identifiability_test,
        identify.optima_path,
        identify.prediction_band,
        strike_goldd,
    ]:
        assert not hasattr(fn, "__wrapped__"), fn


def test_workers_start_without_importing_mxlpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Their start-up code is sent by value: importing mxlpy takes ~0.5 s."""
    namespace: dict[str, object] = {}
    exec(  # noqa: S102 (a function pickled by value, like one of a script)
        "import sys\ndef loaded(_):\n    return 'mxlpy' in sys.modules\n", namespace
    )
    loaded = namespace["loaded"]
    loaded.__module__ = "__main__"  # type: ignore[attr-defined]
    monkeypatch.setattr(parallel, "_WORKER_STATE", [])  # no state to install
    assert parallelise_keyless(loaded, [0], disable_tqdm=True) == [False]  # type: ignore[arg-type]
