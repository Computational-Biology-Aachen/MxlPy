# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Parallel Execution Module.

This module provides functions and classes for parallel execution and caching of
computation results. It includes functionality for parallel processing and result
caching using multiprocessing and pickle.

Classes:
    Cache: Cache class for storing and retrieving computation results.
    Pool: Process pool reused by every `parallelise` inside its `with` block.
    CancelToken: Stops parallel work and fits from another thread.

Functions:
    parallelise: Execute a function in parallel over a collection of inputs.

Workers exit when the process that started them dies, also if it is killed
(SIGKILL, out of memory), so they never outlive it as orphans.

Examples
--------
    >>> with parallel.Pool(max_workers=4):       # one pool for all calls
    ...     res = select.run(space, data, p0, loss_fn=loss)
    >>> token = parallel.CancelToken()
    >>> with token:                               # token.cancel() from another
    ...     fit.time_course(model, p0, data)      # thread raises Cancelled

"""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import functools
import hashlib
import json
import os
import pickle
import sys
import threading
import time
import weakref
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

from loky import ProcessPoolExecutor, cpu_count
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Hashable, Iterator
    from concurrent.futures import Future
    from types import TracebackType

__all__ = [
    "Cache",
    "CancelToken",
    "Cancelled",
    "Pool",
    "content_hash",
    "parallelise",
    "parallelise_keyless",
]


@dataclass(frozen=True, slots=True)
class _WorkerState:
    export: Callable[[], Any]
    install: Callable[[Any], None]
    version: Callable[[], Hashable] | None


_WORKER_STATE: list[_WorkerState] = []


def register_worker_state(
    export: Callable[[], Any],
    install: Callable[[Any], None],
    *,
    version: Callable[[], Hashable] | None = None,
) -> None:
    """Send state of this process to every worker that `parallelise` starts.

    `export` runs before a pool starts and returns the state, or None if there is
    none. Each worker passes it to `install` when it starts. Both have to be
    module-level functions, so that workers can unpickle them.

    A reused `Pool` restarts its workers when the state changed since they
    started: `version` returns a cheap fingerprint of it (by default the
    exported state itself is compared).
    """
    _WORKER_STATE.append(_WorkerState(export, install, version))


def _state_versions() -> tuple[Any, ...]:
    return tuple(
        s.export() if s.version is None else s.version() for s in _WORKER_STATE
    )


# Seconds between checks of a worker whether its parent is still alive
_WATCHDOG_INTERVAL = 0.5


def _watch_parent(parent: int) -> None:
    """Exit as soon as the parent process is gone.

    POSIX re-parents orphans (to init or a subreaper); Windows keeps the
    parent id, so there the worker waits on a handle of the parent process.
    """
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        synchronize, infinite = 0x00100000, 0xFFFFFFFF
        handle = kernel32.OpenProcess(synchronize, False, parent)  # noqa: FBT003
        if handle:
            kernel32.WaitForSingleObject(handle, infinite)
        os._exit(1)
    while True:
        if os.getppid() != parent:
            os._exit(1)
        threading.Event().wait(_WATCHDOG_INTERVAL)


def _init_worker(parent: int, states: list[tuple[Callable[[Any], None], Any]]) -> None:
    """Start the parent watchdog and install the parent's state.

    A thread instead of Linux' PR_SET_PDEATHSIG, which fires when the
    *thread* that started the worker ends: pools are used from short-lived
    threads, e.g. the lab's driver.
    """
    if sys.platform != "win32" and os.getppid() != parent:
        os._exit(1)
    threading.Thread(
        target=_watch_parent, args=(parent,), daemon=True, name="mxlpy-watchdog"
    ).start()
    for install, state in states:
        install(state)


# Rough memory of a worker: importing mxlpy alone takes ~120 MiB, plus the
# model and its results
_WORKER_MEMORY = 256 * 2**20


def _cgroup_headroom() -> int | None:
    """Memory left before the tightest cgroup v2 limit of this process (Linux).

    Limits can be set on any ancestor, e.g. a systemd slice of the session.
    """
    try:
        with open("/proc/self/cgroup") as f:  # noqa: PTH123
            path = next(
                line.split(":", 2)[2].strip() for line in f if line.startswith("0::")
            )
    except (OSError, StopIteration):
        return None
    root = Path("/sys/fs/cgroup")
    headroom = None
    for directory in [root / path.lstrip("/"), *(root / path.lstrip("/")).parents]:
        if directory == root.parent:
            break
        try:
            limit = (directory / "memory.max").read_text().strip()
            current = int((directory / "memory.current").read_text())
        except (OSError, ValueError):
            continue
        if limit != "max":
            left = int(limit) - current
            headroom = left if headroom is None else min(headroom, left)
    return headroom


def _available_memory() -> int | None:
    """Memory available for new processes (Linux), None if unknown."""
    available = None
    try:
        with open("/proc/meminfo") as f:  # noqa: PTH123
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if (headroom := _cgroup_headroom()) is not None:
        available = headroom if available is None else min(available, headroom)
    return available


def _n_workers(max_workers: int | None, n_inputs: int | None) -> int:
    """Number of workers for `n_inputs` inputs (None for any number).

    Without `max_workers`, as many as there are inputs, CPUs available to
    this process (affinity, cgroup CPU quotas and the LOKY_MAX_CPU_COUNT
    environment variable, see `loky.cpu_count`) and workers fitting into the
    available memory (Linux), whichever is smallest.
    """
    if max_workers is None:
        max_workers = cpu_count()
        if (memory := _available_memory()) is not None:
            max_workers = min(max_workers, memory // _WORKER_MEMORY)
    if n_inputs is not None:
        max_workers = min(max_workers, n_inputs)
    return max(1, max_workers)


# Executors still running, shut down at interpreter exit
_EXECUTORS: weakref.WeakSet[ProcessPoolExecutor] = weakref.WeakSet()


@atexit.register
def _shutdown_executors() -> None:
    for executor in list(_EXECUTORS):
        executor.shutdown(wait=False, kill_workers=True)


def _executor(_pool_size: int) -> ProcessPoolExecutor:
    """Process pool whose workers die with this process."""
    states = [
        (s.install, state) for s in _WORKER_STATE if (state := s.export()) is not None
    ]
    executor = ProcessPoolExecutor(
        max_workers=_pool_size,
        initializer=_init_worker,
        initargs=(os.getpid(), states),
    )
    _EXECUTORS.add(executor)
    return executor


def _kill(executor: ProcessPoolExecutor) -> None:
    executor.shutdown(wait=False, kill_workers=True)
    _EXECUTORS.discard(executor)


class Cancelled(BaseException):
    """Raised where a cancelled `CancelToken` is checked.

    A `BaseException` like `KeyboardInterrupt`, so that it isn't turned into a
    failed fit by code catching `Exception`.
    """


_ACTIVE_TOKEN: ContextVar[CancelToken | None] = ContextVar(
    "mxlpy_cancel_token", default=None
)
_ACTIVE_POOL: ContextVar[Pool | None] = ContextVar("mxlpy_pool", default=None)


class _Ambient:
    """Object made active by `with obj:` via a context variable.

    Entering the same object in several threads (or nested) is fine: every
    thread keeps its own stack of context-variable resets.
    """

    _var: ContextVar[Any]

    def __init__(self) -> None:
        """No `with` block entered yet."""
        self._scopes: dict[int, list[Any]] = {}
        self._scope_lock = threading.Lock()

    def _enter(self) -> None:
        reset = self._var.set(self)
        with self._scope_lock:
            self._scopes.setdefault(threading.get_ident(), []).append(reset)

    def _exit(self) -> bool:
        """Leave the innermost block of this thread; whether none is left at all."""
        with self._scope_lock:
            stack = self._scopes[threading.get_ident()]
            reset = stack.pop()
            if not stack:
                del self._scopes[threading.get_ident()]
            last = not self._scopes
        self._var.reset(reset)
        return last


class CancelToken(_Ambient):
    """Stops parallel work and fits from another thread.

    Inside `with token:`, `parallelise` and every evaluation of a fit's
    objective raise `Cancelled` once `cancel` was called (from any thread).
    Workers of a running `parallelise` are killed; a reused `Pool` starts
    new ones when needed.

    Examples
    --------
        >>> token = CancelToken()
        >>> threading.Timer(10, token.cancel).start()
        >>> with token:
        ...     fit.time_course(model, p0, data)  # raises Cancelled after 10 s

    """

    _var = _ACTIVE_TOKEN

    def __init__(self) -> None:
        """Token that isn't cancelled yet."""
        super().__init__()
        self._event = threading.Event()

    def __reduce__(self) -> tuple[type[CancelToken], tuple[()]]:
        """Pickle as a new token: workers never see a cancellation, they are killed."""
        return (CancelToken, ())

    def cancel(self) -> None:
        """Cancel the work running inside `with self:` (thread-safe)."""
        self._event.set()

    def reset(self) -> None:
        """Allow new work after a cancellation."""
        self._event.clear()

    @property
    def cancelled(self) -> bool:
        """Whether `cancel` was called (and not `reset` since)."""
        return self._event.is_set()

    def check(self) -> None:
        """Raise `Cancelled` if the token was cancelled."""
        if self._event.is_set():
            raise Cancelled

    def __enter__(self) -> Self:
        """Make this the token checked by the work inside the block."""
        self._enter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Restore the previous token."""
        self._exit()


def _check_cancelled() -> None:
    """Raise `Cancelled` if the active `CancelToken` was cancelled."""
    if (token := _ACTIVE_TOKEN.get()) is not None:
        token.check()


def _active_token() -> CancelToken | None:
    """The `CancelToken` of the innermost `with token:` block, if any."""
    return _ACTIVE_TOKEN.get()


class Pool(_Ambient):
    """Process pool reused by every `parallelise` inside its `with` block.

    Starting workers takes about a second and more with large models, so
    analyses calling `parallelise` repeatedly (model selection, profiles,
    the fitting lab) are faster with one pool. Workers start on first use,
    as many as the call needs (up to `max_workers`); the pool grows for
    calls with more inputs and never shrinks. Workers restart when they
    were killed (cancellation, timeouts) or state sent to workers changed
    (e.g. newly compiled models). The `max_workers` of the calls inside are
    ignored.

    The pool is active in the thread entering `with pool:` only (new
    threads don't inherit it). Entering it in several threads shares its
    workers, but a cancellation, timeout or restart in one thread kills the
    tasks of the others too: prefer one pool per thread.

    Examples
    --------
        >>> with Pool(max_workers=4):
        ...     a = select.run(space, data, p0, loss_fn=loss)
        ...     b = identify.profile_likelihood(model, data, p, loss_fn=loss)

    """

    _var = _ACTIVE_POOL

    def __init__(self, max_workers: int | None = None) -> None:
        """Pool of `max_workers` workers.

        By default as many as there are available CPUs and workers fitting
        into the available memory.
        """
        super().__init__()
        self.max_workers = max_workers
        self._executor: ProcessPoolExecutor | None = None
        self._versions: tuple[Any, ...] | None = None
        self._size = 0
        self._lock = threading.Lock()

    def executor(self, n_inputs: int | None = None) -> ProcessPoolExecutor:
        """The running executor, started or restarted if needed.

        The pool grows to the workers `n_inputs` inputs need (None for its
        maximum), restarting its workers, and never shrinks.
        """
        with self._lock:
            versions = _state_versions()
            wanted = max(_n_workers(self.max_workers, n_inputs), self._size)
            executor = self._executor
            if executor is not None and (
                versions != self._versions
                or wanted > self._size
                or executor._flags.broken is not None  # noqa: SLF001 (no public API)
            ):
                _kill(executor)
                executor = None
            if executor is None:
                executor = self._executor = _executor(wanted)
                self._versions = versions
                self._size = wanted
            return executor

    def close(self) -> None:
        """Shut the workers down; the next use starts new ones.

        E.g. to free their memory while the pool waits.
        """
        with self._lock:
            if self._executor is not None:
                _kill(self._executor)
                self._executor = None

    def __enter__(self) -> Self:
        """Use this pool for every `parallelise` inside the block."""
        self._enter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop using the pool and shut it down when leaving the outermost block."""
        if self._exit():
            self.close()

    def __repr__(self) -> str:
        """Size and state."""
        state = "running" if self._executor is not None else "idle"
        return f"Pool(max_workers={self.max_workers!r}, {state})"


@contextlib.contextmanager
def _reusing(max_workers: int | None = None) -> Iterator[Pool]:
    """The active `Pool`, or a new one for the duration of the block.

    For functions calling `parallelise` several times, so they start their
    workers once.
    """
    if (pool := _ACTIVE_POOL.get()) is not None:
        yield pool
        return
    with Pool(max_workers) as pool:
        yield pool


def _pool_scope(
    *, parallel: bool, max_workers: int | None
) -> contextlib.AbstractContextManager[Pool | None]:
    """`_reusing(max_workers)`, or nothing with `parallel=False`.

    For functions calling `parallelise` several times. A `with` block in
    the function, not a decorator, which would make warnings point to it.
    """
    if not parallel:
        return contextlib.nullcontext()
    return _reusing(max_workers)


@contextlib.contextmanager
def _executor_scope(
    max_workers: int | None = None, n_inputs: int | None = None
) -> Iterator[ProcessPoolExecutor]:
    """Executor of the active `Pool`, or a new one killed at the end.

    For code submitting tasks itself instead of via `parallelise`. Workers of
    the active pool are killed if the block raises (e.g. `Cancelled`), as
    they may still run its tasks.
    """
    if (pool := _ACTIVE_POOL.get()) is not None:
        try:
            yield pool.executor(n_inputs)
        except BaseException:
            pool.close()
            raise
        return
    executor = _executor(_n_workers(max_workers, n_inputs))
    try:
        yield executor
    finally:
        _kill(executor)


def _pool_size(max_workers: int | None = None, n_inputs: int | None = None) -> int:
    """Workers `parallelise` uses for `n_inputs` inputs (None for any number).

    Inside a `Pool`, capped by its `max_workers` instead.
    """
    if (pool := _ACTIVE_POOL.get()) is not None:
        return _n_workers(pool.max_workers, n_inputs)
    return _n_workers(max_workers, n_inputs)


# Seconds between checks of the cancel token while waiting for a result
_CANCEL_POLL = 0.1


def _result[T](
    future: Future[T], timeout: float | None, token: CancelToken | None
) -> T:
    """Result of `future`, raising `Cancelled` while waiting if `token` is cancelled."""
    if token is None:
        return future.result(timeout=timeout)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        token.check()
        wait = _CANCEL_POLL
        if deadline is not None:
            wait = min(wait, max(deadline - time.monotonic(), 0.0))
        try:
            return future.result(timeout=wait)
        except FuturesTimeoutError:
            if deadline is not None and time.monotonic() >= deadline:
                raise


def _checked[Tin, Tout](fn: Callable[[Tin], Tout], inp: Tin) -> Tout:
    _check_cancelled()
    return fn(inp)


def _run_all[T](
    submit: Callable[[ProcessPoolExecutor], list[Future[T]]],
    *,
    pool: Pool | None,
    max_workers: int | None,
    n_inputs: int,
    timeout: float | None,
    pbar: tqdm[Any],
) -> list[T]:
    """Submit tasks to the pool (or a new one) and collect finished results.

    Tasks running longer than `timeout` are skipped. Workers of skipped or
    cancelled tasks are killed.
    """
    executor = (
        _executor(_n_workers(max_workers, n_inputs))
        if pool is None
        else pool.executor(n_inputs)
    )
    results: list[T] = []
    clean = False
    try:
        futures = submit(executor)
        token = _ACTIVE_TOKEN.get()
        for future in futures:
            try:
                results.append(_result(future, timeout, token))
            except FuturesTimeoutError:
                future.cancel()
            pbar.update(1)
        clean = not any(f.running() for f in futures)
    finally:
        if pool is None:
            _kill(executor)
        elif not clean:
            pool.close()
    _check_cancelled()
    return results


def _pickle_name(k: Hashable) -> str:
    return f"{k}.p"


def _pickle_load(file: Path) -> Any:
    with file.open("rb") as fp:
        return pickle.load(fp)  # nosec


def _pickle_save(file: Path, data: Any) -> None:
    with file.open("wb") as fp:
        pickle.dump(data, fp)


def _model_bytes(model: Any) -> bytes | None:
    """Canonical bytes of a model builder via its `.mxl.json` form, None for others."""
    from mxlpy import serialize  # noqa: PLC0415 (slow import, only needed here)
    from mxlpy._kinetic_builder import KineticModelBuilder  # noqa: PLC0415
    from mxlpy._ode_builder import OdeModelBuilder  # noqa: PLC0415
    from mxlpy._steady_state_builder import SteadyStateModelBuilder  # noqa: PLC0415

    to_dict: Callable[..., dict[str, Any]]
    if isinstance(model, KineticModelBuilder):
        to_dict = serialize.model_to_dict
    elif isinstance(model, OdeModelBuilder):
        to_dict = serialize.ode_model_to_dict
    elif isinstance(model, SteadyStateModelBuilder):
        to_dict = serialize.steady_state_model_to_dict
    else:
        return None
    try:
        data = to_dict(model, model_id="model")
    except Exception:  # noqa: BLE001 (anything the format can't express)
        return None
    return json.dumps(data, sort_keys=True, default=repr).encode()


def _update_hash(h: Any, obj: Any) -> None:
    """Feed a canonical, type-tagged byte form of `obj` into the hash `h`."""
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    h.update(type(obj).__qualname__.encode() + b"\0")
    if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes)):
        h.update(repr(obj).encode())
    elif isinstance(obj, (list, tuple)):
        h.update(str(len(obj)).encode())
        for i in obj:
            _update_hash(h, i)
    elif isinstance(obj, (set, frozenset)):
        for i in sorted(obj, key=repr):
            _update_hash(h, i)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=repr):
            _update_hash(h, k)
            _update_hash(h, obj[k])
    elif isinstance(obj, pd.DataFrame):
        _update_hash(h, list(obj.index))
        for name in obj.columns:
            _update_hash(h, name)
            _update_hash(h, obj[name].to_numpy())
    elif isinstance(obj, pd.Series):
        _update_hash(h, list(obj.index))
        _update_hash(h, obj.name)
        _update_hash(h, obj.to_numpy())
    elif isinstance(obj, np.ndarray):
        h.update(f"{obj.dtype}{obj.shape}".encode())
        if obj.dtype.hasobject:
            # Object arrays hold pointers, hash their elements instead
            _update_hash(h, obj.ravel().tolist())
        else:
            h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, np.generic):
        h.update(repr(obj.item()).encode())
    elif (model := _model_bytes(obj)) is not None:
        h.update(model)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _update_hash(h, f.name)
            _update_hash(h, getattr(obj, f.name))
    else:
        import dill  # noqa: PLC0415

        h.update(dill.dumps(obj))


def content_hash(*objs: Any) -> str:
    """Stable sha256 hex digest of the contents of `objs`.

    Containers, numbers, strings, numpy arrays and pandas objects are hashed
    by value (independent of dict order). Models are hashed via their
    `.mxl.json` form, so changing e.g. a rate function changes the hash.
    Models the format can't express and other objects are hashed via their
    pickle, which identifies module-level functions by name only.

    Examples
    --------
        >>> content_hash(model, {"k1": 1.0}) == content_hash(model, {"k1": 1.0})
        True

    """
    h = hashlib.sha256()
    for obj in objs:
        _update_hash(h, obj)
    return h.hexdigest()


@dataclass
class Cache:
    """Cache class for storing and retrieving computation results.

    Attributes
    ----------
    tmp_dir
        Directory to store cache files.
    name_fn
        Function to generate file names from keys.
    load_fn
        Function to load data from files.
    save_fn
        Function to save data to files.
    content_hash
        Add a hash of `salt` and the input to every file name, so changed
        inputs are recomputed instead of loaded, e.g. when resuming with
        different settings.
    salt
        Anything else the results depend on, e.g. the model, hashed with
        `content_hash` (only used with `content_hash=True`).

    """

    tmp_dir: Path = Path(".cache")
    name_fn: Callable[[Any], str] = _pickle_name
    load_fn: Callable[[Path], Any] = _pickle_load
    save_fn: Callable[[Path, Any], None] = _pickle_save
    content_hash: bool = False
    salt: Any = None

    def file(self, key: Hashable, value: Any, salt_digest: str = "") -> Path:
        """File of the result for `key` (and `value` with `content_hash`)."""
        file = self.tmp_dir / self.name_fn(key)
        if not self.content_hash:
            return file
        digest = content_hash(salt_digest, value)[:16]
        return file.with_name(f"{file.stem}-{digest}{file.suffix}")


def _load_or_run[K: Hashable, Tin, Tout](
    inp: tuple[K, Tin],
    fn: Callable[[Tin], Tout],
    cache: Cache | None,
    salt_digest: str = "",
) -> tuple[K, Tout]:
    """Load data from cache or execute function and save result.

    Parameters
    ----------
    inp
        Tuple containing a key and input value.
    fn
        Function to execute if result is not in cache.
    cache
        Optional cache to store and retrieve results.
    salt_digest
        Content hash of the cache's salt, computed once by `parallelise`

    Returns
    -------
    tuple[K, Tout]
        Tuple containing the key and the result of the function.

    """
    k, v = inp
    if cache is None:
        res = fn(v)
    else:
        file = cache.file(k, v, salt_digest)
        if file.exists():
            return k, cast(Tout, cache.load_fn(file))
        res = fn(v)
        cache.save_fn(file, res)
    return k, res


def parallelise[K: Hashable, Tin, Tout](
    fn: Callable[[Tin], Tout],
    inputs: Collection[tuple[K, Tin]],
    *,
    cache: Cache | None = None,
    parallel: bool = True,
    max_workers: int | None = None,
    timeout: float | None = None,
    disable_tqdm: bool = False,
    tqdm_desc: str | None = None,
) -> list[tuple[K, Tout]]:
    """Execute a function in parallel over a collection of inputs.

    Examples
    --------
        >>> parallelise(square, [("a", 2), ("b", 3), ("c", 4)])
        {"a": 4, "b": 9, "c": 16}

    Parameters
    ----------
    fn
        Function to execute in parallel. Takes a single input and returns a result.
    inputs
        Collection of (key, input) tuples to process.
    cache
        Optional cache to store and retrieve results.
    parallel
        Whether to execute in parallel (default: True).
    max_workers
        Maximum number of worker processes. By default as many as there are
        inputs, available CPUs and workers fitting into the available memory.
        Ignored inside `with Pool(...)`, whose workers are used.
    timeout
        Maximum time (in seconds) to wait for each worker to complete (default: None).
        Inputs timing out are left out of the results, and their workers killed.
    disable_tqdm
        Whether to disable the tqdm progress bar (default: False).
    tqdm_desc
        Description for the tqdm progress bar (default: None).

    Returns
    -------
    dict[Tin, Tout]
        Dictionary mapping inputs to their corresponding outputs.

    """
    salt_digest = ""
    if cache is not None:
        cache.tmp_dir.mkdir(parents=True, exist_ok=True)
        if cache.content_hash:
            salt_digest = content_hash(cache.salt)

    worker: Callable[[tuple[K, Tin]], tuple[K, Tout]] = functools.partial(
        _load_or_run,
        fn=fn,
        cache=cache,
        salt_digest=salt_digest,
    )  # type: ignore

    pool = _ACTIVE_POOL.get()
    results: list[tuple[K, Tout]]
    if parallel:
        with tqdm(total=len(inputs), disable=disable_tqdm, desc=tqdm_desc) as pbar:
            results = _run_all(
                lambda ex: [ex.submit(worker, inp) for inp in inputs],
                pool=pool,
                max_workers=max_workers,
                n_inputs=len(inputs),
                timeout=timeout,
                pbar=pbar,
            )
    else:
        results = [
            _checked(worker, inp)
            for inp in tqdm(
                inputs, total=len(inputs), disable=disable_tqdm, desc=tqdm_desc
            )
        ]

    return results


def parallelise_keyless[Tin, Tout](
    fn: Callable[[Tin], Tout],
    inputs: Collection[Tin],
    *,
    parallel: bool = True,
    max_workers: int | None = None,
    timeout: float | None = None,
    disable_tqdm: bool = False,
    tqdm_desc: str | None = None,
) -> list[Tout]:
    """Execute a function in parallel over a collection of inputs.

    Examples
    --------
        >>> parallelise(square, [("a", 2), ("b", 3), ("c", 4)])
        {"a": 4, "b": 9, "c": 16}

    Parameters
    ----------
    fn
        Function to execute in parallel. Takes a single input and returns a result.
    inputs
        Collection of (key, input) tuples to process.
    parallel
        Whether to execute in parallel (default: True).
    max_workers
        Maximum number of worker processes. By default as many as there are
        inputs, available CPUs and workers fitting into the available memory.
        Ignored inside `with Pool(...)`, whose workers are used.
    timeout
        Maximum time (in seconds) to wait for each worker to complete (default: None).
        Inputs timing out are left out of the results, and their workers killed.
    disable_tqdm
        Whether to disable the tqdm progress bar (default: False).
    tqdm_desc
        Description for the tqdm progress bar (default: None).

    Returns
    -------
    dict[Tin, Tout]
        Dictionary mapping inputs to their corresponding outputs.

    """
    pool = _ACTIVE_POOL.get()
    results: list[Tout]
    if parallel:
        with tqdm(total=len(inputs), disable=disable_tqdm, desc=tqdm_desc) as pbar:
            results = _run_all(
                lambda ex: [ex.submit(fn, inp) for inp in inputs],
                pool=pool,
                max_workers=max_workers,
                n_inputs=len(inputs),
                timeout=timeout,
                pbar=pbar,
            )
    else:
        results = [
            _checked(fn, inp)
            for inp in tqdm(
                inputs, total=len(inputs), disable=disable_tqdm, desc=tqdm_desc
            )
        ]

    return results
