# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Stop a running compiled solve from another thread.

The solver library has one interrupt flag (mxl-solvers' interrupt.h), polled at every
step. `interruptible` hands it to the active `parallel.CancelToken` for one solve, so
`token.cancel()` sets it directly: the solving thread is inside C and runs no Python.
"""

from __future__ import annotations

import ctypes as ct
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from mxlpy.parallel import _FLAG_LOCK, Cancelled, CancelToken, _active_token

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["interruptible"]

# Token and flag address of the running solves: more than one if a fit's host
# condition solves itself, maybe on the other backend
_RUNNING: list[tuple[CancelToken, int]] = []


def _flag(backend: str) -> tuple[Any, Any]:
    """The library's flag as a ctypes int, and what has to stay alive while it's used."""
    if backend == "wasm":
        from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

        rt = _runtime()
        offset = rt.solver["mxn_interrupt_flag"](rt.store)
        # wasmtime reserves the whole 32-bit address space of a memory on 64-bit
        # hosts, so growing it during the solve doesn't move the flag. A trap
        # replaces the runtime's store, the old one owns this memory.
        base = ct.addressof(rt.memory.data_ptr(rt.store).contents)
        return ct.c_int32.from_address(base + offset), (rt.store, rt.memory)
    import mxlpy_native  # noqa: PLC0415

    lib = mxlpy_native.load()
    lib.mxn_interrupt_flag.restype = ct.POINTER(ct.c_int)
    return lib.mxn_interrupt_flag().contents, lib


@contextmanager
def interruptible(backend: str) -> Iterator[None]:
    """Let the active `CancelToken` stop the compiled solve in this block.

    Hold Native's lock and wrap the call that solves, including the freeing of
    its buffers: a cancelled token makes the solver return early with an error
    code, and leaving the block raises `Cancelled` instead of whatever the
    caller made of that code. That also holds if the solve had just finished,
    so a result owning memory needs its owner assigned inside the block.
    Without an active token this does nothing.
    """
    if (token := _active_token()) is None:
        yield
        return
    token.check()
    flag, keep = _flag(backend)
    address = ct.addressof(flag)
    with _FLAG_LOCK:
        _RUNNING.append((token, address))
        token._flags.append(flag)  # noqa: SLF001
        if token._event.is_set():  # noqa: SLF001  cancelled since the check
            flag.value = 1
    try:
        yield
    finally:
        # Under the lock `cancel` takes, so a late one can't hit the next solve
        with _FLAG_LOCK:
            interrupted = flag.value != 0
            _RUNNING.pop()
            token._flags.remove(flag)  # noqa: SLF001
            # An enclosing solve that was cancelled meanwhile still has to stop
            flag.value = int(
                any(t._event.is_set() for t, a in _RUNNING if a == address)  # noqa: SLF001
            )
        del keep
        if interrupted:
            raise Cancelled
