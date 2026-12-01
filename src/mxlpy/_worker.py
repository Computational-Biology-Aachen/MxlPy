# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Start-up of `mxlpy.parallel` workers.

Standard library only: `mxlpy.parallel` sends these functions to workers by
value (cloudpickle), so starting a worker doesn't import mxlpy (~0.5 s).
"""

from __future__ import annotations

import os
import sys
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

__all__: list[str] = []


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
