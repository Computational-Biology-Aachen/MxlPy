# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""One argument list for a solver-library function, marshalled for either backend.

The fit (`mxn_fit_*`) and adjoint (`mxn_adjoint_*`) entry points take the same kinds
of arguments on both backends. Their callers build the list once as `Arg`s:
("i", int), ("d", float), ("ints", list[int]), ("doubles", array), ("out", array)
for an output the call writes, ("iout", int32 array) for an int output, ("ptr", int) for
a function pointer (wasm: table index), ("ptrs", list[int]) for an array of them, or
("null", None) for a NULL pointer. `call_llvm` passes them through ctypes, `call_wasm`
copies them into solver memory.
"""

from __future__ import annotations

import ctypes as ct
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.integrators._native.wasm_backend import _Runtime

__all__ = ["Arg", "call_llvm", "call_wasm", "pointers"]

type Arg = tuple[str, Any]

_DP = ct.POINTER(ct.c_double)


def pointers(functions: list[Any], n: int = 4) -> list[int]:
    """The functions' addresses (wasm: table indices), padded with 0 to `n`.

    Read them right before the call that uses them, holding Native's lock: a wasm
    function's table index changes when the runtime is rebuilt after a trap.
    """
    return [f.address for f in functions] + [0] * (n - len(functions))


def call_llvm(fn: Callable[..., Any], args: list[Arg]) -> Any:
    """Call the ctypes function `fn` (its argtypes set) with `args`.

    "out" arrays must be contiguous float64 ("iout": int32): the call writes them in
    place.
    """
    values: list[Any] = []
    for kind, value in args:
        if kind == "i":
            values.append(ct.c_int(value))
        elif kind == "d":
            values.append(ct.c_double(value))
        elif kind == "ints":
            values.append((ct.c_int * max(len(value), 1))(*value))
        elif kind == "out":
            values.append(value.ctypes.data_as(_DP))
        elif kind == "iout":
            values.append(value.ctypes.data_as(ct.POINTER(ct.c_int)))
        elif kind == "ptr":
            values.append(ct.c_ssize_t(value))
        elif kind == "ptrs":
            values.append((ct.c_ssize_t * max(len(value), 1))(*value))
        elif kind == "null":
            values.append(None)
        else:
            array = np.ascontiguousarray(value, dtype=float)
            values.append((ct.c_double * max(len(array), 1))(*array))
    return fn(*values)


def call_wasm(rt: _Runtime, name: str, args: list[Arg]) -> Any:
    """Call solvers.wasm's export `name` with `args` copied into solver memory.

    The buffers are freed after the call, "out" arrays first filled from theirs.
    A trap rebuilds the runtime (`_Runtime.rebuild`) and propagates. The buffers
    died with the old instance, so nothing is freed into the new one.
    """
    import wasmtime as wt  # noqa: PLC0415

    values: list[Any] = []
    buffers: list[int] = []
    outputs: list[tuple[int, Any]] = []
    int_outputs: list[tuple[int, Any]] = []
    for kind, value in args:
        if kind in ("i", "d", "ptr"):
            values.append(value)
            continue
        if kind == "null":
            values.append(0)
            continue
        if kind in ("ints", "ptrs"):
            # wasm32: pointers are table indices of 32 bits
            ptr = rt.write_ints(list(value))
        elif kind == "iout":
            ptr = rt.write_ints([0] * len(value))
            int_outputs.append((ptr, value))
        else:
            ptr = rt.write(np.ascontiguousarray(value, dtype=float))
        buffers.append(ptr)
        values.append(ptr)
        if kind == "out":
            outputs.append((ptr, value))
    try:
        result = rt.solver[name](rt.store, *values)
    except wt.Trap:
        rt.rebuild()
        raise
    # Memory can move when it grows, so read the outputs only now
    for ptr, out in outputs:
        out[:] = rt.view(ptr, len(out))
    if int_outputs:
        base = ct.addressof(rt.memory.data_ptr(rt.store).contents)
        for ptr, out in int_outputs:
            out[:] = np.ctypeslib.as_array(
                (ct.c_int32 * len(out)).from_address(base + ptr)
            )
    rt.free(*buffers)
    return result
