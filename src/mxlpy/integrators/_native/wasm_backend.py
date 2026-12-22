# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Model -> WASM, solved by the solvers.wasm shipped with MxlPy, all run by wasmtime."""

from __future__ import annotations

import atexit
import ctypes as ct
import math
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import wasmtime as wt

from mxlpy.integrators._native.codegen import ExprEmitter

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.integrators._native.codegen import Index
    from mxlpy.integrators._native.lower import Lowered

__all__ = ["abi_version", "compile_model", "load"]

_ASSET = Path(__file__).parent / "assets" / "solvers.wasm"
_BINARY = {"add": "f64.add", "mul": "f64.mul", "div": "f64.div"}
_DOUBLE = 8
_PAGE = 65536


class _Emit(ExprEmitter):
    def __init__(self, low: Lowered) -> None:
        super().__init__({k: len(v) for k, v in low.data.items()} | low.arrays)
        self.body: list[str] = []
        self.imports: dict[str, int] = {}
        self.locals: list[str] = []
        self.tmp = 0
        self.loops = 0
        # Arrays live in the module's own memory, not the solver's: data first
        # (a data segment), then the buffers of the array-valued assignments.
        self.offsets: dict[str, int] = {}
        end = 0
        for k, n in self.lengths.items():
            self.offsets[k] = end
            end += n * _DOUBLE
        self.array_bytes = end
        self.segment = b"".join(
            np.asarray(v, dtype="<f8").tobytes() for v in low.data.values()
        )

    def set_local(self, name: str, kind: str, expr: str) -> str:
        self.locals.append(f"(local ${name} {kind})")
        self.body.append(f"(local.set ${name} {expr})")
        return f"(local.get ${name})"

    def _new(self, expr: str, kind: str = "f64") -> str:
        self.tmp += 1
        return self.set_local(f"r{self.tmp}", kind, expr)

    def const(self, value: float) -> str:
        if math.isnan(value):
            return "(f64.const nan)"
        if math.isinf(value):
            return f"(f64.const {'-' if value < 0 else ''}inf)"
        return f"(f64.const {value!r})"

    def binary(self, op: str, a: str, b: str) -> str:
        return self._new(f"({_BINARY[op]} {a} {b})")

    def call(self, fn: str, *args: str) -> str:
        self.imports[fn] = len(args)
        return self._new(f"(call ${fn} {' '.join(args)})")

    def sqrt(self, a: str) -> str:
        return self._new(f"(f64.sqrt {a})")

    def fabs(self, a: str) -> str:
        return self._new(f"(f64.abs {a})")

    def compare(self, pred: str, a: str, b: str) -> str:
        return self._new(f"(f64.{pred} {a} {b})", "i32")

    def select(self, cond: str, a: str, b: str) -> str:
        return self._new(f"(select {a} {b} {cond})")

    def boolean(self, value: bool) -> str:  # noqa: FBT001
        return f"(i32.const {int(value)})"

    def logic(self, op: str, a: str, b: str) -> str:
        return self._new(f"(i32.{op} {a} {b})", "i32")

    def negate(self, a: str) -> str:
        return self._new(f"(i32.eqz {a})", "i32")

    def _addr(self, array: str, idx: Index) -> tuple[int, str]:
        reg, offset = idx
        at = self.offsets[array] + offset * _DOUBLE
        if reg is None:
            return at, "(i32.const 0)"
        return at, f"(i32.shl (local.get {reg}) (i32.const 3))"

    def load(self, array: str, idx: Index) -> str:
        at, addr = self._addr(array, idx)
        return self._new(f"(f64.load $arrays offset={at} {addr})")

    def store(self, array: str, idx: Index, value: str) -> None:
        at, addr = self._addr(array, idx)
        self.body.append(f"(f64.store $arrays offset={at} {addr} {value})")

    def loop(
        self,
        n: int,
        inits: list[str],
        body: Callable[[str, list[str]], list[str]],
    ) -> list[str]:
        self.loops += 1
        label = f"$L{self.loops}"
        counter = f"$i{self.loops}"
        self.locals.append(f"(local {counter} i32)")
        names = [f"acc{self.loops}_{j}" for j in range(len(inits))]
        accs = [
            self.set_local(name, "f64", init)
            for name, init in zip(names, inits, strict=True)
        ]
        self.body.append(f"(local.set {counter} (i32.const 0))")
        start = len(self.body)
        nexts = body(counter, accs)
        self.body += [
            *(
                f"(local.set ${name} {nxt})"
                for name, nxt in zip(names, nexts, strict=True)
            ),
            f"(local.set {counter} (i32.add (local.get {counter}) (i32.const 1)))",
            f"(br_if {label} (i32.lt_u (local.get {counter}) (i32.const {n})))",
        ]
        inner = self.body[start:]
        del self.body[start:]
        self.body.append(f"(loop {label} {' '.join(inner)})")
        return accs


def to_wat(low: Lowered, *, adjoint: int | None = None) -> str:
    """Emit a module exporting `fcn(n, t, y, dydt, pars)`, sharing the solver's memory.

    With `adjoint=n`, `fcn(n, t, y, lam, pars, dlam, dtheta)` instead, as
    `llvm_backend.to_llvm_ir`: inputs `y{n}..` come from `lam`, the first n
    outputs go to `dlam` and the rest to `dtheta`.
    """
    em = _Emit(low)
    em.env["t"] = "(local.get $t)"
    for i in range(low.n):
        ptr, j = ("$y", i) if adjoint is None or i < adjoint else ("$lam", i - adjoint)
        em.env[f"y{i}"] = em.set_local(
            f"y{i}", "f64", f"(f64.load offset={j * _DOUBLE} (local.get {ptr}))"
        )
    for i in range(len(low.par_names)):
        em.env[f"p{i}"] = em.set_local(
            f"p{i}", "f64", f"(f64.load offset={i * _DOUBLE} (local.get $pars))"
        )
    for name, expr in low.assignments:
        if name in low.arrays:
            em.fill(name, expr)
        else:
            em.env[name] = em.value(expr)
        em.memo.clear()
    for i, expr in enumerate(low.dydt):
        if adjoint is None:
            out, j = "$dydt", i
        else:
            out, j = ("$dlam", i) if i < adjoint else ("$dtheta", i - adjoint)
        em.body.append(
            f"(f64.store offset={j * _DOUBLE} (local.get {out}) {em.value(expr)})"
        )
    imports = [
        f'(import "math" "{fn}" (func ${fn} (param {" ".join(["f64"] * nargs)}) (result f64)))'
        for fn, nargs in sorted(em.imports.items())
    ]
    arrays = []
    if em.array_bytes:
        pages = -(-em.array_bytes // _PAGE)
        data = "".join(f"\\{b:02x}" for b in em.segment)
        arrays = [
            f"(memory $arrays {pages})",
            *([f'(data (memory $arrays) (i32.const 0) "{data}")'] if data else []),
        ]
    return "\n".join(
        [
            "(module",
            '(import "env" "memory" (memory 1))',
            *imports,
            *arrays,
            '(func (export "fcn") (param $n i32) (param $t f64) (param $y i32) (param $dydt i32) (param $pars i32)'
            if adjoint is None
            else '(func (export "fcn") (param $n i32) (param $t f64) (param $y i32) (param $lam i32) (param $pars i32) (param $dlam i32) (param $dtheta i32)',
            *em.locals,
            *em.body,
            "))",
        ]
    )


def _stub(store: wt.Store, item: Any) -> wt.Func:
    return wt.Func(store, item.type, lambda *_: None)


class _Runtime:
    """One solver instance per process, shared by all compiled models.

    A trap leaves the instance unusable: wasmtime can't resume it, and its heap,
    shadow stack and globals may be half updated. `rebuild` replaces the instance
    (store, solver, memory, table) and bumps `generation`. The engine stays, so
    `_Compiled` re-instantiates its serialized module on next use instead of
    recompiling it. Pointers into the old instance are gone: never free them
    into the new one.
    """

    def __init__(self) -> None:
        self.engine = wt.Engine()
        if not _ASSET.exists():
            raise FileNotFoundError(_ASSET)
        self._module = wt.Module.from_file(self.engine, str(_ASSET))
        self.generation = 0
        self._instantiate()

    def _instantiate(self) -> None:
        self.store = wt.Store(self.engine)
        imports: list[Any] = [_stub(self.store, i) for i in self._module.imports]
        # wasmtime types exports as a union of everything a module can export
        self.solver: Any = wt.Instance(self.store, self._module, imports).exports(
            self.store
        )
        self.solver["_initialize"](self.store)
        self.memory: Any = self.solver["memory"]
        self.table: Any = self.solver["__indirect_function_table"]
        self._hosts: dict[Callable[[], int], int] = {}

    def host_index(self, fn: Callable[[], int]) -> int:
        """Table index of a host function `() -> i32` calling `fn`.

        Grown into the table once per `fn` and instance (a rebuilt instance has a
        new table), so callers read it right before the call that uses it. `fn`
        must not raise: an exception in a host function traps.
        """
        if (index := self._hosts.get(fn)) is None:
            func = wt.Func(self.store, wt.FuncType([], [wt.ValType.i32()]), fn)
            index = self._hosts[fn] = self.table.grow(self.store, 1, func)
        return index

    def rebuild(self) -> None:
        """Replace the solver instance after a trap, see the class docstring."""
        # First: finalizers can run while it instantiates, and must see that
        # their pointers are gone
        self.generation += 1
        self._instantiate()

    def malloc(self, n_doubles: int) -> int:
        return self.solver["malloc"](self.store, max(n_doubles, 1) * _DOUBLE)

    def free(self, *ptrs: int) -> None:
        for ptr in ptrs:
            self.solver["free"](self.store, ptr)

    def write(self, values: np.ndarray) -> int:
        """Copy doubles into solver memory, returning the pointer."""
        ptr = self.malloc(len(values))
        if len(values):
            self.view(ptr, len(values))[:] = values
        return ptr

    def write_ints(self, values: list[int]) -> int:
        """Copy 32-bit integers into solver memory, returning the pointer."""
        ptr = self.solver["malloc"](self.store, max(len(values), 1) * 4)
        if values:
            base = ct.addressof(self.memory.data_ptr(self.store).contents)
            (ct.c_int32 * len(values)).from_address(base + ptr)[:] = values
        return ptr

    def view(self, ptr: int, n_doubles: int) -> np.ndarray:
        # Memory can move when it grows, so this must not be kept across solver calls.
        base = ct.addressof(self.memory.data_ptr(self.store).contents)
        return np.ctypeslib.as_array((ct.c_double * n_doubles).from_address(base + ptr))


@lru_cache(maxsize=1)
def _runtime() -> _Runtime:
    return _Runtime()


# wasmtime objects can't be freed once the interpreter has started shutting down.
atexit.register(_runtime.cache_clear)


def abi_version() -> int:
    """Return the solver ABI solvers.wasm was built with, 0 if it predates versioning."""
    solver = _runtime().solver
    try:
        return int(solver["mxn_abi_version"](_runtime().store))
    except KeyError:
        return 0


class _Compiled:
    def __init__(self, module: wt.Module) -> None:
        self._rt = _runtime()
        self.blob = bytes(module.serialize())
        self._instantiate(module)

    def _instantiate(self, module: wt.Module | None = None) -> None:
        rt = self._rt
        if module is None:
            # After a rebuild: the engine is the same, so this doesn't recompile
            module = wt.Module.deserialize(rt.engine, self.blob)
        imports: list[Any] = [
            rt.memory if i.module == "env" else rt.solver[f"mxn_{i.name}"]
            for i in module.imports
        ]
        self._fcn: Any = wt.Instance(rt.store, module, imports).exports(rt.store)["fcn"]
        self._index = rt.table.grow(rt.store, 1, self._fcn)
        self._generation = rt.generation

    def _current(self) -> _Runtime:
        """The runtime, after re-instantiating into it if it was rebuilt."""
        if self._generation != self._rt.generation:
            self._instantiate()
        return self._rt

    @property
    def address(self) -> int:
        """Index of the compiled function in the solver's function table."""
        self._current()
        return self._index

    def _write(self, values: np.ndarray) -> int:
        return self._rt.write(values)

    def adjoint(
        self, t: float, y: np.ndarray, lam: np.ndarray, pars: np.ndarray, n_theta: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate an adjoint function (compiled with `adjoint=n`)."""
        rt, n = self._current(), len(y)
        py, pl, pp = self._write(y), self._write(lam), self._write(pars)
        pdl, pdt = rt.malloc(n), rt.malloc(n_theta)
        try:
            self._fcn(rt.store, n, float(t), py, pl, pp, pdl, pdt)
        except wt.Trap:
            rt.rebuild()
            raise
        out = rt.view(pdl, n).copy(), rt.view(pdt, max(n_theta, 1))[:n_theta].copy()
        rt.free(py, pl, pp, pdl, pdt)
        return out

    def rhs(self, t: float, y: np.ndarray, pars: np.ndarray) -> np.ndarray:
        rt, n = self._current(), len(y)
        py, pp, pd = (
            self._write(np.asarray(y, dtype=float)),
            self._write(pars),
            rt.malloc(n),
        )
        try:
            self._fcn(rt.store, n, float(t), py, pd, pp)
        except wt.Trap:
            rt.rebuild()
            raise
        out = rt.view(pd, n).copy()
        rt.free(py, pp, pd)
        return out

    def eval_rows(
        self, t: np.ndarray, y: np.ndarray, pars: np.ndarray, n_out: int
    ) -> np.ndarray:
        rt = self._current()
        rows, n = np.shape(y)
        pt, py = (
            self._write(np.asarray(t, dtype=float)),
            self._write(np.asarray(y, dtype=float).ravel()),
        )
        pp, po = self._write(pars), rt.malloc(rows * n_out)
        try:
            rt.solver["mxn_eval_rows"](
                rt.store, self._index, n, n_out, rows, pt, py, po, pp
            )
        except wt.Trap:
            rt.rebuild()
            raise
        out = rt.view(po, rows * n_out).reshape(rows, n_out).copy()
        rt.free(pt, py, pp, po)
        return out

    def solve(
        self,
        y0: np.ndarray,
        pars: np.ndarray,
        t_out: np.ndarray,
        *,
        rtol: float,
        atol: float,
        nmax: int,
        method: str,
        reuse_jacobian: bool,
        jacobian: int = 0,
    ) -> tuple[int, np.ndarray]:
        """Solve; `jacobian` is a compiled Jacobian's table index, 0 for finite differences.

        A trap rebuilds the runtime and returns -5 with NaN values.
        """
        rt, n, n_out = self._current(), len(y0), len(t_out)
        py, pp, pt = (
            self._write(np.asarray(y0, dtype=float)),
            self._write(pars),
            self._write(t_out),
        )
        po = rt.malloc(n * n_out)
        head = (rt.store, n, py, pp, jacobian, rtol, atol, nmax)
        tail = (n_out, pt, po)
        try:
            rt.solver["mxn_set_model"](rt.store, self._index)
            if method == "LSODA":
                idid = rt.solver["mxn_lsoda"](*head, *tail)
            elif method.startswith("CVODE"):
                adams = int(method == "CVODE_Adams")
                idid = rt.solver["mxn_cvode"](*head, adams, *tail)
            else:
                idid = rt.solver["mxn_radau"](*head, int(reuse_jacobian), *tail)
        except wt.Trap:
            # The buffers died with the instance
            rt.rebuild()
            return -5, np.full((n_out, n), np.nan)
        out = rt.view(po, n * n_out).reshape(n_out, n).copy()
        rt.free(py, pp, pt, po)
        return int(idid), out

    def solve_sensitivities(
        self,
        y0: np.ndarray,
        pars: np.ndarray,
        t_out: np.ndarray,
        *,
        model: int,
        n: int,
        rtol: float,
        atol: float,
        nmax: int,
        adams: bool,
        ism: int,
        jacobian: int = 0,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """States and sensitivities by CVODES' corrector, this function as their RHS.

        As the LLVM backend's: `model` and `jacobian` are table indices. A trap
        rebuilds the runtime and returns -5 with NaN values.
        """
        rt, size, n_out = self._current(), len(y0), len(t_out)
        py, pp, pt = (
            self._write(np.asarray(y0, dtype=float)),
            self._write(pars),
            self._write(t_out),
        )
        po, ps = rt.malloc(size * n_out), rt.malloc(6)
        try:
            idid = rt.solver["mxn_cvode_sens"](
                rt.store, model, jacobian, self._index, n, size // n - 1, py, pp,
                rtol, atol, nmax, int(adams), ism, n_out, pt, po, ps,
            )  # fmt: skip
        except wt.Trap:
            rt.rebuild()
            return -5, np.full((n_out, size), np.nan), np.zeros(6)
        out = rt.view(po, size * n_out).reshape(n_out, size).copy()
        stats = rt.view(ps, 6).copy()
        rt.free(py, pp, pt, po, ps)
        return int(idid), out, stats


def compile_model(low: Lowered, *, adjoint: int | None = None) -> _Compiled:
    """Compile a lowered model to WASM, see `to_wat` for `adjoint`."""
    return _Compiled(wt.Module(_runtime().engine, to_wat(low, adjoint=adjoint)))


def load(blob: bytes) -> _Compiled:
    """Load a `compile_model` result, e.g. in another process.

    wasmtime runs serialized modules unchecked, so `blob` must come from
    `compile_model` with the same wasmtime version, never from untrusted sources.
    """
    return _Compiled(wt.Module.deserialize(_runtime().engine, blob))
