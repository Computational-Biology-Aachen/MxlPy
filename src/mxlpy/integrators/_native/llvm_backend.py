# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Model -> machine code with llvmlite, solved by the compiled mxlpy-native library."""

from __future__ import annotations

import ctypes as ct
import struct
import sys
from ctypes.util import find_library
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import llvmlite.binding as llvm
import mxlpy_native
import numpy as np

from mxlpy.integrators._native.codegen import ExprEmitter

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.integrators._native.codegen import Index
    from mxlpy.integrators._native.lower import Lowered

__all__ = ["compile_model", "load"]

_DP = ct.POINTER(ct.c_double)
_MODEL_FN = ct.CFUNCTYPE(None, ct.c_int, ct.c_double, _DP, _DP, _DP)
_ADJOINT_FN = ct.CFUNCTYPE(None, ct.c_int, ct.c_double, _DP, _DP, _DP, _DP, _DP)
_CMP = {"gt": "ogt", "ge": "oge", "lt": "olt", "le": "ole", "eq": "oeq", "ne": "one"}
_BINARY = {"add": "fadd", "mul": "fmul", "div": "fdiv"}


class _Emit(ExprEmitter):
    def __init__(self, low: Lowered) -> None:
        super().__init__({k: len(v) for k, v in low.data.items()} | low.arrays)
        self.lines: list[str] = []
        self.decls: set[str] = set()
        self.tmp = 0
        self.block = "entry"
        self.loops = 0
        self.data = set(low.data)
        # data are constants of the module, array buffers live on the stack
        self.globals = [
            f"@{k} = private unnamed_addr constant [{len(v)} x double] "
            f"[{', '.join(f'double {self.const(float(x))}' for x in v)}]"
            for k, v in low.data.items()
        ]
        self.allocas = [
            f"  %{k} = alloca [{n} x double]" for k, n in low.arrays.items()
        ]

    def _new(self, instr: str) -> str:
        self.tmp += 1
        reg = f"%r{self.tmp}"
        self.lines.append(f"  {reg} = {instr}")
        return reg

    def const(self, value: float) -> str:
        return "0x" + struct.pack(">d", value).hex().upper()

    def binary(self, op: str, a: str, b: str) -> str:
        return self._new(f"{_BINARY[op]} double {a}, {b}")

    def call(self, fn: str, *args: str) -> str:
        self.decls.add(f"declare double @{fn}({', '.join('double' for _ in args)})")
        joined = ", ".join(f"double {a}" for a in args)
        return self._new(f"call double @{fn}({joined})")

    def sqrt(self, a: str) -> str:
        self.decls.add("declare double @llvm.sqrt.f64(double)")
        return self._new(f"call double @llvm.sqrt.f64(double {a})")

    def fabs(self, a: str) -> str:
        self.decls.add("declare double @llvm.fabs.f64(double)")
        return self._new(f"call double @llvm.fabs.f64(double {a})")

    def compare(self, pred: str, a: str, b: str) -> str:
        return self._new(f"fcmp {_CMP[pred]} double {a}, {b}")

    def select(self, cond: str, a: str, b: str) -> str:
        return self._new(f"select i1 {cond}, double {a}, double {b}")

    def boolean(self, value: bool) -> str:  # noqa: FBT001
        return "true" if value else "false"

    def logic(self, op: str, a: str, b: str) -> str:
        return self._new(f"{op} i1 {a}, {b}")

    def negate(self, a: str) -> str:
        return self._new(f"xor i1 {a}, true")

    def _ptr(self, array: str, idx: Index) -> str:
        reg, offset = idx
        if reg is None:
            i = str(offset)
        elif offset == 0:
            i = reg
        else:
            i = self._new(f"add i64 {reg}, {offset}")
        base = f"@{array}" if array in self.data else f"%{array}"
        n = self.lengths[array]
        return self._new(f"getelementptr [{n} x double], ptr {base}, i64 0, i64 {i}")

    def load(self, array: str, idx: Index) -> str:
        return self._new(f"load double, ptr {self._ptr(array, idx)}")

    def store(self, array: str, idx: Index, value: str) -> None:
        self.lines.append(f"  store double {value}, ptr {self._ptr(array, idx)}")

    def loop(
        self,
        n: int,
        inits: list[str],
        body: Callable[[str, list[str]], list[str]],
    ) -> list[str]:
        self.loops += 1
        label, pred = f"L{self.loops}", self.block
        counter = f"%{label}.i"
        accs = [f"%{label}.acc{j}" for j in range(len(inits))]
        self.lines += [f"  br label %{label}", f"{label}:"]
        self.block = label
        phis = len(self.lines)
        nexts = body(counter, accs)
        if self.block != label:
            msg = "internal error: a loop body must stay in one block"
            raise RuntimeError(msg)
        self.lines[phis:phis] = [
            f"  {counter} = phi i64 [0, %{pred}], [{counter}.next, %{label}]",
            *(
                f"  {acc} = phi double [{init}, %{pred}], [{nxt}, %{label}]"
                for acc, init, nxt in zip(accs, inits, nexts, strict=True)
            ),
        ]
        self.lines += [
            f"  {counter}.next = add i64 {counter}, 1",
            f"  %{label}.more = icmp ult i64 {counter}.next, {n}",
            f"  br i1 %{label}.more, label %{label}, label %{label}.end",
            f"{label}.end:",
        ]
        self.block = f"{label}.end"
        return nexts


def to_llvm_ir(low: Lowered, *, adjoint: int | None = None) -> str:
    """Emit `void fcn(int n, double t, double *y, double *dydt, double *pars)` as LLVM IR.

    With `adjoint=n`, emit mxl-solvers' adjoint signature `void fcn(int n, double t,
    double *y, double *lam, double *pars, double *dlam, double *dtheta)` instead: inputs
    `y0..y{n-1}` come from `y` and `y{n}..` from `lam`, the first n outputs go to `dlam`
    and the rest to `dtheta`.
    """
    em = _Emit(low)
    em.env["t"] = "%t"

    def load(ptr: str, i: int, name: str) -> None:
        em.lines.append(f"  %{name}.p = getelementptr double, ptr {ptr}, i64 {i}")
        em.lines.append(f"  %{name} = load double, ptr %{name}.p")
        em.env[name] = f"%{name}"

    for i in range(low.n):
        if adjoint is None or i < adjoint:
            load("%y", i, f"y{i}")
        else:
            load("%lam", i - adjoint, f"y{i}")
    for i in range(len(low.par_names)):
        load("%pars", i, f"p{i}")
    for name, expr in low.assignments:
        if name in low.arrays:
            em.fill(name, expr)
        else:
            em.env[name] = em.value(expr)
        em.memo.clear()
    for i, expr in enumerate(low.dydt):
        v = em.value(expr)
        if adjoint is None:
            out, j = "%dydt", i
        else:
            out, j = ("%dlam", i) if i < adjoint else ("%dtheta", i - adjoint)
        em.lines.append(f"  %out{i} = getelementptr double, ptr {out}, i64 {j}")
        em.lines.append(f"  store double {v}, ptr %out{i}")
    signature = (
        "define void @fcn(i32 %n, double %t, ptr %y, ptr %dydt, ptr %pars) {"
        if adjoint is None
        else "define void @fcn(i32 %n, double %t, ptr %y, ptr %lam, ptr %pars, "
        "ptr %dlam, ptr %dtheta) {"
    )
    return "\n".join(
        [
            *sorted(em.decls),
            *em.globals,
            signature,
            "entry:",
            *em.allocas,
            *em.lines,
            "  ret void",
            "}",
            "",
        ]
    )


@lru_cache(maxsize=1)
def _initialise() -> None:
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    libm = "ucrtbase" if sys.platform == "win32" else find_library("m")
    if libm:
        llvm.load_library_permanently(libm)


@lru_cache(maxsize=1)
def _solver() -> ct.CDLL:
    lib = mxlpy_native.load()
    lib.mxn_set_model.argtypes = [ct.c_void_p]
    lib.mxn_set_model.restype = None
    lib.mxn_eval_rows.restype = None
    lib.mxn_eval_rows.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, _DP, _DP, _DP, _DP,
    ]  # fmt: skip
    # (n, y, pars, jacobian, rtol, atol, nmax, [reuse_jacobian | adams], n_out, t_out, y_out)
    head = [ct.c_int, _DP, _DP, ct.c_void_p, ct.c_double, ct.c_double, ct.c_int]
    lib.mxn_radau.restype = ct.c_int
    lib.mxn_radau.argtypes = [*head, ct.c_int, ct.c_int, _DP, _DP]
    lib.mxn_lsoda.restype = ct.c_int
    lib.mxn_lsoda.argtypes = [*head, ct.c_int, _DP, _DP]
    lib.mxn_cvode.restype = ct.c_int
    lib.mxn_cvode.argtypes = [*head, ct.c_int, ct.c_int, _DP, _DP]
    # (model, jac, augmented, n_y, n_s, y_aug, pars, rtol, atol, nmax, adams, ism,
    #  n_out, t_out, y_out, stats)
    lib.mxn_cvode_sens.restype = ct.c_int
    lib.mxn_cvode_sens.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, _DP, _DP,
        ct.c_double, ct.c_double, ct.c_int, ct.c_int, ct.c_int, ct.c_int, _DP, _DP, _DP,
    ]  # fmt: skip
    return lib


# Functions with more IR instructions are emitted without codegen optimisation.
# Instruction selection and register allocation at opt=2 grow superlinearly: the
# augmented system of a 10-state model with 120 parameters (108k instructions)
# took 19.5 s at opt=2 and 5.3 s at opt=0, solving 6% slower. Every mxl-models
# model has < 2k instructions; 29k took 1.3 s (measured 2026-12-01, #279). Since
# partials are shared assignments, that system has 36k instructions: 2.8 s at
# opt=2 vs 0.45 s at opt=0, same solve time (measured 2026-12-02). This
# applies to every compiled function: augmented systems, adjoints, Jacobians and
# very large models alike.
_OPT_MAX_INSTRUCTIONS = 20_000


def _target_machine(opt: int = 2) -> llvm.TargetMachine:
    _initialise()
    return llvm.Target.from_triple(llvm.get_default_triple()).create_target_machine(
        opt=opt
    )


def _input(values: np.ndarray) -> Any:
    """Pointer to `values` for C, which reads them as consecutive doubles.

    A view, e.g. `times[::2]`, is copied: its pointer would read the skipped values.
    """
    return np.ascontiguousarray(values, dtype=float).ctypes.data_as(_DP)


class _Compiled:
    def __init__(self, blob: bytes) -> None:
        self.blob = blob
        # The engine takes ownership of its target machine, so they can't be shared.
        self._engine = llvm.create_mcjit_compiler(
            llvm.parse_assembly(""), _target_machine()
        )
        self._engine.add_object_file(llvm.ObjectFileRef.from_data(blob))
        self._engine.finalize_object()
        self._ptr = self._engine.get_function_address("fcn")
        self._fn = _MODEL_FN(self._ptr)
        self._lib = _solver()

    @property
    def address(self) -> int:
        """Address of the compiled function, valid while this object is alive."""
        return self._ptr

    def adjoint(
        self, t: float, y: np.ndarray, lam: np.ndarray, pars: np.ndarray, n_theta: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate an adjoint function (compiled with `adjoint=n`)."""
        y, lam = np.array(y, dtype=float), np.array(lam, dtype=float)
        dlam, dtheta = np.empty(len(y)), np.empty(max(n_theta, 1))
        _ADJOINT_FN(self._ptr)(
            len(y), t, _input(y), _input(lam),
            _input(pars), dlam.ctypes.data_as(_DP), dtheta.ctypes.data_as(_DP),
        )  # fmt: skip
        return dlam, dtheta[:n_theta]

    def rhs(self, t: float, y: np.ndarray, pars: np.ndarray) -> np.ndarray:
        y, dydt = np.array(y, dtype=float), np.empty(len(y))
        self._fn(
            len(y),
            t,
            _input(y),
            dydt.ctypes.data_as(_DP),
            _input(pars),
        )
        return dydt

    def eval_rows(
        self, t: np.ndarray, y: np.ndarray, pars: np.ndarray, n_out: int
    ) -> np.ndarray:
        t, y = np.array(t, dtype=float), np.array(y, dtype=float, order="C")
        out = np.empty((len(t), n_out))
        self._lib.mxn_eval_rows(
            self._ptr, y.shape[1], n_out, len(t), _input(t), _input(y),
            out.ctypes.data_as(_DP), _input(pars),
        )  # fmt: skip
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
        """Solve; `jacobian` is a compiled Jacobian's address, 0 for finite differences."""
        y = np.array(y0, dtype=float)
        out = np.empty((len(t_out), len(y)))
        head = (
            len(y),
            _input(y),
            _input(pars),
            jacobian or None,
            rtol,
            atol,
            nmax,
        )
        tail = (len(t_out), _input(t_out), out.ctypes.data_as(_DP))
        self._lib.mxn_set_model(self._ptr)
        if method == "LSODA":
            idid = self._lib.mxn_lsoda(*head, *tail)
        elif method.startswith("CVODE"):
            idid = self._lib.mxn_cvode(*head, int(method == "CVODE_Adams"), *tail)
        else:
            idid = self._lib.mxn_radau(*head, int(reuse_jacobian), *tail)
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

        This is the augmented system (`differentiate.augmented`), `model` the
        address of the plain model (n states), `y0` the augmented start
        [y, S_0, ...]. Returns mxn_cvode_sens' flag, the rows at `t_out` and
        its 6 counters (see mxlpy-native).
        """
        y = np.array(y0, dtype=float)
        out, stats = np.empty((len(t_out), len(y))), np.zeros(6)
        idid = self._lib.mxn_cvode_sens(
            model, jacobian or None, self._ptr, n, len(y) // n - 1,
            _input(y), _input(pars), rtol, atol, nmax,
            int(adams), ism, len(t_out), _input(t_out),
            out.ctypes.data_as(_DP), stats.ctypes.data_as(_DP),
        )  # fmt: skip
        return int(idid), out, stats


def compile_model(low: Lowered, *, adjoint: int | None = None) -> _Compiled:
    """Compile a lowered model to machine code, see `to_llvm_ir` for `adjoint`.

    Adjoint functions have another signature: use `adjoint`, not `rhs`.
    """
    ir = to_llvm_ir(low, adjoint=adjoint)
    instructions = sum(1 for line in ir.splitlines() if line.startswith("  "))
    tm = _target_machine(opt=2 if instructions <= _OPT_MAX_INSTRUCTIONS else 0)
    mod = llvm.parse_assembly(ir)
    mod.verify()
    pto = llvm.create_pipeline_tuning_options(speed_level=2)
    pb = llvm.create_pass_builder(tm, pto)
    pb.getModulePassManager().run(mod, pb)
    return _Compiled(tm.emit_object(mod))


def load(blob: bytes) -> _Compiled:
    """Load the machine code of a `compile_model` result, e.g. in another process."""
    return _Compiled(blob)
