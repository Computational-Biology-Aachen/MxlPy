# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Levenberg-Marquardt fits running entirely in compiled code.

The model, its forward sensitivities (`dS/dt = J S + df/dtheta`, by forward-mode
differentiation of the lowered model) and the derived targets with their gradients
are compiled by one of the Native integrator's backends (llvm or wasm). The solver
library's `mxn_fit_*` (mxlpy-native for llvm, MxlPy's solvers.wasm for wasm) then
runs cminpack's `lmder` over them, with one augmented solve per Jacobian. Priors
of the five families `_prior_row` knows are extra residual rows of that loop.
Both backends run the same C with the same call sequence. Problems the compiled
loop can't express fall back to the scipy backend.

The backend of `LeastSquaresMinimizer(method="lm", backend="native")`.

References
----------
- Levenberg-Marquardt: Levenberg (1944). A method for the solution of certain non-linear
  problems in least squares. Q. Appl. Math. 2(2). https://doi.org/10.1090/qam/10666
- Levenberg-Marquardt: Marquardt (1963). An algorithm for least-squares estimation of
  nonlinear parameters. J. Soc. Ind. Appl. Math. 11(2). https://doi.org/10.1137/0111030
- MINPACK `lmder`: Moré (1978). The Levenberg-Marquardt algorithm: implementation and
  theory. Lect. Notes Math. 630. https://doi.org/10.1007/BFb0067700
"""

from __future__ import annotations

import ctypes as ct
import logging
import math
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._ode_builder import OdeModelBuilder
from mxlpy.analysis._native_tree import SOLVERS
from mxlpy.analysis._spec import Scenario
from mxlpy.fit import _native_tree as _tree
from mxlpy.fit._gradient import GradientResidual, _TransformedGradient
from mxlpy.fit._joint import _JointGradient
from mxlpy.fit._problem import _RenamedJoint
from mxlpy.fit.callbacks import untracked
from mxlpy.fit.losses import GaussianNll, as_noise
from mxlpy.fit.penalties import (
    PriorPenalty,
    _FixedPenalty,
    _PenalisedGradient,
    _prior_row,
)
from mxlpy.fit.residuals import _apply_updates, scenario_residual
from mxlpy.integrators import Auto, DefaultIntegrator
from mxlpy.integrators._events import model_events
from mxlpy.integrators._native.calls import Arg, call_llvm, call_wasm, pointers
from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    initial_values,
    lower_checked,
    parameters,
    shared_augmented,
    shared_derived,
    shared_plain,
)
from mxlpy.minimizers._scipy import LeastSquaresMinimizer
from mxlpy.minimizers.abstract import OptimisationState
from mxlpy.parallel import Cancelled, _active_token, _check_cancelled
from mxlpy.simulation import _align_time
from mxlpy.simulator import _normalise_protocol_index
from mxlpy.types import FitFailure, Result

if TYPE_CHECKING:
    from mxlpy.forward_sensitivities import ForwardSensitivities
    from mxlpy.minimizers.abstract import Bounds, Residual
    from mxlpy.types import Array

__all__ = ["least_squares"]

_LOGGER = logging.getLogger(__name__)
_WARNED: set[str] = set()

_DP = ct.POINTER(ct.c_double)
_IP = ct.POINTER(ct.c_int)
# Sundials' methods as the compiled loop's CVODE (CVODES for the sensitivities)
_SUNDIALS_METHODS = {"BDF": "CVODE_BDF", "Adams": "CVODE_Adams"}
_TARGET_STATE, _TARGET_DERIVED = 0, 1
_TIME_COURSE, _STEADY_STATE = 0, 1
_MAXFEV_CHUNK = 100
# MINPACK info codes: 1-4 converged, 5 out of evaluations; -3 is mxl-solvers' own,
# the cancel function asked to stop
_CONVERGED = range(1, 5)
_OUT_OF_EVALUATIONS = 5
_CANCELLED = -3
# mxl-solvers' rejected steps (#296): too many failed evaluations in a row; a start
# whose evaluation fails (a failed solve or a non-finite model value)
_EVALUATIONS_FAILED = -4
_START_FAILED = -9


class _StartFailed(Exception):
    """The model fails at the fit's start values: a failed fit, not a fallback."""


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        _LOGGER.warning(msg)


###############################################################################
# The fit problem
###############################################################################


@dataclass
class _Problem:
    """Everything mxn_fit_init needs, plus the compiled functions to keep alive.

    `compiled` holds the loaded functions themselves (plain, augmented and the
    derived ones, of `backend`), so evicting their cache entries can't free code
    whose addresses the compiled loop runs.
    """

    backend: str

    y0: Array
    pars: Array
    theta: list[int]
    log: list[int]
    target_kind: list[int]
    target_index: list[int]
    target_scale: list[float]
    ovr_idx: list[int]
    exp_kind: int
    seg_t_end: list[float]
    seg_ovr: Array
    data_t: Array
    data_y: Array
    n_derived: int
    compiled: list[Any] = field(default_factory=list)
    priors: list[_PriorRow] = field(default_factory=list)


@dataclass(frozen=True)
class _PriorRow:
    """One row of mxn_fit_set_priors: `mult * f(T(theta[col]))`, see `_prior_row`."""

    name: str
    col: int
    transform: int
    lo: float
    hi: float
    scale: float
    mult: float

    @property
    def hi_value(self) -> float:
        """The upper bound of a hard box as a parameter value (untransformed)."""
        if self.transform == 1:
            return math.exp(self.hi)
        if self.transform == 2:  # noqa: PLR2004
            return 10**self.hi
        return self.hi

    def contains(self, value: float) -> bool:
        """Whether `value` lies in the support: not outside a hard box, > 0 under a log."""
        if not math.isfinite(value):
            return False
        if self.transform != 0:
            if value <= 0:
                return False
            value = math.log(value) if self.transform == 1 else math.log10(value)
        return self.scale > 0 or self.lo <= value <= self.hi

    def at_edge(self, value: float) -> bool:
        """Whether `value` lies on a bound of a hard box, within lmder's xtol scale.

        Relative to the bound (lmder's xtol is relative), or to the box's width
        for a bound at 0: an absolute 1e-6 would flag the whole of a box like
        [1e-9, 1e-5].
        """
        if self.scale != 0:
            return False
        width = self.hi - self.lo
        return any(
            abs(value - b) <= 1e-6 * (abs(b) if b != 0 else width)
            for b in (self.lo, self.hi)
            if math.isfinite(b)
        )


def _prior_rows(penalised: _PenalisedGradient, names: list[str]) -> list[_PriorRow]:
    """The penalties of a fit as prior rows, in the order of their residuals.

    `PriorPenalty`s (also with some of their parameters fixed, `_FixedPenalty`:
    rows of the free ones only) of priors `_prior_row` knows. Anything else
    raises `NativeUnsupported` naming it. The rows are scaled like
    `_PenalisedGradient.residuals` scales the pseudo-residuals.
    """
    scale = penalised._residual_scale()  # noqa: SLF001
    rows: list[_PriorRow] = []
    for penalty in penalised.penalties:
        inner = penalty.inner if isinstance(penalty, _FixedPenalty) else penalty
        if not isinstance(inner, PriorPenalty):
            msg = f"the penalty {type(inner).__name__} can't be compiled"
            raise NativeUnsupported(msg)
        mult = math.sqrt(inner.weight) * scale
        for name in penalty.names:
            prior = inner.prior[name]
            if (row := _prior_row(prior)) is None:
                msg = (
                    f"the prior of {name!r} ({type(prior).__name__}) can't be compiled"
                )
                raise NativeUnsupported(msg)
            rows.append(_PriorRow(name, names.index(name), *row, mult=mult))
    return rows


def _unwrap(
    residual_fn: Residual,
) -> tuple[GradientResidual | _JointGradient, set[str], _PenalisedGradient | None]:
    """The fit's residual, its log-fitted names and its penalties (if any).

    The wrappers are `_TransformedGradient(_PenalisedGradient(GradientResidual))`,
    each optional: penalties apply to the untransformed values. Joint fits
    (`_JointGradient`) run as op-tree fits (`_native_tree`).
    """
    log: set[str] = set()
    inner: Any = residual_fn
    if isinstance(inner, _TransformedGradient):
        log, inner = set(inner.log), inner.inner
    penalised = None
    if isinstance(inner, _PenalisedGradient):
        penalised, inner = inner, inner.inner
    if isinstance(inner, GradientResidual):
        return inner, log, penalised
    if isinstance(inner, _JointGradient):
        return inner, log, penalised
    msg = "The native backend needs residual vectors, fit with one of the residual functions of mxlpy.fit.residuals"
    raise TypeError(msg)


def _observations(residual: GradientResidual) -> tuple[pd.DataFrame, Array, Array]:
    """The data as a frame, its values (NaN: not compared) and each target's scale.

    The compiled residual of an entry is (model - data) / scale, as the
    residual vector of `residual`: standard-scaled data (constant columns
    left out), 1 / sigma of constant absolute Gaussian noise, else 1.
    Raises `NativeUnsupported` for noise the compiled loop can't express.
    """
    s = residual.settings
    data = s.data
    names = residual.names
    raw = data.to_frame().T if isinstance(data, pd.Series) else data
    values_y = raw.to_numpy(dtype=float).copy()
    if residual.scaled:
        # A Series' scale is one number, a DataFrame's one per column
        scale = (
            np.full(len(names), float(s.scale))
            if np.isscalar(s.scale)
            else np.asarray(pd.Series(s.scale).reindex(names), dtype=float)
        )
        # Constant columns are skipped by the losses, so they are missing data here
        values_y[:, ~(np.isfinite(scale) & (scale > 0))] = np.nan
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    elif residual.noise is not None:
        # GaussianNll: residuals weighted by 1 / sigma per observable
        noise = as_noise(cast(GaussianNll, s.loss_fn).noise)
        sigma = noise.absolute
        if not residual.noise.is_constant:
            msg = "relative noise and detection limits can't be compiled"
            raise NativeUnsupported(msg)
        if isinstance(sigma, pd.DataFrame):
            msg = "sigma per data point can't be compiled"
            raise NativeUnsupported(msg)
        scale = (
            np.asarray(sigma.reindex(names), dtype=float)
            if isinstance(sigma, pd.Series)
            else np.full(len(names), float(cast(float, sigma)))
        )
    else:
        scale = np.ones(len(names))

    return raw, values_y, scale


def _build(
    residual: GradientResidual, values: dict[str, float], log: set[str], backend: str
) -> _Problem:
    """The fit problem, compiled with `backend` (a working one, see `_solver_settings`)."""
    s = residual.settings
    model = s.model
    if residual.kind == "scenario":
        # Phase 1 of #288 runs op trees in the compiled loop
        msg = "analysis scenarios run on the Python executor"
        raise NativeUnsupported(msg)
    if not isinstance(model, (KineticModelBuilder, OdeModelBuilder)):
        msg = "the model has no dynamics"
        raise NativeUnsupported(msg)
    if s.v_names:
        msg = "initial values are fitted"
        raise NativeUnsupported(msg)
    if s.postprocess_fn is not None:
        msg = "a postprocess_fn can't be compiled"
        raise NativeUnsupported(msg)
    if model_events(model):
        # `least_squares` runs these as scenarios (`_as_scenario`)
        msg = "events run in the op tree"
        raise NativeUnsupported(msg)

    _apply_updates(values, s)
    low, theta = lower_checked(model, list(values), label="fitted parameters ")
    var_names = list(model.get_variable_names())
    y0 = initial_values(model)
    pars = parameters(model, low.par_names)

    # Sensitivities start at zero, so initial values mustn't depend on fitted
    # parameters. The compiled loop only changes the fitted entries of the
    # parameter vector, so no other parameter may be assigned from them either.
    others = np.ones(len(pars), dtype=bool)
    others[theta] = False
    try:
        for k, v in values.items():
            _apply_updates(values | {k: v * 1.01 + 1e-3}, s)
            if not np.allclose(initial_values(model), y0):
                msg = f"initial values depend on the fitted parameter {k}"
                raise NativeUnsupported(msg)
            if not np.allclose(parameters(model, low.par_names)[others], pars[others]):
                msg = f"initial assignments of parameters depend on the fitted parameter {k}"
                raise NativeUnsupported(msg)
    finally:
        _apply_updates(values, s)

    names = residual.names
    derived = [n for n in names if n not in var_names]
    target_kind = [_TARGET_STATE if n in var_names else _TARGET_DERIVED for n in names]
    target_index = [
        var_names.index(n) if n in var_names else derived.index(n) for n in names
    ]

    raw, values_y, scale = _observations(residual)
    ovr_idx: list[int] = []
    seg_ovr = np.zeros(0)
    if residual.kind == "steady_state":
        exp_kind, data_t, seg_t_end = _STEADY_STATE, np.zeros(1), [0.0]
    else:
        exp_kind = _TIME_COURSE
        data_t = np.asarray(raw.index, dtype=float)
        if (data_t < 0).any():
            msg = "data time points must be non-negative"
            raise NativeUnsupported(msg)
        if (np.diff(data_t) < 0).any():
            # The compiled loop walks the data in time order, and the order of
            # the residuals doesn't change the least-squares fit
            order = np.argsort(data_t, kind="stable")
            data_t, values_y = data_t[order], values_y[order]
        if residual.kind == "time_course":
            seg_t_end = [float(data_t.max())]
        else:
            from mxlpy.simulator import _normalise_protocol_index  # noqa: PLC0415

            protocol = _normalise_protocol_index(cast(pd.DataFrame, s.protocol))
            ends = cast(pd.TimedeltaIndex, protocol.index).total_seconds()
            seg_t_end = [float(t) for t in ends]
            if unknown := [c for c in protocol.columns if c not in low.par_names]:
                msg = f"protocol columns {unknown} aren't model parameters"
                raise NativeUnsupported(msg)
            if set(protocol.columns) & set(values):
                msg = "a fitted parameter is part of the protocol"
                raise NativeUnsupported(msg)
            ovr_idx = [low.par_names.index(c) for c in protocol.columns]
            seg_ovr = protocol.to_numpy(dtype=float).ravel()
            # The simulation ignores time points after the protocol
            keep = data_t <= seg_t_end[-1] + 1e-9 * max(1.0, seg_t_end[-1])
            data_t, values_y = data_t[keep], values_y[keep]

    # Cached per structure and shared with parallel workers. The checks run at
    # the start values, so another start retries their failures.
    wrt = list(values)
    try:
        plain = shared_plain(model, backend=backend, par_names=low.par_names)
        augmented = shared_augmented(
            model, wrt, 0, backend=backend, plain=plain, low=low
        )
        compiled = [plain.compiled, augmented]
        if derived:
            compiled += shared_derived(
                model, wrt, derived, backend=backend, plain=plain
            )
    except Exception as e:
        if backend != "wasm":
            raise
        import wasmtime as wt  # noqa: PLC0415

        if not isinstance(e, wt.Trap):
            raise
        # A trap in the checks of the compiled code (which rebuilt the runtime)
        # isn't cached as unsupported: this fit falls back, later ones retry
        raise NativeUnsupported(_trapped(e)) from e

    return _Problem(
        backend=backend,
        y0=y0,
        pars=pars,
        theta=theta,
        log=[int(k in log) for k in values],
        target_kind=target_kind,
        target_index=target_index,
        target_scale=[float(x) for x in scale],
        ovr_idx=ovr_idx,
        exp_kind=exp_kind,
        seg_t_end=seg_t_end,
        seg_ovr=seg_ovr,
        data_t=data_t,
        # Target-major: all points of the first target, then the second, ...
        data_y=values_y.T.ravel(),
        n_derived=len(derived),
        compiled=compiled,
    )


def _init_args(
    p: _Problem, *, solver: int, rtol: float, atol: float, ss_tol: float
) -> list[Arg]:
    """mxn_fit_init's arguments, in its order. Built once for both backends."""
    n_targets, n_points = len(p.target_kind), len(p.data_t)
    return [
        ("i", len(p.y0)), ("doubles", p.y0), ("i", len(p.pars)), ("doubles", p.pars),
        ("i", len(p.theta)), ("ints", p.theta), ("ints", p.log),
        ("i", n_targets), ("ints", p.target_kind), ("ints", p.target_index),
        ("doubles", p.target_scale),
        ("i", len(p.ovr_idx)), ("ints", p.ovr_idx), ("i", 1), ("ints", [p.exp_kind]),
        ("ints", [len(p.seg_t_end)]), ("ints", [n_points]), ("i", len(p.seg_t_end)),
        ("doubles", p.seg_t_end), ("doubles", p.seg_ovr),
        ("i", n_points), ("doubles", p.data_t), ("doubles", p.data_y),
        ("i", p.n_derived), ("i", solver),
        # rtol, atol, steady-state tolerance and its maximum integration time
        ("d", rtol), ("d", atol), ("d", ss_tol), ("d", 1e6),
    ]  # fmt: skip


def _cancel_requested() -> int:
    """The compiled loop's cancel function: 1 once the active CancelToken is cancelled.

    Polled after every evaluation (mxn_fit_set_cancel_fn), from C in the thread
    running the fit, so the token of its `with token:` block is the active one.
    Also 1 once a host condition caught a KeyboardInterrupt (`_tree.interrupted`).
    Must not raise: an exception in a callback traps in wasm.
    """
    token = _active_token()
    return int((token is not None and token.cancelled) or _tree.interrupted())


# Lives as long as the module: the C side keeps the address between fits
_CANCEL_CALLBACK = ct.CFUNCTYPE(ct.c_int)(_cancel_requested)


def _prior_args(p: _Problem) -> list[Arg]:
    """mxn_fit_set_priors' arguments, in its order (n = 0 without priors)."""
    rows = p.priors
    return [
        ("i", len(rows)),
        ("ints", [r.col for r in rows]),
        ("ints", [r.transform for r in rows]),
        ("doubles", [r.lo for r in rows]),
        ("doubles", [r.hi for r in rows]),
        ("doubles", [r.scale for r in rows]),
        ("doubles", [r.mult for r in rows]),
    ]


def _library() -> ct.CDLL:
    import mxlpy_native  # noqa: PLC0415

    lib = mxlpy_native.load()
    lib.mxn_fit_set_fns.argtypes = [ct.c_void_p] * 4
    lib.mxn_fit_set_fns.restype = None
    lib.mxn_fit_set_cancel_fn.argtypes = [ct.c_void_p]
    lib.mxn_fit_set_cancel_fn.restype = None
    lib.mxn_fit_set_priors.restype = ct.c_int
    lib.mxn_fit_set_priors.argtypes = [ct.c_int, _IP, _IP, _DP, _DP, _DP, _DP]
    lib.mxn_fit_init.restype = ct.c_int
    lib.mxn_fit_init.argtypes = [
        ct.c_int, _DP, ct.c_int, _DP, ct.c_int, _IP, _IP,
        ct.c_int, _IP, _IP, _DP,
        ct.c_int, _IP, ct.c_int, _IP,
        _IP, _IP, ct.c_int, _DP, _DP,
        ct.c_int, _DP, _DP, ct.c_int, ct.c_int,
        ct.c_double, ct.c_double, ct.c_double, ct.c_double,
    ]  # fmt: skip
    lib.mxn_fit_chunk.restype = ct.c_int
    lib.mxn_fit_chunk.argtypes = [ct.c_int]
    lib.mxn_fit_residual_norm.restype = ct.c_double
    lib.mxn_fit_residual_norm.argtypes = []
    lib.mxn_fit_failed_experiment.restype = ct.c_int
    lib.mxn_fit_failed_experiment.argtypes = []
    lib.mxn_fit_params.restype = None
    lib.mxn_fit_params.argtypes = [_DP]
    lib.mxn_fit_free.restype = None
    lib.mxn_fit_free.argtypes = []
    return lib


class _LlvmFit:
    """mxlpy-native's mxn_fit_* through ctypes."""

    def __init__(self) -> None:
        self.lib = _library()

    def set_fns(self, pointers: list[int]) -> None:
        self.lib.mxn_fit_set_fns(*pointers)

    def set_cancel(self, *, on: bool) -> None:
        self.lib.mxn_fit_set_cancel_fn(
            ct.cast(_CANCEL_CALLBACK, ct.c_void_p) if on else None
        )

    def set_priors(self, args: list[Arg]) -> int:
        return int(call_llvm(self.lib.mxn_fit_set_priors, args))

    def init(self, args: list[Arg]) -> int:
        return int(call_llvm(self.lib.mxn_fit_init, args))

    def chunk(self, maxfev: int) -> int:
        return int(self.lib.mxn_fit_chunk(maxfev))

    def residual_norm(self) -> float:
        return float(self.lib.mxn_fit_residual_norm())

    def failed_experiment(self) -> int:
        return int(self.lib.mxn_fit_failed_experiment())

    def params(self, n: int) -> Array:
        out = np.zeros(max(n, 1))
        call_llvm(self.lib.mxn_fit_params, [("out", out)])
        return out[:n]

    def free(self) -> None:
        self.lib.mxn_fit_free()

    def call(self, name: str, args: list[Arg]) -> Any:
        return call_llvm(getattr(self.lib, name), args)

    def host(self, host: _tree.HostEvaluator) -> tuple[int, Any]:
        """The host experiments' function address, and what keeps it alive."""
        fn = _tree.llvm_host(host)
        return int(ct.cast(fn, ct.c_void_p).value or 0), fn


class _WasmFit:
    """solvers.wasm's mxn_fit_* through wasmtime.

    mxn_fit_init copies every input (mxl-solvers' jacobian_init memcpys the
    parameters, exp_problem_init ALLOC_COPYs the experiments), so `call_wasm`
    frees the input buffers right after it. Only the parameters' out-buffer
    outlives a call, read right away, as memory can move when it grows.

    A trap rebuilds the runtime (see `wasm_backend._Runtime`) and raises
    `NativeUnsupported`. The fit's buffers and its C state died with the old
    instance, so nothing is freed into the new one.
    """

    def __init__(self) -> None:
        from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

        self.rt = _runtime()
        self.trapped = False

    def _call(self, name: str, args: list[Arg]) -> Any:
        import wasmtime as wt  # noqa: PLC0415

        try:
            return call_wasm(self.rt, name, args)
        except wt.Trap as e:
            self.trapped = True
            raise NativeUnsupported(_trapped(e)) from e

    def set_fns(self, pointers: list[int]) -> None:
        self._call("mxn_fit_set_fns", [("i", p) for p in pointers])

    def set_cancel(self, *, on: bool) -> None:
        if self.trapped:
            return
        index = self.rt.host_index(_cancel_requested) if on else 0
        self._call("mxn_fit_set_cancel_fn", [("i", index)])

    def set_priors(self, args: list[Arg]) -> int:
        return int(self._call("mxn_fit_set_priors", args))

    def init(self, args: list[Arg]) -> int:
        return int(self._call("mxn_fit_init", args))

    def chunk(self, maxfev: int) -> int:
        return int(self._call("mxn_fit_chunk", [("i", maxfev)]))

    def residual_norm(self) -> float:
        return float(self._call("mxn_fit_residual_norm", []))

    def failed_experiment(self) -> int:
        return int(self._call("mxn_fit_failed_experiment", []))

    def params(self, n: int) -> Array:
        out = np.zeros(max(n, 1))
        self._call("mxn_fit_params", [("out", out)])
        return out[:n]

    def free(self) -> None:
        if not self.trapped:
            self._call("mxn_fit_free", [])

    def call(self, name: str, args: list[Arg]) -> Any:
        return self._call(name, args)

    def host(self, host: _tree.HostEvaluator) -> tuple[int, Any]:
        """The host experiments' table index (one per runtime), and its slot."""
        slot = _tree.wasm_host(host, self.rt)
        return slot.index, slot


def _trapped(e: Exception) -> str:
    """The fallback reason for a wasm trap: its first line, without the backtrace."""
    text = str(e).strip()
    return f"the wasm backend trapped ({text.splitlines()[0] if text else type(e).__name__})"


def _adapter(backend: str) -> _LlvmFit | _WasmFit:
    return _WasmFit() if backend == "wasm" else _LlvmFit()


def _run(
    p: _Problem, *, solver: int, rtol: float, atol: float, ss_tol: float, max_nfev: int
) -> tuple[int, Array, int]:
    from mxlpy.integrators._native.interrupt import interruptible  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    fit = _adapter(p.backend)
    args = _init_args(p, solver=solver, rtol=rtol, atol=atol, ss_tol=ss_tol)
    with _LOCK:
        fit.set_fns(pointers(p.compiled))
        # Polled after every evaluation, also those of init. `interruptible`
        # stops the running ODE solve, which C takes for a failed evaluation
        fit.set_cancel(on=True)
        try:
            # Taken over by the next init: every fit sets them, so none leak
            if (rc := fit.set_priors(_prior_args(p))) != 0:
                msg = f"the compiled fit couldn't store its priors (code {rc})"
                raise NativeUnsupported(msg)
            with interruptible(p.backend):
                rc = fit.init(args)
            if rc == _START_FAILED:
                msg = (
                    "the model can't be simulated at the start values (experiment "
                    f"{fit.failed_experiment()})"
                )
                raise _StartFailed(msg)
            if rc != 0:
                msg = f"the compiled fit couldn't start (code {rc})"
                raise NativeUnsupported(msg)
            info, used = _OUT_OF_EVALUATIONS, 0
            while info == _OUT_OF_EVALUATIONS and used < max_nfev:
                _check_cancelled()
                # Each chunk restarts lmder (fresh work arrays), so the chunk
                # size is part of the result: the same on both backends
                n = min(_MAXFEV_CHUNK, max_nfev - used)
                with interruptible(p.backend):
                    info = fit.chunk(n)
                used += n
            pars = fit.params(len(p.pars))
            failed = fit.failed_experiment()
        finally:
            fit.set_cancel(on=False)
            fit.free()
    if info == _CANCELLED:
        _check_cancelled()
        # The token was reset between the poll and here: still a cancelled fit
        raise Cancelled
    return info, pars, failed


###############################################################################
# Entry point
###############################################################################


def _solver_settings(runner: object) -> tuple[str, int, float, float]:
    """Backend, solver and tolerances of the runner's Native integrator, else its defaults.

    The backend is the integrator's if it is Native with backend "llvm" or
    "wasm". "auto" and other integrators take Native's order (`_pick_backend`:
    llvm, else wasm); none working raises `NativeUnsupported` (scipy fallback).
    A named backend that can't be used raises ImportError like Native does,
    rather than silently fitting with another one. `Sundials` fits with the
    compiled CVODE of its method (BDF or Adams), with its tolerances.
    """
    from mxlpy.analysis._native_tree import solver_settings  # noqa: PLC0415
    from mxlpy.forward_sensitivities._core import (  # noqa: PLC0415
        _is_sundials,
    )
    from mxlpy.forward_sensitivities._core import (  # noqa: PLC0415
        _unwrap as unwrap_integrator,
    )
    from mxlpy.integrators._native.compiled import native_options  # noqa: PLC0415
    from mxlpy.integrators.int_native import Native, _pick_backend  # noqa: PLC0415

    integrator = getattr(runner, "integrator", None)
    try:
        native_options(integrator)  # type: ignore[arg-type]
    except NativeUnsupported:
        # Not Native (or "auto" with no backend working): the integrator's
        # method and tolerances where it names them, else Native's defaults
        try:
            backend = _pick_backend()
        except ImportError as e:
            raise NativeUnsupported(str(e)) from e
        base, keywords = unwrap_integrator(integrator or DefaultIntegrator)  # type: ignore[arg-type]
        kwargs = cast(dict[str, Any], keywords)
        defaults: Any = Native
        if base is Auto:
            kwargs = {"method": "CVODE_BDF"} | kwargs
        if _is_sundials(cast(Any, base)):
            defaults = base
            method = kwargs.get("method", cast(Any, base).method)
            kwargs = kwargs | {"method": _SUNDIALS_METHODS.get(method, method)}

        def get(name: str) -> Any:
            return kwargs.get(name, getattr(defaults, name))

    else:
        # Native: the one resolver of its settings, shared with the op-tree executor
        s = solver_settings(integrator)  # type: ignore[arg-type]
        return s.backend, s.solver, s.rtol, s.atol
    method = get("method")
    if method not in SOLVERS:
        msg = f"the compiled loop supports the methods {list(SOLVERS)}, not {method!r}"
        raise NativeUnsupported(msg)
    return backend, SOLVERS[method], float(get("rtol")), float(get("atol"))


def _into_boxes(
    parameters: dict[str, float], priors: list[_PriorRow], log: set[str]
) -> dict[str, float]:
    """The minimizer's parameters, moved by a few ULP into the hard boxes if needed.

    lmder_bc ends exactly on a bound when it's active, in the compiled loop's
    space (x = ln theta for log-fitted values). The round trip theta = exp(x),
    p = log10(theta), theta = 10**p the residual makes can land a ULP outside
    the box, where the box's pseudo-residual (and so the loss) is infinite.
    """
    out = dict(parameters)
    for name in dict.fromkeys(r.name for r in priors if r.scale == 0):
        rows = [r for r in priors if r.name == name]
        p = out[name]
        for _ in range(64):
            value = 10**p if name in log else p
            if all(r.contains(value) for r in rows):
                break
            # Outside means past a bound: step towards the other one
            above = any(r.scale == 0 and value > r.hi_value for r in rows)
            p = math.nextafter(p, -math.inf if above else math.inf)
        out[name] = p
    return out


def _off_box_edges(
    values: dict[str, float], priors: list[_PriorRow], log: set[str]
) -> dict[str, float]:
    """Log-fitted start values within 1e-12 of a hard box's bound moved 1e-12 inside it.

    A start on a bound is legal, but log-fitted values make round trips that
    are a few ULP off (up to about |ln theta| / 2): theta = 10**log10(p0) from
    the minimizer's log10 space, and exp(ln theta) in the compiled loop, which
    fits x = ln theta. Either can land just outside the box.
    """
    out = dict(values)
    for r in priors:
        v = out[r.name]
        if r.name not in log or r.scale != 0 or r.transform != 0:
            continue
        mid = (r.lo + r.hi) / 2
        if abs(v - r.lo) <= 1e-12 * abs(r.lo):
            out[r.name] = min(r.lo * (1 + 1e-12), mid)
        elif abs(v - r.hi) <= 1e-12 * abs(r.hi):
            out[r.name] = max(r.hi * (1 - 1e-12), mid)
    return out


def least_squares(
    residual_fn: Residual,
    p0: dict[str, float],
    bounds: Bounds,
    *,
    max_nfev: int,
) -> Result[OptimisationState]:
    """Levenberg-Marquardt least squares in compiled code.

    The backend of `LeastSquaresMinimizer(method="lm", backend="native")`.
    Integrates with the method and tolerances of the runner's `Native`
    integrator (Radau, LSODA, CVODE_BDF or CVODE_Adams), the CVODE of a
    `Sundials` integrator's method, or Native's defaults for other integrators.
    Runs compiled on Native's llvm or wasm backend: the runner's if its `Native`
    names one, else the first that works (llvm, then wasm). A named backend that
    can't be used raises ImportError.
    Priors run compiled: Normal, LogNormal and SoftBounds as extra residual
    rows, Uniform and LogUniform as bounds of the fitted (possibly log)
    parameter (cminpack's `lmder_bc`, which never evaluates outside the box),
    also with some of their parameters fixed and with a weight. A start
    outside the support of a prior (outside a Uniform's or LogUniform's
    bounds, or <= 0 under a LogNormal or log SoftBounds) is a failed fit (like
    the scipy backend's, so a multi-start fit keeps its other starts), and a
    fit ending on a Uniform's or LogUniform's bound warns.
    The scipy backend keeps Uniform and LogUniform as pseudo-residual rows
    (zero inside the box): at a MAP on a bound the two backends can stop at
    slightly different points, the compiled loop exactly on the bound.
    Analysis-scenario conditions and joint fits run as op-tree fits
    (`_native_tree`): each `from` prefix once per evaluation, a condition the
    executor can't run (no scenario, an edit in a `from` chain, ...) as a host
    experiment evaluated in Python within the same compiled loop, a moving
    switch time as one re-lowered at every θ and run on the C executor,
    logged at INFO with its reason.
    Fits the compiled loop can't express fall back to the scipy backend with a
    one-time warning: models that don't lower or use arrays, events whose
    functions don't compile or whose times have no derivative, a `postprocess_fn`, fitted initial values or initial values depending on
    fitted parameters, relative noise, other priors (Laplace, Beta, Skewnorm,
    GaussianKde) and penalties, joint fits none of whose conditions runs in
    the tree, conditions on different integrators, no working Native backend,
    and a trap in the wasm backend (for that fit only).
    """
    # Progress tracking can't see into the compiled loop, only the fallbacks
    tracked_fn, residual_fn = residual_fn, untracked(residual_fn)
    try:
        residual, log, penalised = _unwrap(residual_fn)
    except TypeError:
        if not callable(getattr(residual_fn, "residuals", None)):
            raise
        # e.g. joint fits, whose residual vectors span several models
        _warn_once(
            "Fitting with scipy instead of the compiled loop, as it needs residual vectors"
        )
        return LeastSquaresMinimizer(method="lm", max_nfev=max_nfev)(
            tracked_fn, p0, bounds
        )
    if isinstance(residual, GradientResidual) and model_events(residual.settings.model):
        residual = _as_scenario(residual)
    to_inner = getattr(residual_fn, "to_inner", lambda x: x)
    values = cast(dict[str, float], to_inner(p0))
    if isinstance(residual, _JointGradient) or residual.kind == "scenario":
        return _least_squares_tree(
            residual,
            values,
            log,
            penalised,
            tracked_fn,
            p0=p0,
            bounds=bounds,
            max_nfev=max_nfev,
        )
    runner = residual.settings.runner
    try:
        backend, solver, rtol, atol = _solver_settings(runner)
        names = list(values)
        priors = [] if penalised is None else _prior_rows(penalised, names)
        values = _off_box_edges(values, priors, log)
        if outside := [r.name for r in priors if not r.contains(values[r.name])]:
            msg = f"p0 of {outside[0]!r} lies outside the support of its prior"
            return Result(FitFailure(extra_info=[msg]))
        problem = _build(residual, values, log, backend)
        problem.priors = priors
        info, pars, failed = _run(
            problem,
            solver=solver,
            rtol=rtol,
            atol=atol,
            ss_tol=float(getattr(runner, "tolerance", 1e-6)),
            max_nfev=max_nfev,
        )
    except _StartFailed as e:
        return Result(FitFailure(extra_info=[str(e)]))
    except NativeUnsupported as e:
        _apply_updates(values, residual.settings)
        _warn_once(f"Fitting with scipy instead of the compiled loop, as {e}")
        return LeastSquaresMinimizer(method="lm", max_nfev=max_nfev)(
            tracked_fn, p0, bounds
        )
    fitted = {k: float(pars[i]) for k, i in zip(values, problem.theta, strict=True)}
    return _finish(
        fitted, info, failed=str(failed), priors=priors, log=log, tracked_fn=tracked_fn
    )


def _finish(
    fitted: dict[str, float],
    info: int,
    *,
    failed: str,
    priors: list[_PriorRow],
    log: set[str],
    tracked_fn: Residual,
) -> Result[OptimisationState]:
    """The minimizer's result from the compiled loop's fitted (natural) values."""
    for name in dict.fromkeys(r.name for r in priors if r.at_edge(fitted[r.name])):
        _LOGGER.warning(
            "The fit stopped at the edge of the support of the prior of %r", name
        )
    # Back to the minimizer's (possibly log10) parameters
    parameters = {k: float(np.log10(v)) if k in log else v for k, v in fitted.items()}
    parameters = _into_boxes(parameters, priors, log)
    # Through the tracker, so the callback sees the optimum
    loss = tracked_fn(parameters)
    if info not in _CONVERGED or not np.isfinite(loss):
        msg = (
            "Compiled least squares stopped: the model failed at every one of 8 steps "
            "in a row, or its sensitivities at the best parameters so far (last in "
            f"experiment {failed})"
            if info == _EVALUATIONS_FAILED
            else f"Compiled least squares stopped with MINPACK info {info}"
        )
        _LOGGER.warning(msg)
        return Result(FitFailure(extra_info=[msg]))
    return Result(OptimisationState(parameters=parameters, residual=float(loss)))


def _as_scenario(residual: GradientResidual) -> GradientResidual:
    """A plain fit as that of a scenario: only the op tree runs events."""
    s = residual.settings
    sim: dict[str, Any]
    match residual.kind:
        case "steady_state":
            sim = {"kind": "steadyState"}
        case "time_course":
            # (at the data's times)
            sim = {"kind": "timeCourse", "tEval": []}
        case "protocol_time_course":
            protocol = _normalise_protocol_index(cast("pd.DataFrame", s.protocol))
            ends = protocol.index.total_seconds()  # type: ignore[attr-defined]
            steps = [
                {
                    "duration": float(d),
                    "set": {
                        str(k): v if isinstance(v, dict) else float(v)
                        for k, v in row.items()
                    },
                }
                for d, (_, row) in zip(
                    np.diff(ends, prepend=0.0), protocol.iterrows(), strict=True
                )
            ]
            sim = {"kind": "protocol", "steps": steps}
        case _:
            return residual
    scenario = Scenario(name=residual.kind, simulate=sim)
    return GradientResidual(scenario_residual, replace(s, scenario=scenario))


def _tree_parts(
    residual: GradientResidual | _JointGradient,
) -> list[tuple[GradientResidual, dict[str, str], float]]:
    """The fit's conditions: each residual, its source, its squares factor.

    The source maps each model parameter a part fits to the fitted name it
    reads (itself, but for condition-specific names). A single residual
    keeps factor 1 (as the flat compiled fit); a joint fit's parts are
    weighted like `_JointGradient.residuals`.
    """
    if isinstance(residual, GradientResidual):
        return [(residual, {k: k for k in residual.settings.p_names}, 1.0)]
    factors = residual._factors()  # noqa: SLF001
    sources = (
        residual.sources
        if isinstance(residual, _RenamedJoint)
        else [{k: k for k in names} for names in residual.names]
    )
    return [
        (part, dict(src), float(c))
        for part, src, c in zip(residual.parts, sources, factors, strict=True)
    ]


def _least_squares_tree(
    residual: GradientResidual | _JointGradient,
    values: dict[str, float],
    log: set[str],
    penalised: _PenalisedGradient | None,
    tracked_fn: Residual,
    *,
    p0: dict[str, float],
    bounds: Bounds,
    max_nfev: int,
) -> Result[OptimisationState]:
    """Scenario conditions (and joint fits) as an op-tree fit (`_native_tree`, #296)."""
    try:
        parts = _tree_parts(residual)
    except TypeError as e:
        _warn_once(f"Fitting with scipy instead of the compiled loop, as {e}")
        return LeastSquaresMinimizer(method="lm", max_nfev=max_nfev)(
            tracked_fn, p0, bounds
        )
    names = list(values)
    try:
        backend, solver, rtol, atol = _common_settings(parts)
        priors = [] if penalised is None else _prior_rows(penalised, names)
        values = _off_box_edges(values, priors, log)
        if outside := [r.name for r in priors if not r.contains(values[r.name])]:
            msg = f"p0 of {outside[0]!r} lies outside the support of its prior"
            return Result(FitFailure(extra_info=[msg]))
        for part, source, _ in parts:
            _apply_updates({k: values[v] for k, v in source.items()}, part.settings)
        labels = getattr(residual, "labels", None)
        fit = _tree.build(parts, names, backend, labels=labels)
        info, theta, failed = _run_tree(
            fit,
            residual,
            parts,
            theta0=[values[k] for k in names],
            log=[int(k in log) for k in names],
            priors=priors,
            solver=solver,
            rtol=rtol,
            atol=atol,
            max_nfev=max_nfev,
        )
    except _StartFailed as e:
        return Result(FitFailure(extra_info=[str(e)]))
    except NativeUnsupported as e:
        for part, source, _ in parts:
            _apply_updates({k: values[v] for k, v in source.items()}, part.settings)
        _warn_once(f"Fitting with scipy instead of the compiled loop, as {e}")
        return LeastSquaresMinimizer(method="lm", max_nfev=max_nfev)(
            tracked_fn, p0, bounds
        )
    fitted = {k: float(theta[i]) for i, k in enumerate(names)}
    return _finish(
        fitted, info, failed=failed, priors=priors, log=log, tracked_fn=tracked_fn
    )


def _common_settings(
    parts: list[tuple[GradientResidual, dict[str, str], float]],
) -> tuple[str, int, float, float]:
    """`_solver_settings` of the conditions' runners, which must agree."""
    settings = {_solver_settings(p.settings.runner) for p, _, _ in parts}
    if len(settings) != 1:
        msg = "the conditions use different integrators"
        raise NativeUnsupported(msg)
    [only] = settings
    return only


class _ExactJacobian(GradientResidual):
    """A native host experiment's residual: its Jacobian never by finite differences.

    A moving condition's Jacobian is its forward sensitivities with the exact
    switch-time terms; where they fail, the evaluation fails (a rejected
    step) instead of differencing across the moving boundaries. A
    `postprocess_fn` is differenced on its own, along the sensitivities of
    the values it takes (`_derivative`), without simulating again.
    """

    # the columns of the frame a `postprocess_fn` takes
    _columns: list[str]

    def _forward_problem(self) -> str | None:
        return self._sensitivity_problem()

    def _postprocessed(self, frame: pd.DataFrame) -> pd.DataFrame:
        """As `GradientResidual._postprocessed`; raises if the run ends before the data.

        A trial θ that shortens the protocol past an observation fails (a
        rejected step) instead of dropping that observation's residual, which
        would reward the optimizer for shortening it.
        """
        if not self._steady:
            # a time the run didn't reach is a row of NaN; checked before a
            # `postprocess_fn`, which may give such rows itself (e.g. `diff`)
            at_data = _align_time(frame, self.settings.data.index)
            gone = at_data.index[at_data.isna().all(axis=1)]
            if len(gone) > 0:
                msg = (
                    f"the data times {[float(t) for t in gone]} are past the run's end"
                )
                raise ValueError(msg)
        self._columns = list(frame.columns)
        return super()._postprocessed(frame)

    def _derivative(
        self, sens: ForwardSensitivities, name: str, updates: dict[str, float]
    ) -> pd.DataFrame:
        """As `GradientResidual._derivative`, through a `postprocess_fn`.

        The function's directional derivative along S_θ = d frame / dθ, by
        central differences (one-sided where one side isn't finite). Entries
        the frame lacks (NaN, a value the row's structure doesn't have) don't
        move.
        """
        if (postprocess := self.settings.postprocess_fn) is None:
            return super()._derivative(sens, name, updates)
        self._predict(updates)  # sets `_columns`
        frame = sens.simulated.loc[:, self._columns]
        s = sens.derivatives[name].loc[:, self._columns].where(frame.notna(), 0.0)
        # cube root of the double precision, the optimal relative central step
        h = 6e-6 * (abs(updates[name]) or 1.0)

        def at(step: float) -> pd.DataFrame:
            # a new frame every time: the function may change it in place
            return postprocess(frame + step * s).loc[:, self.names]

        up, base, down = at(h), at(0.0), at(-h)
        d = (up - down) / (2 * h)
        for one_sided in ((up - base) / h, (base - down) / h):
            d = d.where(np.isfinite(d), one_sided)
        if (~np.isfinite(d) & np.isfinite(base)).any(axis=None):
            msg = f"the postprocess_fn has no finite derivative w.r.t. {name!r}"
            raise ValueError(msg)
        return d

    def _on_python(self, scenario: str, reason: str) -> None:
        _warn_once(
            f"Scenario {scenario!r} of a fit's moving condition runs its"
            f" sensitivities in Python (slower) instead of compiled code: {reason}"
        )

    def _fall_back(self, reason: str) -> None:
        # this evaluation fails; the next trial point tries forward again (a
        # bad duration at one θ isn't a reason to give up on them)
        raise RuntimeError(reason)

    def _finite_difference(self, updates: dict[str, float]) -> Array:
        del updates
        msg = "forward sensitivities failed (a moving condition isn't differenced)"
        raise RuntimeError(msg)


def _uncompiled_events(part: GradientResidual, backend: str) -> bool:
    """Whether the part's model has events Native can't run."""
    from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415
    from mxlpy.analysis._ops import Executor  # noqa: PLC0415

    model = part.settings.model
    if not getattr(model, "_events", None):
        return False
    try:
        nt._compiled_model(  # noqa: SLF001
            Executor(model, cast("Any", None), in_place=True),
            (),
            backend,
            with_events=True,
        )
    except NativeUnsupported as e:
        _LOGGER.info("A fit condition keeps its runner's integrator: %s", e)
        return True
    return False


def _on_native(
    part: GradientResidual,
    backend: str,
    solver: int,
    rtol: float,
    atol: float,
    *,
    exact: bool = False,
) -> GradientResidual:
    """`part` with its runner on the tree's Native solver (one engine per fit).

    Host experiments then integrate (and differentiate) with the same C
    solver and tolerances as the tree's nodes, whatever the runner's own
    integrator. A runner without an integrator stays as it is, and so does
    that of a model with events Native can't compile.
    """
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    kind = _ExactJacobian if exact else GradientResidual
    runner = part.settings.runner
    if not hasattr(runner, "integrator") or _uncompiled_events(part, backend):
        return kind(part.fn.func, part.settings) if exact else part
    method = {v: k for k, v in SOLVERS.items()}[solver]
    integrator = partial(
        Native,
        backend=cast(Any, backend),
        method=cast(Any, method),
        rtol=rtol,
        atol=atol,
    )
    try:
        runner = replace(cast(Any, runner), integrator=integrator)
    except TypeError:
        return kind(part.fn.func, part.settings) if exact else part
    settings = replace(part.settings, runner=runner)
    return kind(part.fn.func, settings)


def _host_rows(
    residual: GradientResidual | _JointGradient,
    parts: list[tuple[GradientResidual, dict[str, str], float]],
    hosts: list[_tree.HostPart],
    settings: tuple[str, int, float, float],
) -> Any:
    """`evaluate(part, updates, want_jac)` of the host experiments `hosts`.

    Each runs on the tree's Native solver; a native host (a moving condition)
    with exact Jacobians only (`_ExactJacobian`).
    """
    on_native = {
        h.index: _on_native(parts[h.index][0], *settings, exact=h.native) for h in hosts
    }

    def evaluate(
        i: int,
        updates: dict[str, float],
        want_jac: bool,  # noqa: FBT001
    ) -> tuple[Array, Array | None]:
        _, _, c = parts[i]
        part = on_native[i]
        if isinstance(residual, _JointGradient):
            sub = residual._sub(i, updates)  # noqa: SLF001
            res = np.sqrt(c) * part.residuals(sub)
            jac = (
                np.sqrt(c) * residual._pull(i, updates, part.jacobian(sub))  # noqa: SLF001
                if want_jac
                else None
            )
            return res, jac
        res = part.residuals(updates)
        return res, part.jacobian(updates) if want_jac else None

    return evaluate


def _set_hosts(
    adapter: _LlvmFit | _WasmFit, fit: _tree.TreeFit, host: _tree.HostEvaluator
) -> Any:
    """Register the host experiments for the next init; what keeps their function alive."""
    address, keep = adapter.host(host)
    args: list[Arg] = [
        ("i", len(fit.hosts)),
        ("ints", [p.rows for p in fit.hosts]),
        ("ptr", address),
    ]
    if (rc := int(adapter.call("mxn_fit_tree_host", args))) != 0:
        msg = f"the compiled fit couldn't store its host conditions (code {rc})"
        raise NativeUnsupported(msg)
    return keep


def _run_tree(
    fit: _tree.TreeFit,
    residual: GradientResidual | _JointGradient,
    parts: list[tuple[GradientResidual, dict[str, str], float]],
    *,
    theta0: list[float],
    log: list[int],
    priors: list[_PriorRow],
    solver: int,
    rtol: float,
    atol: float,
    max_nfev: int,
) -> tuple[int, Array, str]:
    """The op-tree fit in C: (MINPACK info, θ, the last failed condition)."""
    from mxlpy.integrators._native.interrupt import interruptible  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    adapter = _adapter(fit.backend)
    host = _tree.HostEvaluator(
        fit,
        _host_rows(
            residual,
            parts,
            fit.hosts,
            (fit.backend, solver, rtol, atol),
        ),
    )
    prior_args: list[Arg] = [
        ("i", len(priors)),
        ("ints", [r.col for r in priors]),
        ("ints", [r.transform for r in priors]),
        ("doubles", [r.lo for r in priors]),
        ("doubles", [r.hi for r in priors]),
        ("doubles", [r.scale for r in priors]),
        ("doubles", [r.mult for r in priors]),
    ]
    with _LOCK:
        handles = _tree.register(fit, adapter.call)
        keep: Any = None
        _tree._ACTIVE.host = host  # noqa: SLF001
        adapter.set_cancel(on=True)
        try:
            if (rc := adapter.set_priors(prior_args)) != 0:
                msg = f"the compiled fit couldn't store its priors (code {rc})"
                raise NativeUnsupported(msg)
            args = _tree.init_args(
                fit, handles, theta0, log, solver=solver, rtol=rtol, atol=atol
            )
            # last before init, which consumes them (also when it fails)
            if fit.hosts:
                keep = _set_hosts(adapter, fit, host)
            with interruptible(fit.backend):
                rc = int(adapter.call("mxn_fit_init_tree", args))
            if host.interrupt is not None:
                raise host.interrupt
            if rc == _START_FAILED:
                name = fit.failed_name(adapter.failed_experiment())
                msg = f"the model can't be simulated at the start values ({name})"
                if any(h.model.events is not None for h in fit.handles):
                    msg += ", or one of its events has no derivative there"
                if host.errors:
                    msg += f": {host.errors[-1]}"
                raise _StartFailed(msg)
            if rc != 0:
                msg = f"the compiled fit couldn't start (code {rc})"
                raise NativeUnsupported(msg)
            info, used = _OUT_OF_EVALUATIONS, 0
            while info == _OUT_OF_EVALUATIONS and used < max_nfev:
                _check_cancelled()
                n = min(_MAXFEV_CHUNK, max_nfev - used)
                with interruptible(fit.backend):
                    info = adapter.chunk(n)
                used += n
            if host.interrupt is not None:
                raise host.interrupt
            theta = adapter.params(len(theta0))
            failed = fit.failed_name(adapter.failed_experiment())
        finally:
            _tree._ACTIVE.host = None  # noqa: SLF001
            adapter.set_cancel(on=False)
            adapter.free()
            if not getattr(adapter, "trapped", False):
                for h in handles:
                    adapter.call("mxn_model_remove", [("i", h)])
            if isinstance(keep, _tree.WasmSlot):
                keep.release()
            del keep
    for e in host.errors:
        _LOGGER.debug("A host condition failed", exc_info=e)
    if info == _CANCELLED:
        _check_cancelled()
        raise Cancelled
    return info, theta, failed
