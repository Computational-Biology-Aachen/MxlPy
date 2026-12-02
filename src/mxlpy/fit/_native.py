# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Levenberg-Marquardt fits running entirely in compiled code.

The model, its forward sensitivities (`dS/dt = J S + df/dtheta`, by forward-mode
differentiation of the lowered model) and the derived targets with their gradients
are compiled by the Native integrator's LLVM backend. mxlpy-native's `mxn_fit_*`
then runs cminpack's `lmder` over them, with one augmented solve per Jacobian.
Problems the compiled loop can't express fall back to the scipy backend.

The backend of `LeastSquaresMinimizer(method="lm", backend="native")`.
"""

from __future__ import annotations

import ctypes as ct
import functools
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._ode_builder import OdeModelBuilder
from mxlpy.fit._gradient import GradientResidual, _TransformedGradient
from mxlpy.fit.callbacks import untracked
from mxlpy.fit.losses import GaussianNll, as_noise
from mxlpy.fit.penalties import _Penalised
from mxlpy.fit.residuals import _apply_updates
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
from mxlpy.parallel import _check_cancelled
from mxlpy.types import FitFailure, Result

if TYPE_CHECKING:
    from mxlpy.minimizers.abstract import Bounds, Residual
    from mxlpy.types import Array

__all__ = ["least_squares"]

_LOGGER = logging.getLogger(__name__)
_WARNED: set[str] = set()

_DP = ct.POINTER(ct.c_double)
_IP = ct.POINTER(ct.c_int)
_SOLVERS = {"Radau": 0, "LSODA": 3}
_TARGET_STATE, _TARGET_DERIVED = 0, 1
_TIME_COURSE, _STEADY_STATE = 0, 1
_MAXFEV_CHUNK = 100
# MINPACK info codes: 1-4 converged, 5 out of evaluations
_CONVERGED = range(1, 5)
_OUT_OF_EVALUATIONS = 5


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

    `compiled` holds the loaded functions themselves, so evicting their cache
    entries can't free code whose addresses the compiled loop runs.
    """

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
    pointers: list[int] = field(default_factory=list)


def _unwrap(residual_fn: Residual) -> tuple[GradientResidual, set[str]]:
    if isinstance(residual_fn, _TransformedGradient) and isinstance(
        residual_fn.inner, GradientResidual
    ):
        return residual_fn.inner, set(residual_fn.log)
    if isinstance(residual_fn, GradientResidual):
        return residual_fn, set()
    msg = "The native backend needs residual vectors, fit with one of the residual functions of mxlpy.fit.residuals"
    raise TypeError(msg)


def _build(
    residual: GradientResidual, values: dict[str, float], log: set[str]
) -> _Problem:
    from mxlpy.integrators._native.backends import problem  # noqa: PLC0415

    if (reason := problem("llvm")) is not None:
        raise NativeUnsupported(reason)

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
    if getattr(model, "_events", None):
        msg = "the model has events"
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

    data = s.data
    names = residual.names
    derived = [n for n in names if n not in var_names]
    target_kind = [_TARGET_STATE if n in var_names else _TARGET_DERIVED for n in names]
    target_index = [
        var_names.index(n) if n in var_names else derived.index(n) for n in names
    ]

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
    # the start values, so their failures are retried by the next fit.
    wrt = list(values)
    plain = shared_plain(model, "llvm", low.par_names)
    augmented = shared_augmented(
        model, wrt, 0, backend="llvm", plain=plain, retry_checks=True
    )
    compiled = [plain.compiled, augmented]
    if derived:
        compiled += shared_derived(
            model,
            wrt,
            derived,
            backend="llvm",
            par_names=low.par_names,
            retry_checks=True,
        )
    pointers = [f.address for f in compiled] + [0] * (4 - len(compiled))

    return _Problem(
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
        pointers=pointers,
    )


def _library() -> ct.CDLL:
    import mxlpy_native  # noqa: PLC0415

    lib = mxlpy_native.load()
    lib.mxn_fit_set_fns.argtypes = [ct.c_void_p] * 4
    lib.mxn_fit_set_fns.restype = None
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
    lib.mxn_fit_params.restype = None
    lib.mxn_fit_params.argtypes = [_DP]
    lib.mxn_fit_free.restype = None
    return lib


def _ints(values: list[int]) -> Any:
    return (ct.c_int * max(len(values), 1))(*values)


def _doubles(values: Array | list[float]) -> Any:
    values = np.ascontiguousarray(values, dtype=float)
    return (ct.c_double * max(len(values), 1))(*values)


def _run(
    p: _Problem, *, solver: int, rtol: float, atol: float, ss_tol: float, max_nfev: int
) -> tuple[int, Array]:
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    lib = _library()
    n_targets, n_points = len(p.target_kind), len(p.data_t)
    with _LOCK:
        lib.mxn_fit_set_fns(*p.pointers)
        rc = lib.mxn_fit_init(
            len(p.y0), _doubles(p.y0), len(p.pars), _doubles(p.pars),
            len(p.theta), _ints(p.theta), _ints(p.log),
            n_targets, _ints(p.target_kind), _ints(p.target_index), _doubles(p.target_scale),
            len(p.ovr_idx), _ints(p.ovr_idx), 1, _ints([p.exp_kind]),
            _ints([len(p.seg_t_end)]), _ints([n_points]), len(p.seg_t_end),
            _doubles(p.seg_t_end), _doubles(p.seg_ovr),
            n_points, _doubles(p.data_t), _doubles(p.data_y), p.n_derived, solver,
            rtol, atol, ss_tol, 1e6,
        )  # fmt: skip
        if rc != 0:
            lib.mxn_fit_free()
            msg = f"the compiled fit couldn't start (code {rc})"
            raise NativeUnsupported(msg)
        try:
            info, used = _OUT_OF_EVALUATIONS, 0
            while info == _OUT_OF_EVALUATIONS and used < max_nfev:
                _check_cancelled()
                info = lib.mxn_fit_chunk(min(_MAXFEV_CHUNK, max_nfev - used))
                used += _MAXFEV_CHUNK
            out = (ct.c_double * len(p.pars))()
            lib.mxn_fit_params(out)
        finally:
            lib.mxn_fit_free()
    return int(info), np.array(out[:], dtype=float)


###############################################################################
# Entry point
###############################################################################


def _solver_settings(runner: object) -> tuple[int, float, float]:
    """Solver and tolerances of the runner's Native integrator, else its defaults."""
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    integrator = getattr(runner, "integrator", None)
    kwargs: dict[str, Any] = {}
    while isinstance(integrator, functools.partial):
        kwargs = integrator.keywords | kwargs
        integrator = integrator.func
    method = kwargs.get("method", Native.method)
    if method not in _SOLVERS:
        msg = f"the compiled loop supports the methods {list(_SOLVERS)}, not {method!r}"
        raise NativeUnsupported(msg)
    return (
        _SOLVERS[method],
        float(kwargs.get("rtol", Native.rtol)),
        float(kwargs.get("atol", Native.atol)),
    )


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
    integrator (Radau or LSODA), or Native's defaults for other integrators.
    Fits the compiled loop can't express fall back to the scipy backend with a
    one-time warning: models that don't lower or use arrays, events, a
    `postprocess_fn`, fitted initial values or initial values depending on
    fitted parameters, the wasm backend.
    """
    # Progress tracking can't see into the compiled loop, only the fallbacks
    tracked_fn, residual_fn = residual_fn, untracked(residual_fn)
    if isinstance(residual_fn, _Penalised) or isinstance(
        getattr(residual_fn, "inner", None), _Penalised
    ):
        _warn_once(
            "Fitting with scipy instead of the compiled loop, as priors and penalties can't be compiled"
        )
        return LeastSquaresMinimizer(method="lm", max_nfev=max_nfev)(
            tracked_fn, p0, bounds
        )
    try:
        residual, log = _unwrap(residual_fn)
    except TypeError:
        if not callable(getattr(residual_fn, "residuals", None)):
            raise
        # e.g. joint fits, whose residual vectors span several models
        _warn_once(
            "Fitting with scipy instead of the compiled loop, as it only runs single fits"
        )
        return LeastSquaresMinimizer(method="lm", max_nfev=max_nfev)(
            tracked_fn, p0, bounds
        )
    to_inner = getattr(residual_fn, "to_inner", lambda x: x)
    values = cast(dict[str, float], to_inner(p0))
    runner = residual.settings.runner
    try:
        solver, rtol, atol = _solver_settings(runner)
        problem = _build(residual, values, log)
        info, pars = _run(
            problem,
            solver=solver,
            rtol=rtol,
            atol=atol,
            ss_tol=float(getattr(runner, "tolerance", 1e-6)),
            max_nfev=max_nfev,
        )
    except NativeUnsupported as e:
        _apply_updates(values, residual.settings)
        _warn_once(f"Fitting with scipy instead of the compiled loop, as {e}")
        return LeastSquaresMinimizer(method="lm", max_nfev=max_nfev)(
            tracked_fn, p0, bounds
        )

    fitted = {k: float(pars[i]) for k, i in zip(values, problem.theta, strict=True)}
    # Back to the minimizer's (possibly log10) parameters
    parameters = {k: float(np.log10(v)) if k in log else v for k, v in fitted.items()}
    # Through the tracker, so the callback sees the optimum
    loss = tracked_fn(parameters)
    if info not in _CONVERGED or not np.isfinite(loss):
        msg = f"Compiled least squares stopped with MINPACK info {info}"
        _LOGGER.warning(msg)
        return Result(FitFailure(extra_info=[msg]))
    return Result(OptimisationState(parameters=parameters, residual=float(loss)))
