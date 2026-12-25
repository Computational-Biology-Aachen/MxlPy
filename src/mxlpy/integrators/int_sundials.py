# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""SUNDIALS (CVODES) integrator for solving ODEs, via the official sundials4py bindings.

References
----------
- CVODE (SUNDIALS): Hindmarsh et al. (2005). SUNDIALS: suite of nonlinear and
  differential/algebraic equation solvers. ACM Trans. Math. Softw. 31(3).
  https://doi.org/10.1145/1089014.1089020
- CVODE (SUNDIALS): Gardner, Reynolds, Woodward & Balos (2022). Enabling new flexibility
  in the SUNDIALS suite of nonlinear and differential/algebraic equation solvers. ACM
  Trans. Math. Softw. 48(3). https://doi.org/10.1145/3539801
- Forward sensitivities (CVODES): Serban & Hindmarsh (2005). CVODES: the
  sensitivity-enabled ODE solver in SUNDIALS. Proc. ASME IDETC/CIE, vol. 6.
  https://doi.org/10.1115/DETC2005-85597
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from sundials4py.core import (  # type: ignore
    SUN_COMM_NULL,
    N_VGetNumpyArray,
    N_VNew_Serial,
    SUNContext_ClearErrHandlers,
    SUNContext_Create,
    SUNDenseMatrix,
    SUNDenseMatrix_Data,
    SUNLinSol_Dense,
)
from sundials4py.cvodes import (  # type: ignore
    CV_ADAMS,
    CV_BDF,
    CV_CONV_FAILURE,
    CV_ERR_FAILURE,
    CV_FIRST_SRHSFUNC_ERR,
    CV_NORMAL,
    CV_ONE_STEP,
    CV_REPTD_SRHSFUNC_ERR,
    CV_SIMULTANEOUS,
    CV_SRHSFUNC_FAIL,
    CV_UNREC_SRHSFUNC_ERR,
    CVode,
    CVodeCreate,
    CVodeGetNumStepSensSolveFails,
    CVodeGetReturnFlagName,
    CVodeGetSens,
    CVodeGetSensNumErrTestFails,
    CVodeGetSensNumNonlinSolvConvFails,
    CVodeInit,
    CVodeReInit,
    CVodeSensInit,
    CVodeSensReInit,
    CVodeSensSStolerances,
    CVodeSetJacFn,
    CVodeSetLinearSolver,
    CVodeSetMaxConvFails,
    CVodeSetMaxErrTestFails,
    CVodeSetMaxNumSteps,
    CVodeSetSensErrCon,
    CVodeSetStopTime,
    CVodeSStolerances,
)

from mxlpy.integrators.abstract import (
    AbstractIntegrator,
    TimeCourse,
)
from mxlpy.integrators.utils import OscillationDetector, no_oscillation_detection
from mxlpy.parallel import Cancelled, _check_cancelled
from mxlpy.types import IntegrationFailure, NoSteadyState, Result

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.types import Array, ArrayLike, Rhs


__all__ = [
    "Sundials",
    "SundialsError",
]

_METHODS = {"BDF": CV_BDF, "Adams": CV_ADAMS}
# The corrector of the forward sensitivities (CVODES' ism). Benchmarked against
# CV_STAGGERED (#233, 2026-12-08: n in {2,20,100} x m in {2,10,50}, m=200 at
# n=20, nonstiff and stiff): 10-25% faster here, and staggered stalled on a
# stiff case simultaneous solves.
_SENS_ISM = CV_SIMULTANEOUS
# Flags of a sensitivity right-hand side that kept failing
_SENS_RHS_FLAGS = {
    CV_SRHSFUNC_FAIL,
    CV_FIRST_SRHSFUNC_ERR,
    CV_REPTD_SRHSFUNC_ERR,
    CV_UNREC_SRHSFUNC_ERR,
}


class SundialsError(IntegrationFailure):
    """CVODE failed, carrying its return flag (and the Python error behind it, if any)."""

    def __init__(self, flag: int, detail: str = "") -> None:
        """Initialise from a CVODE return flag, with an optional explanation."""
        msg = f"CVODE failed with {CVodeGetReturnFlagName(flag)}"
        Exception.__init__(self, f"{msg}: {detail}" if detail else msg)
        self.flag = flag


def _weak(method: Callable[..., int]) -> Callable[..., int]:
    """Callback that doesn't keep its integrator alive.

    sundials4py holds callbacks from C, where the GC can't see a cycle through
    them, so passing a bound method would leak every integrator.
    """
    ref = weakref.WeakMethod(method)

    def callback(*args: Any) -> int:
        return ref()(*args)  # type: ignore[misc]

    return callback


def _check(status: int, fn: str) -> None:
    if status < 0:
        msg = f"{fn} failed with {CVodeGetReturnFlagName(status)}"
        raise RuntimeError(msg)


@dataclass
class _Sensitivities:
    """CVODES' sensitivity vectors (one per direction) and their numpy views."""

    vectors: list[Any]
    views: list[Array]
    s0: Array
    rhs: Callable[[float, Array, Array], Array]

    def matrix(self) -> Array:
        """The sensitivities as (n states, m directions)."""
        return np.column_stack(self.views)


@dataclass
class Sundials(AbstractIntegrator):
    """CVODE from SUNDIALS, through the official sundials4py bindings.

    The same solver as `Assimulo`, with the same defaults, but installable
    from PyPI (`pip install mxlpy[sundials]`).

    A single allowed convergence failure per step (`maxncf=1`) makes failing
    solves fail fast, which keeps fits cheap where the optimizer probes bad
    parameters. Models with kinks (e.g. `max(...)` clamps) may need CVODE's
    own default, `partial(Sundials, maxncf=10)`; forward sensitivities use
    10 unless `maxncf` is set (#284).

    Forward sensitivities (`mxlpy.forward_sensitivities`) are integrated by
    CVODES' own corrector (`integrate_time_course_sensitivities`),
    with the error test on them, instead of as one augmented system of
    n (1 + m) equations: the Newton matrix stays n x n, which pays off for
    stiff models with many parameters.

    Attributes
    ----------
    rhs
        Right-hand side function of the ODE.
    y0
        Initial conditions.
    jacobian
        Optional analytic Jacobian `f(t, y) -> (n, n)`; finite differences otherwise.
    atol
        Absolute tolerance for the solver.
    rtol
        Relative tolerance for the solver.
    maxnef
        Maximum number of error test failures per step.
    maxncf
        Maximum number of convergence failures per step.
    maxsteps
        Maximum number of internal steps between two output time points
        (CVODE's mxstep, as in Assimulo).
    method
        Linear multistep method: BDF (stiff) or Adams (non-stiff).

    """

    rhs: Rhs
    y0: tuple[float, ...]
    jacobian: Callable | None = None
    atol: float = 1e-8
    rtol: float = 1e-8
    maxnef: int = 4  # max error failures
    maxncf: int = 1  # max convergence failures
    maxsteps: int = 10_000
    method: Literal["BDF", "Adams"] = "BDF"
    _t: float = field(default=0.0, init=False, repr=False)
    _cb_error: BaseException | None = field(default=None, init=False, repr=False)
    _objs: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        """Set up CVODE with a dense Newton linear solver."""
        if self.method not in _METHODS:
            msg = f"method must be one of {list(_METHODS)}, got {self.method!r}"
            raise ValueError(msg)
        n = len(self.y0)
        status, ctx = SUNContext_Create(SUN_COMM_NULL)
        _check(status, "SUNContext_Create")
        # Failures are reported through the returned Result instead
        _check(SUNContext_ClearErrHandlers(ctx), "SUNContext_ClearErrHandlers")

        y = N_VNew_Serial(n, ctx)
        self._y = N_VGetNumpyArray(y)
        self._y[:] = self.y0

        cvode = CVodeCreate(_METHODS[self.method], ctx)
        mem = cvode.get()
        _check(CVodeInit(mem, _weak(self._rhs), 0.0, y), "CVodeInit")
        A = SUNDenseMatrix(n, n, ctx)
        LS = SUNLinSol_Dense(y, A, ctx)
        _check(CVodeSetLinearSolver(mem, LS, A), "CVodeSetLinearSolver")
        if self.jacobian is not None:
            _check(CVodeSetJacFn(mem, _weak(self._jac)), "CVodeSetJacFn")

        # SUNDIALS objects are freed by the GC, so keep them alive with self
        self._objs = {"ctx": ctx, "y": y, "cvode": cvode, "A": A, "LS": LS}
        self._mem = mem
        # Forward sensitivities, set up by integrate_time_course_sensitivities
        self._sens: _Sensitivities | None = None

    def _rhs(self, t: float, yv: Any, ydotv: Any, _: Any) -> int:
        try:
            _check_cancelled()
            N_VGetNumpyArray(ydotv)[:] = self.rhs(t, N_VGetNumpyArray(yv))
        except (Exception, Cancelled) as e:  # noqa: BLE001
            # Python errors escaping the C solver would leave it in an undefined
            # state, so stop it with an unrecoverable flag and report e as the cause
            self._cb_error = e
            return -1
        return 0

    def _jac(self, t: float, yv: Any, _fy: Any, jac: Any, *_: Any) -> int:
        try:
            SUNDenseMatrix_Data(jac)[:, :] = np.asarray(
                self.jacobian(t, N_VGetNumpyArray(yv)),  # type: ignore[misc]
                dtype=float,
            )
        except Exception as e:  # noqa: BLE001
            self._cb_error = e
            return -1
        return 0

    def _failure(self, flag: int) -> Result[Any]:
        if isinstance(self._cb_error, Cancelled):
            cancelled, self._cb_error = self._cb_error, None
            raise cancelled
        err = SundialsError(flag, self._sens_failure(flag) if self._sens else "")
        err.__cause__, self._cb_error = self._cb_error, None
        return Result(err)

    def _sens_failure(self, flag: int) -> str:
        """Why the sensitivities failed, if CVODES says so.

        The sensitivity counters only count in CVODES' staggered corrector: in
        the simultaneous one (`_SENS_ISM`) states and sensitivities fail their
        Newton iterations and error tests together, counted as the states'.
        Then only a failing sensitivity right-hand side is named.
        """
        if flag in _SENS_RHS_FLAGS:
            return "the sensitivity solve failed (its right-hand side kept failing)"
        if flag not in (CV_CONV_FAILURE, CV_ERR_FAILURE):
            return ""
        _, solve = CVodeGetNumStepSensSolveFails(self._mem)
        _, conv = CVodeGetSensNumNonlinSolvConvFails(self._mem)
        _, err = CVodeGetSensNumErrTestFails(self._mem)
        if solve == 0 and conv == 0 and err == 0:
            return ""
        return (
            "the sensitivity solve failed "
            f"({solve} steps with failed sensitivity solves, {conv} sensitivity "
            f"convergence failures, {err} sensitivity error test failures)"
        )

    def reset(self) -> None:
        """Reset the integrator to its initial state (and sensitivities)."""
        self._t = 0.0
        self._y[:] = self.y0
        if (sens := self._sens) is not None:
            for j, view in enumerate(sens.views):
                view[:] = sens.s0[:, j]

    def _restart(self, t_stop: float) -> None:
        """Restart CVODE from the current state, never stepping past `t_stop`.

        Like Assimulo, every call starts afresh, so parameter changes between
        calls (e.g. protocol steps) don't trip CVODE's step-history error test,
        and changed settings (e.g. `sim.integrator.rtol`) take effect.
        """
        mem = self._mem
        _check(CVodeReInit(mem, self._t, self._objs["y"]), "CVodeReInit")
        _check(CVodeSStolerances(mem, self.rtol, self.atol), "CVodeSStolerances")
        _check(CVodeSetMaxErrTestFails(mem, self.maxnef), "CVodeSetMaxErrTestFails")
        _check(CVodeSetMaxConvFails(mem, self.maxncf), "CVodeSetMaxConvFails")
        _check(CVodeSetMaxNumSteps(mem, self.maxsteps), "CVodeSetMaxNumSteps")
        _check(CVodeSetStopTime(mem, t_stop), "CVodeSetStopTime")
        if (sens := self._sens) is not None:
            _check(CVodeSensReInit(mem, _SENS_ISM, sens.vectors), "CVodeSensReInit")
            _check(
                CVodeSensSStolerances(
                    mem, self.rtol, np.full(len(sens.vectors), self.atol)
                ),
                "CVodeSensSStolerances",
            )

    def _solve_at(self, time_points: Array) -> Result[TimeCourse]:
        """Values at the current time followed by each of `time_points`."""
        ts, ys = [self._t], [self._y.copy()]
        if len(time_points) > 0:
            self._restart(float(time_points[-1]))
        for tout in time_points:
            status, t = CVode(self._mem, tout, self._objs["y"], CV_NORMAL)
            if status < 0:
                return self._failure(status)
            self._t = t
            ts.append(t)
            ys.append(self._y.copy())
        return Result(TimeCourse(time=np.array(ts), values=np.array(ys)))

    def _solve_steps(self, t_end: float) -> Result[TimeCourse]:
        """Values at every internal step, ending exactly at `t_end`."""
        ts, ys = [self._t], [self._y.copy()]
        if self._t < t_end:
            self._restart(t_end)
        while self._t < t_end:
            status, t = CVode(self._mem, t_end, self._objs["y"], CV_ONE_STEP)
            if status < 0:
                return self._failure(status)
            self._t = t
            ts.append(t)
            ys.append(self._y.copy())
        return Result(TimeCourse(time=np.array(ts), values=np.array(ys)))

    def integrate(
        self,
        *,
        t_end: float,
        steps: int | None = None,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system.

        Parameters
        ----------
        t_end
            Terminal time point for the integration.
        steps
            Number of equidistant output steps. If None (or 0), every
            internal solver step is returned.

        Returns
        -------
        Result[TimeCourse]
            Values from the current time up to `t_end`, current time included.

        """
        if not steps:
            return self._solve_steps(t_end)
        return self._solve_at(np.linspace(self._t, t_end, steps + 1)[1:])

    def integrate_time_course(
        self,
        *,
        time_points: ArrayLike,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system over a time course.

        Parameters
        ----------
        time_points
            Time points for the integration, in increasing order.

        Returns
        -------
        Result[TimeCourse]
            Values at the current time followed by each requested time point.

        """
        t_out = np.asarray(time_points, dtype=float)
        if (np.diff(t_out) < 0).any() or t_out[0] < self._t:
            msg = "Sundials needs time points in increasing order, starting at or after the current time"
            raise ValueError(msg)
        if t_out[0] == self._t:
            t_out = t_out[1:]
        return self._solve_at(t_out)

    def integrate_time_course_sensitivities(
        self,
        *,
        time_points: ArrayLike,
        s0: Array,
        sens_rhs: Callable[[float, Array, Array], Array],
    ) -> Result[tuple[TimeCourse, Array]]:
        """Integrate the states and their forward sensitivities over a time course.

        The sensitivities `S = dy/dtheta` (n states x m directions) are
        integrated by CVODES' simultaneous corrector, with the error test on them
        (errconS) at the states' `rtol` and `atol`. Integration continues from
        the current time and state like `integrate_time_course`, with `S` as
        it was left by the previous call. `s0` and `sens_rhs` are taken on the
        first call (`reset` restores `s0`); later calls ignore them, and every
        later integration of this instance carries the sensitivities along.

        Parameters
        ----------
        time_points
            Time points for the integration, in increasing order.
        s0
            The sensitivities at the start of the first call, shape (n, m).
        sens_rhs
            `(t, y, S) -> dS/dt`, all m directions at once (shape (n, m)),
            i.e. `J S + df/dtheta`.

        Returns
        -------
        Result[tuple[TimeCourse, Array]]
            Values at the current time followed by each requested time point,
            and the sensitivities there (time x n x m). A failure names the
            sensitivity solve when CVODES' counters show that it failed.

        """
        t_out = np.asarray(time_points, dtype=float)
        if (np.diff(t_out) < 0).any() or (t_out.size and t_out[0] < self._t):
            msg = "Sundials needs time points in increasing order, starting at or after the current time"
            raise ValueError(msg)
        if t_out.size and t_out[0] == self._t:
            t_out = t_out[1:]
        if self._sens is None:
            self._sens = self._sens_init(np.asarray(s0, dtype=float), sens_rhs)
        sens = self._sens
        ts, ys, ss = [self._t], [self._y.copy()], [sens.matrix()]
        if len(t_out) > 0:
            self._restart(float(t_out[-1]))
        for tout in t_out:
            status, t = CVode(self._mem, tout, self._objs["y"], CV_NORMAL)
            if status < 0:
                return self._failure(status)
            status, _ = CVodeGetSens(self._mem, sens.vectors)
            if status < 0:
                return self._failure(status)
            self._t = t
            ts.append(t)
            ys.append(self._y.copy())
            ss.append(sens.matrix())
        return Result(
            (TimeCourse(time=np.array(ts), values=np.array(ys)), np.array(ss))
        )

    def _sens_init(
        self, s0: Array, sens_rhs: Callable[[float, Array, Array], Array]
    ) -> _Sensitivities:
        """CVodeSensInit with the user-supplied all-directions right-hand side.

        sundials4py's callbacks get no user data, so the right-hand side is a
        closure (holding the integrator weakly, see `_weak`).
        """
        n, m = s0.shape
        if n != len(self.y0) or m == 0:
            msg = f"s0 must have shape ({len(self.y0)}, m >= 1), got {s0.shape}"
            raise ValueError(msg)
        vectors = [N_VNew_Serial(n, self._objs["ctx"]) for _ in range(m)]
        sens = _Sensitivities(
            vectors, [N_VGetNumpyArray(v) for v in vectors], s0.copy(), sens_rhs
        )
        for j, view in enumerate(sens.views):
            view[:] = s0[:, j]
        mem = self._mem
        _check(
            CVodeSensInit(mem, m, _SENS_ISM, _weak(self._sens_rhs), vectors),
            "CVodeSensInit",
        )
        _check(
            CVodeSensSStolerances(mem, self.rtol, np.full(m, self.atol)),
            "CVodeSensSStolerances",
        )
        _check(CVodeSetSensErrCon(mem, 1), "CVodeSetSensErrCon")
        return sens

    def _sens_rhs(
        self, _ns: int, t: float, yv: Any, _ydot: Any, ys: Any, ysdot: Any, *_: Any
    ) -> int:
        sens = self._sens
        try:
            s = np.column_stack([N_VGetNumpyArray(v) for v in ys])
            ds = np.asarray(sens.rhs(t, N_VGetNumpyArray(yv), s), dtype=float)  # type: ignore[union-attr]
            if not np.isfinite(ds).all():
                return 1  # recoverable: CVODES retries with a smaller step
            for j, v in enumerate(ysdot):
                N_VGetNumpyArray(v)[:] = ds[:, j]
        except Exception as e:  # noqa: BLE001
            self._cb_error = e
            return -1
        return 0

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
        t_max: float = 1_000_000_000,
        max_detect_samples: int = 1000,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system to steady state.

        Parameters
        ----------
        tolerance
            Tolerance for determining steady state.
        rel_norm
            Whether to use relative normalization.
        oscillation_detector
            Callable that analyses each trajectory segment and returns an
            :class:`~mxlpy.types.OscillationDetected` exception when
            oscillatory behaviour is found, or ``None`` otherwise.  Pass
            :func:`detect_oscillations` (autocorrelation-based) or
            :func:`detect_oscillations_scipy` (peak-finding) to enable detection.
            Default: :func:`no_oscillation_detection` (disabled).
        t_max
            Maximum time point for the integration (default: 1,000,000,000).
        max_detect_samples
            Maximum number of trajectory samples forwarded to the oscillation
            detector.  Longer segments are uniformly downsampled before
            analysis.  Default: 1,000.

        Returns
        -------
        Result[TimeCourse]
            The final time point and the values at steady state.

        """
        self.reset()

        for t_end in np.geomspace(1000, t_max, 3):
            res = self._solve_steps(float(t_end))
            if not isinstance(tc := res.value, TimeCourse):
                return res
            t = tc.time
            y = np.asarray(tc.values)
            diff = (y[-1] - y[-2]) / y[-1] if rel_norm else y[-1] - y[-2]
            if np.linalg.norm(diff, ord=2) < tolerance:
                return Result(
                    TimeCourse(
                        time=np.array([t[-1]], dtype=float),
                        values=np.array([y[-1]], dtype=float),
                    )
                )

            if oscillation_detector is not None:
                stride = max(1, len(y) // max_detect_samples)
                var_names = [str(i) for i in range(y.shape[1])]
                if (
                    osc := oscillation_detector(
                        y[::stride],
                        var_names,
                        times=t[::stride],
                    )
                ) is not None:
                    return Result(osc)

        return Result(NoSteadyState())
