# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Residuals providing residual vectors and derivatives for gradient-based minimizers.

Minimizers detect the optional `residuals`, `jacobian`, `gradient` and
`hessian` methods, so plain scalar residuals keep working unchanged. The
derivatives come from the runner (see `mxlpy.runners.SensitivityRunner`)
or, for runners without them, from finite differences of its results.
Loss gradients come from the runner's vector-Jacobian products (adjoints)
instead of the residual Jacobian if the runner chooses adjoints.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from mxlpy.adjoint_sensitivities import uses_adjoint
from mxlpy.fit import losses
from mxlpy.fit.losses import GaussianNll, _bind_noise, as_noise
from mxlpy.fit.residuals import (
    _apply_updates,
    predicted,
    protocol_time_course_residual,
    scenario_residual,
    steady_state_residual,
    time_course_residual,
)
from mxlpy.integrators._native.compiled import NativeBackendUnusable
from mxlpy.simulation import _align_time, _simulation_times
from mxlpy.types import Result

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from mxlpy.adjoint_sensitivities import Pullback, ScenarioPullback
    from mxlpy.analysis import Scenario
    from mxlpy.fit.abstract import FitResidual, _Settings
    from mxlpy.fit.losses import _BoundNoise
    from mxlpy.forward_sensitivities import ForwardSensitivities
    from mxlpy.minimizers.abstract import Bounds, Residual
    from mxlpy.runners import SensitivityRunner
    from mxlpy.types import Array

__all__ = ["GradientResidual", "Transform", "transformed"]

_LOGGER = logging.getLogger(__name__)
_WARNED: set[str] = set()

type Transform = Literal["log", "linear"] | dict[str, Literal["log", "linear"]]

_DEFAULT_BOUNDS = (1e-6, 1e6)


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        _LOGGER.warning(msg)


def _log_failure(e: Exception) -> None:
    """Say why a loss gradient is NaN if it's its derivatives that failed."""
    from mxlpy.adjoint_sensitivities._native_tree import (  # noqa: PLC0415
        TapedRunFailed,
    )

    if isinstance(e, TapedRunFailed):
        _warn_once(f"No loss gradient here: {e}")
    else:
        _LOGGER.debug("The simulation failed: %s", e)


def _loss_derivative(
    loss_fn: Callable[..., float], n: int
) -> Callable[[Array], Array] | None:
    """Analytic d loss / d residual for the built-in losses, else None.

    `GaussianNll` gradients come from its noise model instead.
    """
    if loss_fn is losses.mean_squared:
        return lambda r: 2 * r / n
    if loss_fn is losses.rmse:

        def d_rmse(r: Array) -> Array:
            value = np.sqrt(np.mean(np.square(r)))
            return r / (n * value) if value > 0 else np.zeros_like(r)

        return d_rmse
    if loss_fn is losses.mae:
        return lambda r: np.sign(r) / n
    return None


def _loss_hessian(
    loss_fn: Callable[..., float], n: int
) -> Callable[[Array, Array], Array] | None:
    """Gauss-Newton Hessian for the least-squares losses, else None.

    Takes the residual vector and its Jacobian. For `mean_squared` this is
    2 JᵀJ / n. For `rmse` = sqrt(mean_squared) it is JᵀJ / (n rmse), leaving
    out the negative rank-one term of the square root: that term makes the
    Hessian singular along the Gauss-Newton step whenever the residual lies
    in the range of the Jacobian (e.g. close to a fit of noise-free data),
    while without it the Newton step is exactly the Gauss-Newton step.
    """
    if isinstance(loss_fn, GaussianNll):
        return lambda _, jac: jac.T @ jac
    if loss_fn is losses.mean_squared:
        return lambda _, jac: 2 * jac.T @ jac / n
    if loss_fn is losses.rmse:

        def h_rmse(r: Array, jac: Array) -> Array:
            value = max(float(np.sqrt(np.mean(np.square(r)))), np.finfo(float).tiny)
            return jac.T @ jac / (n * value)

        return h_rmse
    return None


_KINDS = {
    steady_state_residual: "steady_state",
    time_course_residual: "time_course",
    protocol_time_course_residual: "protocol_time_course",
    scenario_residual: "scenario",
}


class GradientResidual:
    """Residual of a single fit, additionally providing derivatives.

    The residual vector is the (standard-scaled, if enabled) prediction minus
    the data, flattened, without missing data. For a `GaussianNll` loss it
    comes from its noise model (`fit.Noise`) instead, with a sum of squares
    of twice the loss: the standardised residuals, and for noise depending
    on the prediction or censored data a second block of pseudo-residuals.
    The prediction's Jacobian comes from the runner's sensitivities if it
    provides them, else from central finite differences of whole
    simulations; the residual Jacobian follows by the chain rule.

    If loss gradients come from adjoints, the loss and the predictions are
    taken from the same simulation as the gradient (the runner's pullback),
    so with discrete adjoints the gradient is exactly the loss's, and one
    loss + gradient costs one forward solve.

    Parameters
    ----------
    residual_fn
        One of the default residual functions of `mxlpy.fit.residuals`
    settings
        Settings of the fit

    """

    def __init__(self, residual_fn: FitResidual, settings: _Settings[Any]) -> None:
        if (kind := _KINDS.get(cast(Any, residual_fn))) is None:
            msg = (
                "Derivatives need one of the residual functions of mxlpy.fit.residuals"
            )
            raise ValueError(msg)
        self.kind = kind
        self.fn = partial(residual_fn, settings=settings)
        self.settings = settings
        self.displacement = float(getattr(settings.runner, "displacement", 1e-3))

        data = settings.data
        self.names: list[str] = list(
            data.index if isinstance(data, pd.Series) else data.columns
        )
        self.scaled = settings.scaled
        # Missing data and constant columns (zero std, so NaN when scaled) are
        # left out, as the scalar losses skip them as well
        loss_fn = settings.loss_fn
        # Likelihoods: the entries their noise model observes (censored ones
        # too, at their limit), compared unscaled
        self.noise: _BoundNoise | None = None
        if isinstance(loss_fn, GaussianNll):
            bound = _bind_noise(as_noise(loss_fn.noise), data)
            self.mask = bound.observed
            self.noise = bound.select(self.mask)
            self.data_vector = self.noise.y
        else:
            scaled = np.asarray(self._scale(data), dtype=float).ravel()
            self.mask = np.isfinite(scaled)
            self.data_vector = scaled[self.mask]
        self.n_blocks = 1 if self.noise is None or self.noise.is_constant else 2

        self.forward = (reason := self._forward_problem()) is None
        if reason is not None:
            self._fall_back(reason)

        self._key: tuple[tuple[str, float], ...] | None = None
        # Whether `_prediction` was simulated asking for the runner's pullback
        self._with_pullback = False
        self._prediction: pd.DataFrame | pd.Series | None = None
        # The runner's pullback of the simulation `_prediction` came from, if any
        self._pullback: Pullback | None = None
        self._jac_key: tuple[tuple[str, float], ...] | None = None
        self._jac: Array | None = None
        self._pred_jac_key: tuple[tuple[str, float], ...] | None = None
        self._pred_jac: Array | None = None
        self._adjoint_failed = False

    @property
    def _steady(self) -> bool:
        """Whether the data is a steady state (a Series)."""
        return isinstance(self.settings.data, pd.Series)

    def _times(self) -> Array | None:
        """Time points to simulate the data at, None for a steady state."""
        if self._steady:
            return None
        return _simulation_times(self.settings.data.index)

    @staticmethod
    def supports(residual_fn: FitResidual) -> bool:
        """Whether `residual_fn` is one of the residuals derivatives exist for."""
        return cast(Any, residual_fn) in _KINDS

    def _forward_problem(self) -> str | None:
        """Why the prediction isn't differentiated by sensitivities, if it isn't."""
        if (reason := self._sensitivity_problem()) is not None:
            return reason
        if self.settings.postprocess_fn is not None:
            return "a postprocess_fn can't be differentiated"
        return None

    def _sensitivity_problem(self) -> str | None:
        """Why the runner doesn't give the simulation's sensitivities, if it doesn't."""
        s = self.settings
        method = (
            "steady_state_sensitivities"
            if self.kind == "steady_state"
            else "time_course_sensitivities"
        )
        if not callable(getattr(s.runner, method, None)):
            return "the runner doesn't provide sensitivities"
        if getattr(s.runner, "derivatives", None) == "finite_difference":
            return "the runner uses finite differences"
        return None

    def _fall_back(self, reason: str) -> None:
        """Use finite differences of the runner's results from now on.

        Only warns if the runner was explicitly asked for forward
        sensitivities, as finite differences are the documented fallback.
        """
        self.forward = False
        msg = f"Using finite-difference derivatives for fitting, as {reason}"
        if getattr(self.settings.runner, "derivatives", None) == "forward":
            _warn_once(msg)
        else:
            _LOGGER.debug(msg)

    def _scale(self, values: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        s = self.settings
        if self.scaled:
            return (values - s.mean) / s.scale
        return values

    ###########################################################################
    # Simulations
    ###########################################################################

    def _simulate(
        self, updates: dict[str, float], *, pullback: bool = False
    ) -> pd.DataFrame | pd.Series | None:
        """Prediction at `updates`.

        With `pullback` (for the loss and its gradient) from the runner's
        pullback if loss gradients come from adjoints, stored in `_pullback`.
        Residual vectors and finite differences never need one, so they
        simulate plainly, without recording a discrete adjoint's tape.
        """
        s = self.settings
        if pullback and self._uses_adjoint(len(updates)):
            self._pullback = self._pullback_of(updates)
            if (pb := self._pullback) is not None:
                return self._from_pullback(pb)
            if not self._adjoint_failed:
                # The simulation failed
                return None
        _apply_updates(updates, s)
        runner = cast(Any, s.runner)
        if self.kind == "scenario":
            from mxlpy.analysis import _conditions  # noqa: PLC0415

            res = _conditions.simulate(
                s.model, cast(Any, s.scenario), self._times(), runner
            )
        elif self.kind == "steady_state":
            res = runner.steady_state(s.model)
        else:
            times = _simulation_times(s.data.index)
            if self.kind == "time_course":
                res = runner.time_course(s.model, times)
            else:
                res = runner.protocol_time_course(s.model, s.protocol, times)
        if isinstance(val := res.value, Exception):
            return None
        prediction = self._postprocessed(predicted(val, self.names))
        if self._steady:
            return prediction.iloc[-1].loc[self.names]
        return _align_time(prediction, s.data.index).loc[:, self.names]

    def _postprocessed(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The simulated values as compared with the data."""
        if (postprocess := self.settings.postprocess_fn) is None:
            return frame
        return postprocess(frame)

    def _from_pullback(self, pullback: Pullback) -> pd.DataFrame | pd.Series:
        """The prediction of a pullback's simulation."""
        simulated = pullback.simulated
        if isinstance(simulated, pd.Series):
            return simulated.loc[self.names]
        return _align_time(simulated, self.settings.data.index).loc[:, self.names]

    def _adopt(self, updates: dict[str, float], pullback: Pullback) -> None:
        """Use `pullback` (e.g. a leaf of a shared tree) as the prediction at `updates`."""
        self._pullback = pullback
        self._prediction = self._from_pullback(pullback)
        self._key, self._with_pullback = tuple(updates.items()), True

    def _pred_vector(self, prediction: pd.DataFrame | pd.Series | None) -> Array:
        """The compared entries of the (scaled) prediction, all `nan` if it failed."""
        if prediction is None:
            return np.full(int(self.mask.sum()), np.nan)
        return np.asarray(self._scale(prediction), dtype=float).ravel()[self.mask]

    def prediction_vector(self, updates: dict[str, float]) -> Array:
        """The compared (scaled) prediction entries at `updates`, uncached.

        All `nan` if the simulation failed; entries the prediction lacks are
        `nan` as well.
        """
        return self._pred_vector(self._simulate(updates))

    def _vector(self, prediction: pd.DataFrame | pd.Series | None) -> Array:
        pred = self._pred_vector(prediction)
        if self.noise is None:
            return pred - self.data_vector
        return self.noise.residuals(pred)[0]

    def _chain(self, pred: Array, jac: Array) -> Array:
        """Residual Jacobian from the prediction's Jacobian `jac`."""
        if self.noise is None:
            return jac
        _, d_residuals = self.noise.residuals(pred)
        return d_residuals[:, None] * np.vstack([jac] * self.n_blocks)

    def _predict(
        self, updates: dict[str, float], *, pullback: bool = False
    ) -> pd.DataFrame | pd.Series | None:
        key = tuple(updates.items())
        if key != self._key or (pullback and not self._with_pullback):
            self._pullback = None
            self._prediction = self._simulate(updates, pullback=pullback)
            self._key, self._with_pullback = key, pullback
        return self._prediction

    ###########################################################################
    # Residual protocol
    ###########################################################################

    def __call__(self, updates: dict[str, float]) -> float:
        """Scalar loss of the wrapped residual function.

        Calls it directly, so fits not using derivatives behave exactly as
        without this wrapper, unless loss gradients come from adjoints: then
        the loss is evaluated on the pullback's simulation, the same one the
        gradient differentiates.
        """
        if not self._uses_adjoint(len(updates)):
            return self.fn(updates)
        prediction = self._predict(updates, pullback=True)
        if self._adjoint_failed:
            return self.fn(updates)
        if prediction is None:
            return cast(float, np.inf)
        return self.settings.loss(prediction)

    def residuals(self, updates: dict[str, float]) -> Array:
        """Residual vector, all `nan` if the simulation failed.

        Entries whose prediction isn't finite are 0, as the scalar losses skip
        them as well.
        """
        r = self._vector(self._predict(updates))
        if self._prediction is None:
            return r
        return np.where(np.isfinite(r), r, 0.0)

    def prediction_jacobian(self, updates: dict[str, float]) -> Array:
        """Derivative of the compared (scaled) prediction entries, (n, n_parameters).

        Rows of entries whose prediction isn't finite are 0.
        """
        key = tuple(updates.items())
        if key == self._pred_jac_key and self._pred_jac is not None:
            return self._pred_jac
        jac = self._forward(updates) if self.forward else None
        if jac is None:
            jac = self._finite_difference(updates)
        jac[~np.isfinite(self._pred_vector(self._predict(updates)))] = 0.0
        self._pred_jac_key, self._pred_jac = key, jac
        return jac

    def jacobian(self, updates: dict[str, float]) -> Array:
        """Derivative of the residual vector, (n_residuals, n_parameters)."""
        key = tuple(updates.items())
        if key == self._jac_key and self._jac is not None:
            return self._jac
        pred_jac = self.prediction_jacobian(updates)
        pred = self._pred_vector(self._predict(updates))
        jac = self._chain(np.where(np.isfinite(pred), pred, 0.0), pred_jac)
        # Rows of entries the losses skip, matching `residuals`
        jac[~np.isfinite(self._vector(self._predict(updates)))] = 0.0
        self._jac_key, self._jac = key, jac
        return jac

    def gradient(self, updates: dict[str, float]) -> Array:
        """Derivative of the scalar loss w.r.t. the parameters.

        From the runner's vector-Jacobian product if it uses adjoints, else
        from the residual Jacobian.
        """
        pred = self._pred_vector(self._predict(updates, pullback=True))
        valid = np.isfinite(pred)
        if self._prediction is None or not valid.any():
            return np.full(len(updates), np.nan)
        d_pred = self._d_pred(pred, valid)
        # A Jacobian computed for this point anyway (e.g. for the Hessian)
        # gives the gradient for free
        key = tuple(updates.items())
        cached = key == self._pred_jac_key and self._pred_jac is not None
        if (
            not cached
            and self._pullback is not None
            and (grad := self._adjoint(updates, d_pred, valid)) is not None
        ):
            return grad
        return d_pred @ self.prediction_jacobian(updates)[valid]

    def squares_factor(self) -> float | None:
        """`c` with loss = `c Σr² / 2` of the residual vector, None if it isn't one.

        Least squares needs it to weight priors and penalties like the loss.
        """
        if isinstance(self.settings.loss_fn, GaussianNll):
            return 1.0 if cast("_BoundNoise", self.noise).has_squares else None
        if self.settings.loss_fn is losses.mean_squared:
            return 2 / max(int(self.mask.sum()), 1)
        return None

    def hessian(self, updates: dict[str, float]) -> Array | None:
        """Gauss-Newton approximation of the loss Hessian.

        Positive semi-definite and shares the sensitivities with `gradient`.
        None for losses other than `mean_squared` and `rmse`.
        """
        # Checked before simulating, so asking whether there is one is cheap
        if _loss_hessian(self.settings.loss_fn, 1) is None or (
            self.noise is not None and not self.noise.has_squares
        ):
            return None
        r = self._vector(self._predict(updates))
        valid = np.isfinite(r)
        fn = cast("Callable", _loss_hessian(self.settings.loss_fn, int(valid.sum())))
        if self._prediction is None or not valid.any():
            return np.full((len(updates), len(updates)), np.nan)
        return fn(r[valid], self.jacobian(updates)[valid])

    ###########################################################################
    # Derivatives
    ###########################################################################

    def _d_pred(self, pred: Array, valid: NDArray[np.bool_]) -> Array:
        """D loss / d (valid entries of the scaled) prediction."""
        if self.noise is not None:
            return self.noise.select(valid).d_nll(pred[valid])
        return self._d_loss(pred[valid] - self.data_vector[valid], valid)

    def _d_loss(self, r: Array, valid: NDArray[np.bool_]) -> Array:
        """D loss / d residuals (prediction minus data), analytic for the built-in losses.

        `r` only contains the `valid` entries of the residual vector.
        """
        if (fn := _loss_derivative(self.settings.loss_fn, len(r))) is not None:
            return fn(r)
        # Central differences of the loss itself, no simulations needed
        data = self._scale(self.settings.data)
        positions = np.flatnonzero(self.mask)[valid]
        data_vector = self.data_vector[valid]

        def loss_at(vector: Array) -> float:
            full = np.full(self.mask.shape, np.nan)
            full[positions] = vector + data_vector
            pred = (
                pd.Series(full, index=data.index)
                if isinstance(data, pd.Series)
                else pd.DataFrame(
                    full.reshape(data.shape), index=data.index, columns=data.columns
                )
            )
            return self.settings.loss_fn(pred, data)

        out = np.empty_like(r)
        for i in range(len(r)):
            h = self.displacement * max(1.0, abs(r[i]))
            up, down = r.copy(), r.copy()
            up[i] += h
            down[i] -= h
            out[i] = (loss_at(up) - loss_at(down)) / (2 * h)
        return out

    def uses_pullback(self, updates: dict[str, float]) -> bool:
        """Whether the loss and its gradient come from the runner's pullback."""
        return self._uses_adjoint(len(updates))

    def _uses_adjoint(self, n_wrt: int) -> bool:
        """Whether loss gradients come from the runner's adjoints."""
        s = self.settings
        if self.kind == "scenario" and not self._scenario_pullback_fits():
            return False
        if (
            self._adjoint_failed
            or not callable(getattr(s.runner, f"{self.kind}_pullback", None))
            or s.postprocess_fn is not None
        ):
            return False
        derivatives = getattr(s.runner, "derivatives", None)
        if derivatives in ("adjoint", "discrete_adjoint", "continuous_adjoint"):
            return True
        # Steady-state sensitivities cost one linear solve, shared with the
        # Gauss-Newton Hessian, so only time courses switch
        return (
            derivatives == "auto"
            and self.kind != "steady_state"
            and uses_adjoint(
                cast(Any, s.model),
                n_wrt,
                getattr(s.runner, "integrator", None),
                protocol=self.kind in ("protocol_time_course", "scenario"),
            )
        )

    def _scenario_pullback_fits(self) -> bool:
        """Whether a scenario's pullback simulates what the data compares to.

        Steady-state data needs a steady-state scenario (whose pullback
        simulates a Series), time-course data any other; a mismatch (e.g. the
        last point of a time course compared to a Series) keeps sensitivities.
        """
        return cast("Scenario", self.settings.scenario).steady_state == self._steady

    def _cotangents(
        self, d_pred: Array, valid: NDArray[np.bool_]
    ) -> pd.DataFrame | pd.Series:
        """D loss / d prediction, from d loss / d (valid, scaled) prediction entries.

        Replicates share time points, so their entries are summed.
        """
        s = self.settings
        full = np.zeros(self.mask.shape)
        positions = np.flatnonzero(self.mask)[valid]
        full[positions] = d_pred
        data = s.data
        if isinstance(data, pd.Series):
            out: pd.DataFrame | pd.Series = pd.Series(full, index=self.names)
        else:
            frame = pd.DataFrame(
                full.reshape(data.shape),
                index=np.asarray(data.index, dtype=float),
                columns=self.names,
            )
            out = cast(pd.DataFrame, frame.groupby(level=0).sum())
        if self.scaled:
            out = cast(pd.DataFrame | pd.Series, out / s.scale)
        return out.fillna(0.0)

    def _pullback_of(self, updates: dict[str, float]) -> Pullback | None:
        """The runner's pullback of the simulation at `updates`.

        None if the simulation failed. If adjoints can't be used at all,
        `_adjoint_failed` is set as well.
        """
        s = self.settings
        _apply_updates(updates, s)
        runner = cast(Any, s.runner)
        wrt = list(updates)
        try:
            if self.kind == "scenario":
                scenario = cast("Scenario", s.scenario)
                tree = runner.scenario_pullback(
                    s.model,
                    {scenario.name: scenario},
                    {scenario.name: self._times()},
                    wrt,
                    columns=self.names,
                )
                if isinstance(val := tree.value, Exception):
                    _log_failure(val)
                    return None
                res = Result(val.leaf(scenario.name))
            elif self.kind == "steady_state":
                res = runner.steady_state_pullback(s.model, wrt, columns=self.names)
            else:
                times = _simulation_times(s.data.index)
                if self.kind == "time_course":
                    res = runner.time_course_pullback(
                        s.model, times, wrt, columns=self.names
                    )
                else:
                    res = runner.protocol_time_course_pullback(
                        s.model, s.protocol, times, wrt, columns=self.names
                    )
        except NativeBackendUnusable:
            raise  # the user named the backend: no silent fallback
        except Exception as e:  # noqa: BLE001
            # Models the adjoint codegen can't handle with derivatives="adjoint"
            self._adjoint_failed = True
            msg = f"Using sensitivities for loss gradients, as adjoints failed: {e}"
            if getattr(s.runner, "derivatives", None) in (
                "adjoint",
                "discrete_adjoint",
                "continuous_adjoint",
            ):
                _warn_once(msg)
            else:
                _LOGGER.debug(msg)
            return None
        if isinstance(pullback := res.value, Exception):
            _log_failure(pullback)
            return None
        if pullback.method in ("forward", "finite_difference"):
            # No adjoint worked, so the loss alone needn't pay for sensitivities
            self._adjoint_failed = True
        return pullback

    def _adjoint(
        self, updates: dict[str, float], d_pred: Array, valid: NDArray[np.bool_]
    ) -> Array | None:
        """Loss gradient from the pullback of the current prediction."""
        pullback = cast("Pullback", self._pullback)
        res = pullback(self._cotangents(d_pred, valid))
        if isinstance(val := res.value, Exception):
            return None
        return val.gradient.loc[list(updates)].to_numpy(dtype=float)

    def _forward(self, updates: dict[str, float]) -> Array | None:
        s = self.settings
        _apply_updates(updates, s)
        runner = cast(Any, s.runner)
        wrt = list(updates)
        try:
            if self.kind == "scenario":
                from mxlpy.analysis import _conditions  # noqa: PLC0415

                res = _conditions.sensitivities(
                    s.model,
                    cast(Any, s.scenario),
                    self._times(),
                    wrt,
                    runner,
                    on_python=self._on_python,
                )
            elif self.kind == "steady_state":
                res = runner.steady_state_sensitivities(s.model, wrt)
            elif self.kind == "protocol_time_course":
                from mxlpy.analysis import _conditions  # noqa: PLC0415

                res = _conditions.protocol_sensitivities(
                    s.model,
                    cast("pd.DataFrame", s.protocol),
                    _simulation_times(s.data.index),
                    wrt,
                    getattr(runner, "integrator", None),
                )
            else:
                res = runner.time_course_sensitivities(
                    s.model, _simulation_times(s.data.index), wrt
                )
        except NativeBackendUnusable:
            raise  # the user named the backend: no silent fallback
        except Exception as e:  # noqa: BLE001
            # Models the sensitivity codegen can't handle with
            # derivatives="forward" (events, Diffrax, unparsable functions, ...)
            self._fall_back(str(e))
            return None
        if isinstance(sens := res.value, Exception):
            return None
        if s.postprocess_fn is None and (
            missing := [
                k for k in self.names if k not in sens.derivatives[wrt[0]].columns
            ]
        ):
            self._fall_back(f"{missing} have no sensitivities")
            return None
        # The prediction itself always comes from the runner, like the loss,
        # as the augmented solve differs within the integration tolerance
        columns = []
        for name in wrt:
            d = self._derivative(sens, name, updates)
            d = d.iloc[-1] if self._steady else _align_time(d, s.data.index)
            if self.scaled:
                d = d / s.scale
            columns.append(np.asarray(d, dtype=float).ravel()[self.mask])
        return np.column_stack(columns)

    def _derivative(
        self,
        sens: ForwardSensitivities,
        name: str,
        updates: dict[str, float],  # noqa: ARG002
    ) -> pd.DataFrame:
        """D (the compared columns) / d `name`, at the simulation's rows."""
        return sens.derivatives[name].loc[:, self.names]

    def _on_python(self, scenario: str, reason: str) -> None:
        """A scenario's forward sensitivities ran in Python instead of in C."""

    def _finite_difference(self, updates: dict[str, float]) -> Array:
        base = self._pred_vector(self._predict(updates))
        columns = []
        for name, value in updates.items():
            h = self.displacement * abs(value) if value != 0 else self.displacement
            up = self._pred_vector(self._simulate(updates | {name: value + h}))
            down = self._pred_vector(self._simulate(updates | {name: value - h}))
            column = (up - down) / (2 * h)
            # One-sided differences if one of the perturbed simulations failed
            column = np.where(np.isfinite(column), column, (up - base) / h)
            column = np.where(np.isfinite(column), column, (base - down) / h)
            columns.append(column)
        # Leave the model at the requested point, matching the cache
        _apply_updates(updates, self.settings)
        return np.column_stack(columns)


###############################################################################
# Scenario trees across conditions (#294, #288 Phase 2d)
###############################################################################


def _shared_roots(parts: Sequence[GradientResidual]) -> list[list[int]]:
    """Indices of the scenario parts grouped by the root of their `from` chain.

    Conditions continuing from the same root (same prefix scenario object,
    model structure and runner) share one op tree; every other part is a
    group of its own. Their models are copies, whose values `_ScenarioTree`
    compares at each point.
    """
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, p in enumerate(parts):
        s = p.settings
        key: tuple[Any, ...] = (
            (None, i)
            if p.kind != "scenario" or s.scenario is None
            else (
                id(s.scenario.chain()[0]),
                cast(Any, s.model)._structure,  # noqa: SLF001
                id(s.runner),
            )
        )
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def _model_values(model: Any) -> tuple[Any, ...]:
    """What a simulation of a model copy depends on besides its structure."""
    return (
        tuple(sorted(model.get_addressable_values().items())),
        tuple(sorted(model.get_initial_conditions().items())),
    )


class _ScenarioTree:
    """The loss gradient of scenario conditions sharing a root, by one tree pullback.

    `_JointGradient` hands each group of `_shared_roots` with several parts
    to it: ONE `scenario_pullback` over the group's scenarios, called with
    every part's cotangents (`_cotangents`), so a shared prefix has one
    backward pass (summing is exact: the pullback is linear). Parts keep
    their own loss, noise and scaling; each part adopts its leaf of the
    tree (`ScenarioPullback.leaf`), so its loss is evaluated on the
    simulation the gradient differentiates. Used only when every part uses
    pullbacks (`GradientResidual.uses_pullback`), as LM / Jacobian fits keep
    forward sensitivities.

    Every method takes the parts' own updates (`subs`, one per part, as the
    joint residual gives them); the gradient is w.r.t. their union
    (`merged`). The parts' models are copies: the tree simulates the first
    one, if all of them carry the same values at `subs` (condition-specific
    parameter values don't share a simulation), else the parts simulate
    and differentiate on their own.

    Parameters
    ----------
    parts
        The group's residuals (all `kind == "scenario"`, same model and runner)

    """

    def __init__(self, parts: Sequence[GradientResidual]) -> None:
        """Group `parts` into one tree."""
        self.parts = list(parts)
        # Parts fitting the same scenario share its leaf
        self.leaves: list[str] = []
        self.scenarios: dict[str, Scenario] = {}
        ids: dict[int, str] = {}
        for p in self.parts:
            scenario = cast("Scenario", p.settings.scenario)
            name = ids.setdefault(id(scenario), f"{len(ids)}")
            self.scenarios[name] = scenario
            self.leaves.append(name)
        self._key: tuple[tuple[str, float], ...] | None = None
        self._tree: ScenarioPullback | None = None

    @staticmethod
    def merged(subs: Sequence[dict[str, float]]) -> dict[str, float]:
        """The union of the parts' updates, in order of first appearance."""
        out: dict[str, float] = {}
        for sub in subs:
            out |= {k: v for k, v in sub.items() if k not in out}
        return out

    def uses_pullback(self, subs: Sequence[dict[str, float]]) -> bool:
        """Whether every part takes its loss and gradient from a pullback."""
        return all(
            p.uses_pullback(sub) for p, sub in zip(self.parts, subs, strict=True)
        )

    def _times(self) -> dict[str, Array | None]:
        """Output times per scenario: the union of its parts' times."""
        out: dict[str, Array | None] = {}
        for p, name in zip(self.parts, self.leaves, strict=True):
            times = p._times()  # noqa: SLF001
            prev = out.get(name)
            out[name] = (
                times if prev is None or times is None else np.union1d(prev, times)
            )
        return out

    def _pullback(self, subs: Sequence[dict[str, float]]) -> ScenarioPullback | None:
        """The group's tree pullback at `subs` (None: the simulation failed).

        Every part adopts its leaf as its prediction.
        """
        merged = self.merged(subs)
        key = tuple(merged.items())
        if key != self._key:
            self._key, self._tree = key, self._simulate(subs, merged)
        if (tree := self._tree) is not None:
            for p, sub, name in zip(self.parts, subs, self.leaves, strict=True):
                p._adopt(sub, tree.leaf(name))  # noqa: SLF001
        return tree

    def _simulate(
        self, subs: Sequence[dict[str, float]], merged: dict[str, float]
    ) -> ScenarioPullback | None:
        for p, sub in zip(self.parts, subs, strict=True):
            _apply_updates(sub, p.settings)
        values = {_model_values(p.settings.model) for p in self.parts}
        if len(values) > 1:
            return None
        settings = self.parts[0].settings
        runner = cast("SensitivityRunner[Any]", settings.runner)
        columns = list(dict.fromkeys(n for p in self.parts for n in p.names))
        try:
            res = runner.scenario_pullback(
                settings.model,
                self.scenarios,
                self._times(),
                list(merged),
                columns=columns,
            )
        except NativeBackendUnusable:
            raise  # the user named the backend: no silent fallback
        except Exception as e:  # noqa: BLE001
            _LOGGER.debug("Shared scenario pullback failed: %s", e)
            return None
        return None if isinstance(val := res.value, Exception) else val

    def prepare(self, subs: Sequence[dict[str, float]]) -> None:
        """Simulate the tree, so the parts' losses use its leaves."""
        self._pullback(subs)

    def gradient(self, subs: Sequence[dict[str, float]]) -> Array:
        """Summed loss gradient of the group's conditions, w.r.t. `merged(subs)`.

        Falls back to the parts' own gradients if the tree failed.
        """
        merged = list(self.merged(subs))
        pullback = self._pullback(subs)
        cotangents: dict[str, pd.DataFrame | pd.Series] = {}
        if pullback is not None:
            for p, name in zip(self.parts, self.leaves, strict=True):
                pred = p._pred_vector(p._prediction)  # noqa: SLF001
                valid = np.isfinite(pred)
                if not valid.any():
                    return np.full(len(merged), np.nan)
                w = p._cotangents(p._d_pred(pred, valid), valid)  # noqa: SLF001
                prev = cotangents.get(name)
                cotangents[name] = w if prev is None else prev.add(w, fill_value=0.0)
            res = pullback(cotangents)
            if not isinstance(val := res.value, Exception):
                return val.gradient.loc[merged].to_numpy(dtype=float)
        out = pd.Series(0.0, index=merged)
        for p, sub in zip(self.parts, subs, strict=True):
            out[list(sub)] += p.gradient(sub)
        return out.to_numpy(dtype=float)


###############################################################################
# Parameter transforms
###############################################################################


class _Transformed:
    """Residual of log10-transformed parameters."""

    def __init__(self, inner: Residual, log: set[str]) -> None:
        self.inner = inner
        self.log = log

    def to_inner(self, updates: dict[str, float]) -> dict[str, float]:
        return {k: 10**v if k in self.log else v for k, v in updates.items()}

    def __call__(self, updates: dict[str, float]) -> float:
        return self.inner(self.to_inner(updates))


class _TransformedGradient(_Transformed):
    """`_Transformed` passing derivatives through the chain rule."""

    def _factors(self, updates: dict[str, float]) -> Array:
        inner = self.to_inner(updates)
        return np.array(
            [inner[k] * np.log(10) if k in self.log else 1.0 for k in updates]
        )

    def residuals(self, updates: dict[str, float]) -> Array:
        return cast(Any, self.inner).residuals(self.to_inner(updates))

    def jacobian(self, updates: dict[str, float]) -> Array:
        jac = cast(Any, self.inner).jacobian(self.to_inner(updates))
        return jac * self._factors(updates)[None, :]

    def gradient(self, updates: dict[str, float]) -> Array:
        grad = cast(Any, self.inner).gradient(self.to_inner(updates))
        return grad * self._factors(updates)

    def hessian(self, updates: dict[str, float]) -> Array | None:
        # The Gauss-Newton Hessian of the transformed residual Jacobian J·f,
        # which stays positive semi-definite. The exact chain rule would add
        # the gradient times d²θ/du² along the diagonal, which is indefinite
        # away from the optimum and vanishes at it.
        h = cast(Any, self.inner).hessian(self.to_inner(updates))
        if h is None:
            return None
        f = self._factors(updates)
        return h * np.outer(f, f)


def _log_names(p0: dict[str, float], transform: Transform | None) -> set[str]:
    if transform is None:
        return set()
    if isinstance(transform, str):
        transform = dict.fromkeys(p0, transform)
    if unknown := set(transform) - set(p0):
        msg = f"Transforms for parameters not in p0: {sorted(unknown)}"
        raise ValueError(msg)
    if bad := sorted(k for k, v in transform.items() if v not in ("log", "linear")):
        msg = f"Transforms must be 'log' or 'linear', not for {bad}"
        raise ValueError(msg)
    log = {k for k, v in transform.items() if v == "log"}
    if bad := sorted(k for k in log if p0[k] <= 0):
        msg = (
            f"Log transform needs positive initial values, not for {bad}; "
            "pass transform per parameter, e.g. {name: 'linear'}, for these"
        )
        raise ValueError(msg)
    return log


def transformed(
    residual: Residual,
    p0: dict[str, float],
    bounds: Bounds,
    transform: Transform | None,
) -> tuple[
    Residual, dict[str, float], Bounds, Callable[[dict[str, float]], dict[str, float]]
]:
    """Wrap a residual to work on log10 parameters where requested.

    Returns the wrapped residual, the transformed initial values and bounds
    and a function mapping minimizer results back. Every transformed
    parameter gets explicit bounds, as minimizer defaults apply to the
    untransformed values.
    """
    log = _log_names(p0, transform)
    if not log:
        return residual, p0, bounds, lambda x: x

    cls = _TransformedGradient if hasattr(residual, "jacobian") else _Transformed
    wrapped = cls(residual, log)
    new_p0 = {k: float(np.log10(v)) if k in log else v for k, v in p0.items()}
    new_bounds = dict(bounds)
    for k in log:
        lo, hi = bounds.get(k, (None, None))
        # Non-positive or missing bounds can't be transformed, use finite
        # defaults containing p0 instead (global minimizers need them)
        if lo is None or lo <= 0:
            lo = min(_DEFAULT_BOUNDS[0], p0[k])
        if hi is None:
            hi = max(_DEFAULT_BOUNDS[1], p0[k])
        new_bounds[k] = (float(np.log10(lo)), float(np.log10(hi)))
    return cast("Residual", wrapped), new_p0, new_bounds, wrapped.to_inner
