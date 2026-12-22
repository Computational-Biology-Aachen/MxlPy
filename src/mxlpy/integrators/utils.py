# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Utility fns for integrators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from mxlpy.parallel import _active_token
from mxlpy.types import OscillationDetected

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mxlpy.types import Array, Rhs

__all__ = [
    "DetectOscillations",
    "DetectOscillationsScipY",
    "RHS_CHECK_RTOL",
    "RHS_CHECK_STATES",
    "NoOscillationDetection",
    "OscillationDetector",
    "cancellable",
    "check_states",
    "rhs_disagreement",
]

# Minimum number of elements in the autocorrelation search window required to
# identify a local maximum: the sliding-window comparison `search[1:-1] > …`
# needs at least one interior element, so search must contain at least 3 items.
_MIN_PEAK_SEARCH_LEN = 3
# Minimum number of peaks required to estimate a period: need at least two
# consecutive peaks to compute an inter-peak interval.
_MIN_PEAKS_FOR_PERIOD = 2
# How closely, and at how many states, rhs_disagreement checks generated JAX code
RHS_CHECK_RTOL = 1e-8
RHS_CHECK_STATES = 3


def cancellable(rhs: Rhs) -> Rhs:
    """`rhs`, raising `Cancelled` once the active `CancelToken` is cancelled.

    `rhs` itself without an active token. For solvers written in Python or
    passing on exceptions of the right-hand side.
    """
    if (token := _active_token()) is None:
        return rhs

    def checked(t: float, y: Iterable[float]) -> Any:
        token.check()
        return rhs(t, y)

    return checked


class OscillationDetector(Protocol):
    """Protocol for oscillation detection callables.

    Any callable matching this signature can be passed as an oscillation
    detector to integrators and simulators.

    Examples
    --------
    Detection is disabled by default (:class:`NoOscillationDetection`).

    Use the built-in autocorrelation detector::

        Simulator(model).simulate_to_steady_state(
            oscillation_detector=DetectOscillations()
        )

    Customise detection sensitivity::

        Simulator(model).simulate_to_steady_state(
            oscillation_detector=DetectOscillations(autocorr_threshold=0.7)
        )

    Use a scipy peak-finding detector::

        Simulator(model).simulate_to_steady_state(
            oscillation_detector=DetectOscillationsScipY()
        )

    """

    def __call__(
        self,
        history: np.ndarray,
        variable_names: list[str],
        *,
        times: np.ndarray | None = None,
    ) -> OscillationDetected | None:
        """Detect oscillations in a trajectory.

        Parameters
        ----------
        history
            Array of shape ``(N, n_vars)`` containing variable values at *N*
            consecutive time points.
        variable_names
            Names of the *n_vars* variables.
        times
            Optional 1-D array of length *N* giving the simulation time at
            each sample.

        Returns
        -------
        OscillationDetected | None
            An :class:`~mxlpy.types.OscillationDetected` exception if
            oscillation is detected, otherwise ``None``.

        """
        ...


@dataclass(frozen=True)
class NoOscillationDetection:
    """No-op oscillation detector that never reports oscillations.

    This is the default detector for all steady-state calculations.

    Examples
    --------
    >>> Simulator(model).simulate_to_steady_state()  # uses NoOscillationDetection

    """

    def __call__(
        self,
        history: np.ndarray,  # noqa: ARG002
        variable_names: list[str],  # noqa: ARG002
        *,
        times: np.ndarray | None = None,  # noqa: ARG002
    ) -> OscillationDetected | None:
        """Return ``None`` unconditionally."""
        return None


@dataclass(frozen=True)
class DetectOscillations:
    """Autocorrelation-based oscillation detector.

    Analyses a trajectory by computing the normalised autocorrelation of each
    variable.  A significant secondary peak (above *autocorr_threshold*) at
    lag >= *min_lag* is evidence of oscillation.  To count as *sustained*, the
    oscillation must also not decay: the peak-to-peak amplitude in the second
    half of the window must be at least *min_amplitude_ratio* times the one in
    the first half.  Damped oscillations towards a stable spiral fail this
    check.  With the default threshold of 0.5, a peak at the period requires
    the window to span at least two periods, so each half contains a full one.

    Attributes
    ----------
    min_lag
        Minimum lag (in samples) at which a secondary autocorrelation peak is
        considered.  Small values prevent spurious detections caused by
        step-to-step correlation.  Default: 2.
    autocorr_threshold
        Minimum normalised autocorrelation value for a secondary peak to be
        counted as evidence of oscillation (0 < threshold < 1).  Default: 0.5.
    min_amplitude_ratio
        Minimum ratio of the peak-to-peak amplitude in the second half of the
        window to the one in the first half.  Lower ratios mean the
        oscillation is decaying (damped), which is not reported.  Default: 0.8.
    min_samples
        Minimum number of samples required to attempt detection.  Trajectories
        shorter than this are considered insufficient to distinguish oscillation
        from noise and ``None`` is returned.  Default: 10.
    flat_signal_threshold
        Minimum standard deviation a signal must have to be analysed.
        Variables whose standard deviation falls below this value are treated
        as constant and skipped.  Default: 1e-10.

    Examples
    --------
    >>> detector = DetectOscillations(autocorr_threshold=0.7)
    >>> Simulator(model).simulate_to_steady_state(
    ...     oscillation_detector=detector
    ... )

    """

    min_lag: int = 2
    autocorr_threshold: float = 0.5
    min_amplitude_ratio: float = 0.8
    min_samples: int = 10
    flat_signal_threshold: float = 1e-6

    def _is_decaying(self, y: np.ndarray, times: np.ndarray | None) -> bool:
        n = len(y)
        if times is not None and len(times) == n:
            first = times <= 0.5 * (times[0] + times[-1])
        else:
            first = np.arange(n) < n // 2
        first_amp = float(np.ptp(y[first]))
        second_amp = float(np.ptp(y[~first]))
        return second_amp < self.min_amplitude_ratio * first_amp

    def __call__(
        self,
        history: np.ndarray,
        variable_names: list[str],
        *,
        times: np.ndarray | None = None,
    ) -> OscillationDetected | None:
        """Detect sustained oscillatory behaviour in a trajectory.

        Parameters
        ----------
        history
            Array of shape ``(N, n_vars)`` containing variable values at *N*
            consecutive time points.
        variable_names
            Names of the *n_vars* variables.  These are reported directly in
            the returned exception.
        times
            Optional 1-D array of length *N* giving the simulation time at
            each sample.  When provided, the oscillation period is estimated
            in physical time units; otherwise it is expressed in samples.

        Returns
        -------
        OscillationDetected | None
            An :class:`~mxlpy.types.OscillationDetected` exception if at
            least one variable is found to oscillate, otherwise ``None``.

        """
        n = len(history)
        if n < self.min_samples:
            return None

        oscillating: list[str] = []
        periods: list[float] = []

        for i, name in enumerate(variable_names):
            y = history[:, i].astype(float)
            std = float(np.std(y))
            if std < self.flat_signal_threshold:
                continue  # flat signal - not oscillating

            y_c = (y - float(np.mean(y))) / std  # zero-mean, unit-variance

            # Full autocorrelation; keep only non-negative lags
            ac_full = np.correlate(y_c, y_c, mode="full")
            ac = ac_full[n - 1 :]  # shape (N,)
            if ac[0] == 0:
                continue
            ac = ac / ac[0]  # normalise: lag-0 == 1

            # Search for a secondary peak at lag >= min_lag
            search = ac[self.min_lag :]
            if len(search) < _MIN_PEAK_SEARCH_LEN:
                continue

            is_local_max = (search[1:-1] > search[:-2]) & (search[1:-1] > search[2:])
            peak_idx = np.where(is_local_max)[0] + self.min_lag + 1  # index into `ac`

            if len(peak_idx) == 0:
                continue

            best_lag = int(peak_idx[np.argmax(ac[peak_idx])])
            if ac[best_lag] >= self.autocorr_threshold and not self._is_decaying(
                y, times
            ):
                oscillating.append(name)
                if times is not None and len(times) == n and n > 1:
                    dt = float(times[-1] - times[0]) / (n - 1)
                    periods.append(best_lag * dt)

        if not oscillating:
            return None

        period: float | None = float(np.mean(periods)) if periods else None
        return OscillationDetected(oscillating_species=oscillating, period=period)


@dataclass(frozen=True)
class DetectOscillationsScipY:
    """Peak-finding oscillation detector using ``scipy.signal.find_peaks``.

    Identifies local maxima in each variable's time series.  A variable is
    considered oscillating when it has at least *min_peaks* prominent peaks.
    Peak prominence is required to exceed *min_prominence_factor* times the
    signal's standard deviation, making the threshold scale-invariant.

    Attributes
    ----------
    min_peaks
        Minimum number of peaks required to classify a variable as
        oscillating.  Default: 2.
    min_prominence_factor
        Minimum peak prominence expressed as a fraction of the signal's
        standard deviation.  Prevents noise spikes from triggering
        detection.  Default: 0.1.
    min_samples
        Minimum number of samples required to attempt detection.  Default: 10.
    flat_signal_threshold
        Minimum standard deviation a signal must have to be analysed.
        Default: 1e-10.

    Examples
    --------
    >>> detector = DetectOscillationsScipY(min_peaks=3)
    >>> Simulator(model).simulate_to_steady_state(
    ...     oscillation_detector=detector
    ... )

    """

    min_peaks: int = 2
    min_prominence_factor: float = 0.1
    min_samples: int = 10
    flat_signal_threshold: float = 1e-6

    def __call__(
        self,
        history: np.ndarray,
        variable_names: list[str],
        *,
        times: np.ndarray | None = None,
    ) -> OscillationDetected | None:
        """Detect oscillatory behaviour using ``scipy.signal.find_peaks``.

        Parameters
        ----------
        history
            Array of shape ``(N, n_vars)`` containing variable values at *N*
            consecutive time points.
        variable_names
            Names of the *n_vars* variables.  These are reported directly in
            the returned exception.
        times
            Optional 1-D array of length *N* giving the simulation time at
            each sample.  When provided, the oscillation period is estimated
            as the mean inter-peak interval in physical time units.

        Returns
        -------
        OscillationDetected | None
            An :class:`~mxlpy.types.OscillationDetected` exception if at
            least one variable is found to oscillate, otherwise ``None``.

        """
        n = len(history)
        if n < self.min_samples:
            return None

        oscillating: list[str] = []
        periods: list[float] = []

        for i, name in enumerate(variable_names):
            y = history[:, i].astype(float)
            std = float(np.std(y))
            if std < self.flat_signal_threshold:
                continue  # flat signal - not oscillating

            prominence = self.min_prominence_factor * std
            from scipy.signal import find_peaks  # type: ignore[import-untyped]  # noqa: PLC0415

            peaks, _ = find_peaks(y, prominence=prominence)
            if len(peaks) < self.min_peaks:
                continue

            oscillating.append(name)
            if times is not None and len(peaks) >= _MIN_PEAKS_FOR_PERIOD:
                peak_times = times[peaks]
                periods.append(float(np.mean(np.diff(peak_times))))

        if not oscillating:
            return None

        period: float | None = float(np.mean(periods)) if periods else None
        return OscillationDetected(oscillating_species=oscillating, period=period)


# Module-level instances for backward compatibility and use as default values
# in function signatures throughout the codebase.
no_oscillation_detection = NoOscillationDetection()
detect_oscillations = DetectOscillations()
detect_oscillations_scipy = DetectOscillationsScipY()


def check_states(y0: Array, n_random: int, seed: int) -> list[Array]:
    """States for the compiled-derivative checks: y0, then random states around it.

    y0 comes first, as the solvers start there. The random states (scaled
    U(0.5, 1.5)) exercise entries that vanish at y0, e.g. where states are 0.
    """
    rng = np.random.default_rng(seed)
    scale = np.where(y0 > 0, y0, 1.0)
    return [y0, *(scale * rng.uniform(0.5, 1.5, len(y0)) for _ in range(n_random))]


def rhs_disagreement(
    rhs: Callable[[Array], Array],
    model: Any,
    t: float,
    y0: Array,
    *,
    n_states: int,
    rtol: float,
) -> list[int]:
    """Variables where a compiled `rhs(y)` disagrees with `model(t, y)`.

    Compares at random states around y0 (scaled U(0.5, 1.5), seed 0), not at
    y0 itself: at a steady state the right-hand side is only rounding noise,
    which can't be compared. States the model can't evaluate are skipped.
    Returns the disagreeing variables of the first state that has any.
    """
    rng = np.random.default_rng(0)
    scale = np.where(y0 > 0, y0, 1.0)
    for _ in range(n_states):
        y = scale * rng.uniform(0.5, 1.5, len(y0))
        try:
            expected = np.asarray(model(t, y), dtype=float)
        except (ArithmeticError, ValueError):
            continue
        got = rhs(y)
        finite = expected[np.isfinite(expected)]
        atol = rtol * (np.abs(finite).max() if finite.size else 1.0) + 1e-12
        close = np.isclose(got, expected, rtol=rtol, atol=atol, equal_nan=True)
        if not close.all():
            return np.flatnonzero(~close).tolist()
    return []
