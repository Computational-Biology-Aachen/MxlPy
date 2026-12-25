# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Loss functions and the measurement noise model of likelihood losses.

References
----------
- Likelihood of censored data: Tobin (1958). Estimation of relationships for limited
  dependent variables. Econometrica 26(1). https://doi.org/10.2307/1907382
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mxlpy.types import Array

__all__ = [
    "GaussianNll",
    "Noise",
    "NoiseLike",
    "cosine_similarity",
    "mae",
    "mean",
    "mean_absolute_percentage",
    "mean_squared",
    "mean_squared_logarithmic",
    "rmse",
]

# A value per noise component: one for all observables, one per observable
# (mapping or Series) or one per data point (DataFrame shaped like the data)
type _PerEntry = float | Mapping[str, float] | pd.Series | pd.DataFrame

_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
# Below this, a pseudo-residual counts as zero and its derivative as its limit
_TINY = 1e-150


def _as_entries(value: _PerEntry | None) -> float | pd.Series | pd.DataFrame | None:
    if isinstance(value, Mapping):
        return pd.Series(value, dtype=float)
    if value is None or isinstance(value, (pd.Series, pd.DataFrame)):
        return value
    return float(value)


def _broadcast(
    value: float | pd.Series | pd.DataFrame | None,
    data: pd.Series | pd.DataFrame,
    fill: float,
) -> Array:
    """`value` as an array shaped like `data`, `fill` where it's not given."""
    if value is None:
        return np.full(data.shape, fill)
    if isinstance(value, pd.DataFrame):
        if isinstance(data, pd.Series):
            msg = "values per data point (a DataFrame) need time course data"
            raise ValueError(msg)  # noqa: TRY004, invalid input like the others
        out = value.reindex(index=data.index, columns=data.columns).to_numpy(
            dtype=float
        )
    elif isinstance(value, pd.Series):
        keys = data.index if isinstance(data, pd.Series) else data.columns
        out = np.broadcast_to(
            value.reindex(keys).to_numpy(dtype=float), data.shape
        ).copy()
    else:
        out = np.full(data.shape, float(value))
    return np.where(np.isnan(out), fill, out)


@dataclass(frozen=True, eq=False)
class Noise:
    """Known measurement noise of each observable, and its detection limits.

    The standard deviation of a measurement is evaluated on the model's
    prediction ŷ (so it needs no data, e.g. for planning experiments) from
    an absolute part `a` and a relative part `b`:

    - `form="variance"` (default): sigma² = a² + b²ŷ², smooth at ŷ = 0
    - `form="sd"`: sigma = a + b·|ŷ|

    Both parts are known constants, nothing is estimated. With a relative
    part sigma depends on the parameters, so the negative log-likelihood of
    `GaussianNll` includes its `log sigma` term.

    A measurement at or below a `lower_limit` (limit of detection) or at or
    above an `upper_limit` (saturation) is censored: it only says the value
    lies beyond the limit and enters the likelihood through the normal
    cumulative distribution instead of the density. Censored entries can
    also be marked explicitly with `censored`, their data may then be NaN.

    Parameters
    ----------
    absolute
        Absolute part `a`: one value, one per observable (mapping or Series)
        or one per data point (DataFrame like the data)
    relative
        Relative part `b`, given like `absolute`
    form
        How the parts combine, see above
    lower_limit
        Lower detection limit, given like `absolute`; None for none
    upper_limit
        Upper detection limit, given like `absolute`; None for none
    censored
        Boolean mask like the data (or per observable for steady-state
        data) of censored entries, by default the data beyond a limit

    Examples
    --------
        >>> noise = fit.Noise(absolute={"x": 0.05, "y": 0.1}, relative=0.1)
        >>> fit.time_course(model, p0=p0, data=data,
        ...                 loss_fn=fit.GaussianNll(noise),
        ...                 minimizer=fit.LeastSquaresMinimizer())
        >>> fit.Noise(0.02, lower_limit={"pERK": 0.05})

    """

    absolute: _PerEntry = 0.0
    relative: _PerEntry = 0.0
    form: Literal["variance", "sd"] = "variance"
    lower_limit: _PerEntry | None = None
    upper_limit: _PerEntry | None = None
    censored: pd.DataFrame | pd.Series | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Normalise the inputs and check the parts are non-negative."""
        for name in ("absolute", "relative", "lower_limit", "upper_limit"):
            object.__setattr__(self, name, _as_entries(getattr(self, name)))
        if self.form not in ("variance", "sd"):
            msg = f"form has to be 'variance' or 'sd', not {self.form!r}"
            raise ValueError(msg)
        for name in ("absolute", "relative"):
            value = cast(float | pd.Series | pd.DataFrame, getattr(self, name))
            values = np.asarray(
                value.to_numpy(dtype=float)
                if isinstance(value, (pd.Series, pd.DataFrame))
                else value,
                dtype=float,
            )
            given = ~np.isnan(values)
            if not (np.isfinite(values[given]).all() and (values[given] >= 0).all()):
                msg = f"The {name} noise has to be non-negative and finite"
                raise ValueError(msg)

    @property
    def is_constant(self) -> bool:
        """Whether sigma doesn't depend on the prediction and nothing is censored."""
        return (
            _is_zero(cast(float | pd.Series | pd.DataFrame, self.relative))
            and self.lower_limit is None
            and self.upper_limit is None
            and self.censored is None
        )

    def sigma(self, prediction: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
        """Standard deviation of measurements of `prediction`, shaped like it.

        Parameters
        ----------
        prediction
            Model prediction (time course or steady state)

        """
        sigma, _ = self._sigma(prediction)
        return _like(sigma, prediction)

    def d_sigma(self, prediction: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
        """Derivative dsigma/dŷ of the standard deviation, shaped like `prediction`.

        - `form="variance"`: dsigma/dŷ = b²ŷ / sigma (0 where sigma = 0)
        - `form="sd"`: dsigma/dŷ = b·sign(ŷ)

        It needs no data, e.g. for the variance term of the Fisher
        information of a planned experiment.

        Parameters
        ----------
        prediction
            Model prediction (time course or steady state)

        """
        _, d_sigma = self._sigma(prediction)
        return _like(d_sigma, prediction)

    def fisher_weights(
        self, prediction: pd.Series | pd.DataFrame, *, variance_term: bool = True
    ) -> pd.Series | pd.DataFrame:
        """Per-entry weights w of the expected Gaussian Fisher information.

        With J the Jacobian of the prediction w.r.t. the parameters, the
        expected information of measuring every entry once is
        F = Jᵀ diag(w) J, with

            w = τ / sigma² + 2 (sigma' / sigma)²

        where sigma' = dsigma/dŷ (`d_sigma`). The second (variance) term is
        the information in the dependence of sigma on the prediction; it's
        left out without `variance_term` (the Gauss-Newton weights of the
        residuals only, like `identify.fisher_information`'s default).

        τ is the expected (Tobit) information of a normal censored at the
        `lower_limit` L and `upper_limit` U relative to an uncensored one,
        with l = (L - ŷ)/sigma and h = (U - ŷ)/sigma:

            τ = Φ(h) - Φ(l) + lφ(l) - hφ(h) + φ(l)²/Φ(l) + φ(h)²/(1 - Φ(h))

        and τ = 1 without limits. It depends only on the prediction and the
        limits, so it needs no data (`censored` marks data and is ignored).
        Entries with a limit get no variance term.

        Parameters
        ----------
        prediction
            Model prediction (time course or steady state)
        variance_term
            Whether to include the information of sigma's dependence on the
            prediction (the exact expected information)

        """
        sigma, d_sigma = self._sigma(prediction)
        lower = _broadcast(cast(float, self.lower_limit), prediction, -np.inf)
        upper = _broadcast(cast(float, self.upper_limit), prediction, np.inf)
        rows = _fisher_row_weights(
            prediction.to_numpy(dtype=float),
            sigma,
            d_sigma,
            lower,
            upper,
            variance_term=variance_term,
        )
        return _like(np.sum(np.square(rows), axis=0), prediction)

    def standardised_residuals(
        self, prediction: pd.Series | pd.DataFrame, data: pd.Series | pd.DataFrame
    ) -> pd.Series | pd.DataFrame:
        """Noise-weighted (Pearson) residuals (ŷ - y) / sigma(ŷ), shaped like `data`.

        Sigma is evaluated on the prediction, which is aligned to the data by
        label. Censored entries and entries missing in the data or the
        prediction are NaN. For a model that is right, the finite entries
        are independent standard normal, so the sum of their squares is
        χ²-distributed (see `fit.chi2_test`), also with a relative part.

        Parameters
        ----------
        prediction
            Model prediction (time course or steady state)
        data
            Measured data

        """
        bound = _bind_noise(self, data)
        pred = _aligned(prediction, data).ravel()
        sigma, _ = bound.sigma(pred)
        compared = bound.observed & ~bound.censored & np.isfinite(pred)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(compared, (pred - bound.y) / sigma, np.nan)
        return _like(z.reshape(data.shape), data)

    def _sigma(self, prediction: pd.Series | pd.DataFrame) -> tuple[Array, Array]:
        """Sigma and dsigma/dŷ at `prediction`, as arrays shaped like it."""
        a = _broadcast(cast(float, self.absolute), prediction, 0.0)
        b = _broadcast(cast(float, self.relative), prediction, 0.0)
        return _sigma(a, b, prediction.to_numpy(dtype=float), self.form)


def _like(
    values: Array, prediction: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """`values` labelled like `prediction`."""
    if isinstance(prediction, pd.Series):
        return pd.Series(values, index=prediction.index, name=prediction.name)
    return pd.DataFrame(values, index=prediction.index, columns=prediction.columns)


def _bind_noise(noise: Noise, data: pd.Series | pd.DataFrame) -> _BoundNoise:
    """The noise of every entry of `data`, flattened."""
    values = data.to_numpy(dtype=float).ravel()
    a = _broadcast(cast(float, noise.absolute), data, 0.0).ravel()
    b = _broadcast(cast(float, noise.relative), data, 0.0).ravel()
    lower = _broadcast(cast(float, noise.lower_limit), data, -np.inf).ravel()
    upper = _broadcast(cast(float, noise.upper_limit), data, np.inf).ravel()
    finite = np.isfinite(values)
    if noise.censored is None:
        cens_lo = finite & (values <= lower)
        cens_hi = finite & (values >= upper)
    else:
        if isinstance(noise.censored, pd.DataFrame):
            if isinstance(data, pd.Series):
                msg = "censored per data point (a DataFrame) needs time course data"
                raise ValueError(msg)  # noqa: TRY004
            mask = noise.censored.reindex(index=data.index, columns=data.columns)
        else:
            keys = data.index if isinstance(data, pd.Series) else data.columns
            mask = pd.DataFrame(
                np.broadcast_to(
                    noise.censored.reindex(keys).to_numpy(dtype=object), data.shape
                )
            )
        flags = mask.fillna(value=False).to_numpy(dtype=bool).ravel()
        has_lo, has_hi = np.isfinite(lower), np.isfinite(upper)
        if (bad := flags & ~has_lo & ~has_hi).any():
            msg = f"{int(bad.sum())} censored entries have no detection limit"
            raise ValueError(msg)
        ambiguous = flags & has_lo & has_hi & ~finite
        if ambiguous.any():
            msg = (
                "Censored entries without data can't tell the lower from the "
                "upper limit; give their data or a single limit"
            )
            raise ValueError(msg)
        by_value_hi = finite & has_hi & (values >= upper)
        cens_hi = flags & (by_value_hi | ~has_lo)
        cens_lo = flags & ~cens_hi
    y = np.where(cens_lo, lower, np.where(cens_hi, upper, values))
    observed = finite | cens_lo | cens_hi
    sigma_max, _ = _sigma(a, b, np.where(np.isfinite(y), y, 0.0), noise.form)
    if (
        not ((a[observed] > 0) | (b[observed] > 0)).all()
        or not np.isfinite(sigma_max[observed]).all()
    ):
        msg = "The noise has to be positive and finite for every observed data point"
        raise ValueError(msg)
    return _BoundNoise(
        y=y,
        a=a,
        b=b,
        lower=lower,
        upper=upper,
        cens_lo=cens_lo,
        cens_hi=cens_hi,
        observed=observed,
        form=noise.form,
    )


def _is_zero(value: float | pd.Series | pd.DataFrame) -> bool:
    values = (
        value.to_numpy(dtype=float)
        if isinstance(value, (pd.Series, pd.DataFrame))
        else np.asarray(value, dtype=float)
    )
    return bool(np.all(np.nan_to_num(values) == 0))


# Noise of a likelihood loss: a sigma (one value, per observable or per data
# point) or a `Noise`
type NoiseLike = float | pd.Series | pd.DataFrame | Noise


def as_noise(noise: NoiseLike) -> Noise:
    """`noise` as a `Noise`, a sigma as its absolute part."""
    if isinstance(noise, Noise):
        return noise
    if isinstance(noise, Mapping) and not isinstance(noise, pd.Series):
        return Noise(absolute=pd.Series(noise, dtype=float))
    values = (
        noise.to_numpy(dtype=float)
        if isinstance(noise, (pd.Series, pd.DataFrame))
        else np.asarray(noise, dtype=float)
    )
    given = ~np.isnan(values)
    if not (np.isfinite(values[given]).all() and (values[given] > 0).all()):
        msg = "sigma has to be positive and finite"
        raise ValueError(msg)
    return Noise(absolute=noise)


def _sigma(a: Array, b: Array, pred: Array, form: str) -> tuple[Array, Array]:
    """Sigma and dsigma/dŷ."""
    if form == "variance":
        sigma = np.sqrt(a * a + b * b * pred * pred)
        with np.errstate(invalid="ignore", divide="ignore"):
            d_sigma = np.where(sigma > 0, b * b * pred / sigma, 0.0)
        return sigma, d_sigma
    return a + b * np.abs(pred), b * np.sign(pred)


@dataclass(frozen=True)
class _BoundNoise:
    """Noise of the entries of a data set, flattened.

    `y` holds the data with censored entries replaced by their limit,
    `observed` marks the entries entering the likelihood.
    """

    y: Array
    a: Array
    b: Array
    lower: Array
    upper: Array
    cens_lo: NDArray[np.bool_]
    cens_hi: NDArray[np.bool_]
    observed: NDArray[np.bool_]
    form: str

    def select(self, mask: NDArray[np.bool_]) -> _BoundNoise:
        """The entries in `mask`."""
        return _BoundNoise(
            y=self.y[mask],
            a=self.a[mask],
            b=self.b[mask],
            lower=self.lower[mask],
            upper=self.upper[mask],
            cens_lo=self.cens_lo[mask],
            cens_hi=self.cens_hi[mask],
            observed=self.observed[mask],
            form=self.form,
        )

    @property
    def is_constant(self) -> bool:
        """Whether sigma doesn't depend on the prediction and nothing is censored."""
        return not ((self.b != 0).any() or self.cens_lo.any() or self.cens_hi.any())

    @property
    def censored(self) -> NDArray[np.bool_]:
        return self.cens_lo | self.cens_hi

    @property
    def floor(self) -> Array:
        """Sigma the `log sigma` terms are relative to: the absolute part, else 1."""
        return np.where(self.a > 0, self.a, 1.0)

    @property
    def has_squares(self) -> bool:
        """Whether the likelihood is a sum of squares (sigma ≥ floor everywhere)."""
        return not ((self.a == 0) & (self.b > 0) & ~self.censored).any()

    def sigma(self, pred: Array) -> tuple[Array, Array]:
        """Sigma and dsigma/dŷ at the prediction."""
        return _sigma(self.a, self.b, pred, self.form)

    def _log_ratio(self, pred: Array, sigma: Array) -> Array:
        """log(sigma / floor), without cancellation for small relative parts."""
        if self.form != "variance":
            return np.log(sigma / self.floor)
        positive = self.a > 0
        ratio = self.b * pred / np.where(positive, self.a, 1.0)
        return np.where(positive, 0.5 * np.log1p(ratio * ratio), np.log(sigma))

    def _censored_terms(
        self, pred: Array, sigma: Array, d_sigma: Array
    ) -> tuple[Array, Array]:
        """-log Φ(u) of censored entries and its derivative w.r.t. ŷ.

        u = (L - ŷ) / sigma below a lower limit, (ŷ - U) / sigma above an upper one.
        """
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            u = np.where(
                self.cens_lo, (self.lower - pred) / sigma, (pred - self.upper) / sigma
            )
            du = np.where(
                self.cens_lo, (-1 - u * d_sigma) / sigma, (1 - u * d_sigma) / sigma
            )
            log_cdf = log_ndtr(u)
            ratio = np.exp(-0.5 * u * u - _LOG_SQRT_2PI - log_cdf)
        return -log_cdf, -ratio * du

    def nll(self, pred: Array) -> float:
        """Negative log-likelihood up to a constant (`log sigma` relative to `floor`)."""
        sigma, d_sigma = self.sigma(pred)
        z = (pred - self.y) / sigma
        terms = 0.5 * z * z + self._log_ratio(pred, sigma)
        if (censored := self.censored).any():
            cens, _ = self._censored_terms(pred, sigma, d_sigma)
            terms = np.where(censored, cens, terms)
        return float(np.sum(terms))

    def log_likelihood(self, pred: Array) -> float:
        """Normalised log-likelihood (log density, log probability if censored)."""
        uncensored = ~self.censored
        constant = np.sum(np.log(self.floor[uncensored]) + _LOG_SQRT_2PI)
        return -self.nll(pred) - float(constant)

    def d_nll(self, pred: Array) -> Array:
        """D nll / dŷ."""
        sigma, d_sigma = self.sigma(pred)
        z = (pred - self.y) / sigma
        grad = z / sigma + (1 - z * z) * d_sigma / sigma
        if (censored := self.censored).any():
            _, d_cens = self._censored_terms(pred, sigma, d_sigma)
            grad = np.where(censored, d_cens, grad)
        return grad

    def residuals(self, pred: Array) -> tuple[Array, Array]:
        """Residual vector R with nll = ΣR²/2 and dR/dŷ (diagonal per block).

        One block (ŷ - y)/sigma for constant noise, else two: the standardised
        residual (or √(2·(-log Φ)) of censored entries) and the signed
        √(2·log(sigma/floor)) of the `log sigma` term.
        """
        sigma, d_sigma = self.sigma(pred)
        z = (pred - self.y) / sigma
        if self.is_constant:
            return z, 1 / sigma
        if not self.has_squares:
            msg = (
                "Relative noise without an absolute part has no least-squares "
                "form; give an absolute part or use a scalar minimizer, e.g. "
                "LocalScipyMinimizer"
            )
            raise TypeError(msg)
        main, d_main = z, (1 - z * d_sigma) / sigma
        if (censored := self.censored).any():
            cens, d_cens = self._censored_terms(pred, sigma, d_sigma)
            root = np.sqrt(2 * np.maximum(cens, 0.0))
            with np.errstate(invalid="ignore", divide="ignore"):
                d_root = np.where(root > _TINY, d_cens / root, 0.0)
            main = np.where(censored, root, main)
            d_main = np.where(censored, d_root, d_main)
        log_term = np.maximum(self._log_ratio(pred, sigma), 0.0)
        sign = np.where(pred < 0, -1.0, 1.0)
        extra = sign * np.sqrt(2 * log_term)
        with np.errstate(invalid="ignore", divide="ignore"):
            d_extra = np.where(
                np.abs(extra) > _TINY,
                sign * d_sigma / (sigma * np.abs(np.where(extra == 0, 1.0, extra))),
                self.b / self.floor,
            )
        if censored.any():
            extra = np.where(censored, 0.0, extra)
            d_extra = np.where(censored, 0.0, d_extra)
        return np.concatenate([main, extra]), np.concatenate([d_main, d_extra])

    def fisher_weights(self, pred: Array, *, variance_term: bool) -> list[Array]:
        """Row weights of the expected Fisher information, one array per block.

        The design rows are the prediction Jacobian times each weight, so
        that the information is their Gram matrix, see `_fisher_row_weights`.
        """
        sigma, d_sigma = self.sigma(pred)
        return _fisher_row_weights(
            pred, sigma, d_sigma, self.lower, self.upper, variance_term=variance_term
        )


def _fisher_row_weights(
    pred: Array,
    sigma: Array,
    d_sigma: Array,
    lower: Array,
    upper: Array,
    *,
    variance_term: bool,
) -> list[Array]:
    """Row weights of the expected Fisher information, one array per block.

    1/sigma per entry times √τ of the expected (Tobit) information of entries
    with detection limits, and with `variance_term` a second block
    √2·sigma'/sigma from the dependence of sigma on the prediction (entries
    without limits only). The per-entry Fisher weight is their sum of squares.
    """
    limited = np.isfinite(lower) | np.isfinite(upper)
    weights: list[Array] = [np.sqrt(_tobit_weight(lower, upper, pred, sigma)) / sigma]
    if variance_term:
        weights.append(np.where(limited, 0.0, math.sqrt(2) * d_sigma / sigma))
    return weights


def _tobit_weight(lower: Array, upper: Array, pred: Array, sigma: Array) -> Array:
    """Expected information of a censored normal relative to an uncensored one.

    With l = (L - ŷ)/sigma and h = (U - ŷ)/sigma: Φ(h) - Φ(l) + lφ(l) - hφ(h)
    + φ(l)²/Φ(l) + φ(h)²/(1 - Φ(h)); 1 without limits.
    """
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        lo = (lower - pred) / sigma
        hi = (upper - pred) / sigma

        def pdf(x: Array) -> Array:
            return np.where(np.isfinite(x), np.exp(-0.5 * x * x - _LOG_SQRT_2PI), 0.0)

        def tail(phi: Array, log_cdf: Array) -> Array:
            return np.where(
                phi > 0, np.exp(2 * np.log(np.maximum(phi, 1e-300)) - log_cdf), 0.0
            )

        p_lo, p_hi = pdf(lo), pdf(hi)
        w = (
            ndtr(hi)
            - ndtr(lo)
            + np.where(np.isfinite(lo), lo * p_lo, 0.0)
            - np.where(np.isfinite(hi), hi * p_hi, 0.0)
            + tail(p_lo, log_ndtr(lo))
            + tail(p_hi, log_ndtr(-hi))
        )
    return np.clip(w, 0.0, 1.0)


def _merge_noise(
    noise: Noise,
    data: pd.Series | pd.DataFrame,
    merged: pd.Series | pd.DataFrame,
    entries: Mapping[object, float],
) -> Noise:
    """`noise` per entry of `merged` (data plus pseudo points), see `_Problem`.

    `entries` maps the labels of the pseudo points (target, or (time,
    target) for time courses) to their absolute sigma; they have no relative
    part and no limits.
    """

    def extend(values: Array) -> pd.Series | pd.DataFrame:
        if isinstance(data, pd.Series):
            return pd.Series(values, index=data.index).reindex(merged.index)
        out = pd.DataFrame(values, index=data.index, columns=data.columns)
        out = out.reindex(columns=merged.columns)
        if len(missing := merged.index.difference(out.index)) > 0:
            out = pd.concat(
                [out, pd.DataFrame(np.nan, index=missing, columns=out.columns)]
            ).sort_index(kind="mergesort")
        return out

    absolute = extend(_broadcast(cast(float, noise.absolute), data, 0.0))
    relative = extend(_broadcast(cast(float, noise.relative), data, 0.0))
    lower = extend(_broadcast(cast(float, noise.lower_limit), data, np.nan))
    upper = extend(_broadcast(cast(float, noise.upper_limit), data, np.nan))
    for key, sigma in entries.items():
        absolute.loc[key] = sigma  # type: ignore[index]
        relative.loc[key] = 0.0  # type: ignore[index]
        lower.loc[key] = np.nan  # type: ignore[index]
        upper.loc[key] = np.nan  # type: ignore[index]
    censored = None
    if noise.censored is not None:
        flags = _bind_noise(noise, data).censored.reshape(data.shape).astype(float)
        censored = extend(flags).fillna(0.0).astype(bool)
    return replace(
        noise,
        absolute=absolute,
        relative=relative,
        lower_limit=lower,
        upper_limit=upper,
        censored=censored,
    )


@dataclass(frozen=True)
class GaussianNll:
    """Negative log-likelihood of Gaussian measurement noise.

    For constant noise sigma, `Σ ((prediction - data) / sigma)² / 2`, i.e. half the
    chi-square, the negative log-likelihood up to a constant. With a
    relative part (`fit.Noise`) sigma is evaluated on the prediction and the
    `log sigma` terms (relative to the absolute part) are added; censored
    entries contribute `-log Φ` of their distance to the detection limit.
    Unlike the heuristic losses, this makes a fit a maximum-likelihood
    estimate, and with a `prior` a maximum-a-posteriori one, and
    differences in it are comparable between models and parameter values
    (likelihood ratios).

    Data and prediction are always compared unscaled (`standard_scale` is
    ignored), as the noise is in data units. Missing data is skipped.
    Least-squares minimizers minimize it exactly, using residuals whose sum
    of squares is twice the loss.

    Parameters
    ----------
    noise
        Measurement noise: a `fit.Noise`, or the standard deviation sigma as a
        scalar, one value per observable (Series) or per data point
        (DataFrame like the data)

    Attributes
    ----------
    is_likelihood
        Marks the loss as a negative log-likelihood: fits compare data and
        prediction unscaled, and differences in it are calibrated, e.g. for
        the confidence thresholds of `mxlpy.identify.profile_likelihood`.
        Custom likelihood losses can set it as well

    Examples
    --------
        >>> fit.time_course(model, p0=p0, data=data,
        ...                 loss_fn=fit.GaussianNll(0.05),
        ...                 minimizer=fit.LeastSquaresMinimizer())
        >>> fit.GaussianNll(fit.Noise(absolute=0.01, relative=0.1))

    """

    noise: NoiseLike = 1.0
    is_likelihood: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Convert a sigma to a `Noise`."""
        object.__setattr__(self, "noise", as_noise(self.noise))

    def __call__(
        self,
        y_pred: pd.DataFrame | pd.Series,
        y_true: pd.DataFrame | pd.Series,
    ) -> float:
        """Negative log-likelihood of the data given the prediction.

        Parameters
        ----------
        y_pred
            Predicted values.
        y_true
            True (observed) values.

        Returns
        -------
        float
            Negative log-likelihood up to a constant.

        """
        bound = _bind_noise(as_noise(self.noise), y_true)
        pred = _aligned(y_pred, y_true).ravel()
        # Entries the prediction lacks are skipped, like missing data
        compared = bound.observed & np.isfinite(pred)
        return bound.select(compared).nll(pred[compared])


def _aligned(
    y_pred: pd.DataFrame | pd.Series, y_true: pd.DataFrame | pd.Series
) -> Array:
    """The prediction as an array shaped like the data, by label."""
    if isinstance(y_true, pd.Series):
        if isinstance(y_pred, pd.DataFrame):
            # steady state: a one-row table of the prediction
            y_pred = y_pred.iloc[-1]
        pred = (
            y_pred
            if y_pred.index.equals(y_true.index)
            else y_pred.reindex(y_true.index)
        )
        return np.asarray(pred, dtype=float)
    frame = cast(pd.DataFrame, y_pred)
    if not frame.columns.equals(y_true.columns):
        frame = frame.reindex(columns=y_true.columns)
    if not frame.index.equals(y_true.index):
        frame = frame.reindex(index=y_true.index)
    return frame.to_numpy(dtype=float)


def _is_likelihood(loss_fn: object) -> bool:
    """Whether a loss is a negative log-likelihood (has `is_likelihood`)."""
    return bool(getattr(loss_fn, "is_likelihood", False))


def mean(
    y_pred: pd.DataFrame | pd.Series,
    y_true: pd.DataFrame | pd.Series,
) -> float:
    """Calculate mean error between model and data.

    Parameters
    ----------
    y_pred
        Predicted values.
    y_true
        True (observed) values.

    Returns
    -------
    float
        Mean error.

    """
    return cast(float, np.mean(y_pred - y_true))


def mean_squared(
    y_pred: pd.DataFrame | pd.Series,
    y_true: pd.DataFrame | pd.Series,
) -> float:
    """Calculate mean squared error between model and data.

    Parameters
    ----------
    y_pred
        Predicted values.
    y_true
        True (observed) values.

    Returns
    -------
    float
        Mean squared error.

    """
    return cast(float, np.mean(np.square(y_pred - y_true)))


def rmse(
    y_pred: pd.DataFrame | pd.Series,
    y_true: pd.DataFrame | pd.Series,
) -> float:
    """Calculate root mean square error between model and data.

    Parameters
    ----------
    y_pred
        Predicted values.
    y_true
        True (observed) values.

    Returns
    -------
    float
        Root mean square error.

    """
    return cast(float, np.sqrt(np.mean(np.square(y_pred - y_true))))


def mae(
    y_pred: pd.DataFrame | pd.Series,
    y_true: pd.DataFrame | pd.Series,
) -> float:
    """Calculate mean absolute error.

    Parameters
    ----------
    y_pred
        Predicted values.
    y_true
        True (observed) values.

    Returns
    -------
    float
        Mean absolute error.

    """
    return cast(float, np.mean(np.abs(y_true - y_pred)))


def mean_absolute_percentage(
    y_pred: pd.DataFrame | pd.Series,
    y_true: pd.DataFrame | pd.Series,
) -> float:
    """Calculate mean absolute percentage error.

    Parameters
    ----------
    y_pred
        Predicted values.
    y_true
        True (observed) values.

    Returns
    -------
    float
        Mean absolute percentage error.

    """
    return cast(float, 100 * np.mean(np.abs((y_true - y_pred) / y_true)))


def mean_squared_logarithmic(
    y_pred: pd.DataFrame | pd.Series,
    y_true: pd.DataFrame | pd.Series,
) -> float:
    """Calculate mean squared logarithmic error between model and data.

    Parameters
    ----------
    y_pred
        Predicted values.
    y_true
        True (observed) values.

    Returns
    -------
    float
        Mean squared logarithmic error.

    """
    return cast(float, np.mean(np.square(np.log(y_pred + 1) - np.log(y_true + 1))))


def cosine_similarity(
    y_pred: pd.DataFrame | pd.Series,
    y_true: pd.DataFrame | pd.Series,
) -> float:
    """Calculate negative cosine similarity between model and data.

    Parameters
    ----------
    y_pred
        Predicted values.
    y_true
        True (observed) values.

    Returns
    -------
    float
        Negative cosine similarity.

    """
    norm = np.linalg.norm
    return cast(float, -np.sum(norm(y_pred, 2) * norm(y_true, 2)))
