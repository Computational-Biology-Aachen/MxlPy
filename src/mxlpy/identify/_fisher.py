# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Fisher information and asymptotic parameter uncertainty.

References
----------
- Sloppy parameter combinations: Gutenkunst et al. (2007). Universally sloppy parameter
  sensitivities in systems biology models. PLoS Comput. Biol. 3(10), e189.
  https://doi.org/10.1371/journal.pcbi.0030189
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from scipy import stats

from mxlpy import fit
from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.analysis._conditions import check_condition
from mxlpy.distributions import Laplace
from mxlpy.fit._gradient import GradientResidual, _log_names
from mxlpy.fit._problem import _edited, check_estimable, make_parts
from mxlpy.fit.abstract import (
    _Settings,
    _split_p0,
    as_conditions,
    check_linear_weights,
    without_weights,
)
from mxlpy.fit.diagnostics import GoodnessOfFit, chi2_test
from mxlpy.fit.penalties import (
    Penalty,
    PriorPenalty,
    _penalty_jacobian,
    _residual_capable,
    collect_penalties,
)
from mxlpy.fit.residuals import (
    protocol_time_course_residual,
    scenario_residual,
    steady_state_residual,
    time_course_residual,
)
from mxlpy.runners import default_runner

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy._ode_builder import OdeModelBuilder
    from mxlpy.analysis import Scenario
    from mxlpy.distributions import Prior
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.abstract import Data
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.types import Array

__all__ = [
    "FisherInformation",
    "fisher_information",
]


###############################################################################
# Fisher information
###############################################################################


@dataclass(kw_only=True)
class FisherInformation:
    """Fisher information of a fit and the asymptotic parameter uncertainty.

    Built from the noise-weighted residual Jacobian `S` (the design matrix),
    with the Fisher information `F = SᵀS` and the asymptotic covariance
    `F⁻¹`. Rank deficiency is handled with a singular value decomposition:
    directions with singular values below `rtol` times the largest are
    non-identifiable, and the covariance is the pseudo-inverse.

    Attributes
    ----------
    parameters
        Parameter values the information was evaluated at
    design
        Weighted prediction Jacobian `∂y/∂θ / sigma`, one row per data point
        (times the square root of the expected information of a censored
        normal for observables with detection limits). With
        `variance_term`, rows of the information sigma carries about the
        parameters follow, with priors their pseudo-residual Jacobian rows;
        then the rows get a last index level `term` ("mean", "variance" or
        "prior")
    residuals
        Standardised residuals `(prediction - data) / sigma`, NaN for
        censored entries
    residual_variance
        Noise variance the residuals were weighted with if it was estimated
        (`Σr² / (n - p)` of the unweighted residuals), else 1
    sigma_estimated
        Whether the noise level was estimated from the residuals
    log_parameters
        Parameters whose uncertainty is expressed in log10 units
    rtol
        Relative singular value tolerance of the rank decision

    """

    parameters: pd.Series
    design: pd.DataFrame
    residuals: pd.Series
    residual_variance: float
    sigma_estimated: bool
    log_parameters: set[str] = field(default_factory=set)
    rtol: float

    @cached_property
    def _svd(self) -> tuple[Array, Array]:
        """Singular values (descending, padded to p) and right vectors (p x p)."""
        s = self.design.to_numpy()
        p = s.shape[1]
        # QR first, so the right singular vectors are complete even if there
        # are fewer data points than parameters, without an n x n matrix
        r = np.linalg.qr(s, mode="r") if s.shape[0] > p else s
        _, sv, vt = np.linalg.svd(r, full_matrices=True)
        return np.pad(sv, (0, p - len(sv))), vt

    @property
    def rank(self) -> int:
        """Numerical rank of the design matrix."""
        sv, _ = self._svd
        return int((sv > self.rtol * sv.max(initial=0.0)).sum())

    @property
    def matrix(self) -> pd.DataFrame:
        """Fisher information matrix `F = SᵀS`, with priors the posterior precision."""
        s = self.design.to_numpy()
        names = self.design.columns
        return pd.DataFrame(s.T @ s, index=names, columns=names)

    @property
    def likelihood_matrix(self) -> pd.DataFrame:
        """Information of the data alone, without the rows of priors."""
        s = self.design
        if "term" in s.index.names:
            s = s[s.index.get_level_values("term") != "prior"]
        values = s.to_numpy()
        names = s.columns
        return pd.DataFrame(values.T @ values, index=names, columns=names)

    @cached_property
    def goodness_of_fit(self) -> GoodnessOfFit:
        """χ² test of the residuals (`fit.chi2_test`), without censored entries."""
        return chi2_test(self.residuals, len(self.parameters))

    @property
    def chi2(self) -> float:
        """Sum of the squared weighted residuals (without censored entries)."""
        return self.goodness_of_fit.chi2

    @property
    def dof(self) -> int:
        """Degrees of freedom, (uncensored) data points minus parameters, at least 1."""
        return self.goodness_of_fit.dof

    def eigen(self) -> tuple[pd.Series, pd.DataFrame]:
        """Eigenvalues (descending) and eigenvectors (columns) of `F`.

        Small eigenvalues belong to sloppy parameter combinations, whose
        eigenvectors show which parameters are involved.
        """
        sv, vt = self._svd
        names = self.design.columns
        return (
            pd.Series(sv**2, name="eigenvalue"),
            pd.DataFrame(vt.T, index=names),
        )

    def non_identifiable(self, rtol: float | None = None) -> pd.DataFrame:
        """Parameter combinations the data doesn't determine (null space of `F`).

        One row per combination, columns are the parameters. Empty if all
        parameters are locally identifiable.
        """
        rtol = self.rtol if rtol is None else rtol
        sv, vt = self._svd
        null = sv <= rtol * sv.max(initial=0.0)
        return pd.DataFrame(vt[null], columns=self.design.columns)

    @property
    def covariance(self) -> pd.DataFrame:
        """Asymptotic covariance, the pseudo-inverse of `F`."""
        sv, vt = self._svd
        keep = sv > self.rtol * sv.max(initial=0.0)
        v = vt[keep].T
        cov = (v / sv[keep] ** 2) @ v.T
        names = self.design.columns
        return pd.DataFrame(cov, index=names, columns=names)

    @property
    def std_errors(self) -> pd.Series:
        """Standard errors, `inf` for parameters in a non-identifiable combination."""
        se = pd.Series(
            np.sqrt(np.clip(np.diag(self.covariance), 0, None)),
            index=self.design.columns,
            name="std_error",
        )
        involved = (np.abs(self.non_identifiable().to_numpy()) > 1e-6).any(axis=0)  # noqa: PLR2004
        se[involved] = np.inf
        return se

    @property
    def correlation(self) -> pd.DataFrame:
        """Correlation matrix, `nan` for non-identifiable parameters."""
        cov = self.covariance
        se = np.sqrt(np.diag(cov.to_numpy()))
        corr = cov / np.outer(se, se)
        inf = np.isinf(self.std_errors.to_numpy())
        corr.iloc[inf, :] = np.nan
        corr.iloc[:, inf] = np.nan
        return corr

    def wald_ci(self, alpha: float = 0.95) -> pd.DataFrame:
        """Wald confidence intervals at confidence level `alpha`.

        Uses the t distribution if the noise level was estimated, else the
        normal distribution. Intervals of log parameters are symmetric in
        log10 space. Returns value, std_error, lower and upper per parameter.
        """
        tail = 1 - (1 - alpha) / 2
        q = (
            stats.t.ppf(tail, self.dof)
            if self.sigma_estimated
            else stats.norm.ppf(tail)
        )
        se = self.std_errors
        out = pd.DataFrame(
            {"value": self.parameters, "std_error": se},
            index=self.design.columns,
        )
        for name in out.index:
            value, err = self.parameters[name], se[name]
            if name in self.log_parameters:
                centre = np.log10(value)
                lo, hi = 10 ** (centre - q * err), 10 ** (centre + q * err)
            else:
                lo, hi = value - q * err, value + q * err
            out.loc[name, ["lower", "upper"]] = [lo, hi]
        return out


def residual_fn(
    data: pd.Series | pd.DataFrame,
    protocol: pd.DataFrame | None,
    scenario: Scenario | None = None,
) -> Any:
    """Residual function of the data: steady state, time course, protocol or scenario."""
    if scenario is not None:
        return scenario_residual
    if protocol is not None:
        return protocol_time_course_residual
    if isinstance(data, pd.Series):
        return steady_state_residual
    return time_course_residual


def fisher_information(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
    data: Data,
    parameters: Mapping[str, float] | fit.Fit,
    *,
    noise: NoiseLike | None = None,
    variance_term: bool = False,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    y0: dict[str, float] | None = None,
    protocol: pd.DataFrame | None = None,
    runner: Any | None = None,
    transform: Transform | None = None,
    rtol: float = 1e-6,
) -> FisherInformation:
    """Fisher information and asymptotic uncertainty of fitted parameters.

    Costs one sensitivity evaluation, so it is a cheap first look at
    parameter uncertainty, correlations and identifiability before e.g.
    profile likelihoods. The asymptotic covariance assumes independent
    Gaussian noise and a model that is close to linear around the optimum.

    Parameters
    ----------
    model
        The model, which isn't modified
    data
        A Series fits a steady state, a DataFrame (indexed by time) a time
        course, or a protocol time course if `protocol` is given. Several
        data sets: a mapping of names to data or `fit.Condition`s, whose
        rows are stacked (with a `condition` index level)
    parameters
        Values of the fitted parameters (and initial values), e.g. a fit result
    noise
        Measurement noise: a `fit.Noise` or its standard deviation (a
        scalar, one value per observable (Series) or per data point
        (DataFrame like `data`)). sigma is evaluated on the prediction, and
        observables with detection limits get the expected information of
        a censored normal. If None, the noise variance is estimated from
        the residuals as `Σr² / (n - p)` and Wald intervals use the t
        distribution. The noise of a `fit.Condition` takes precedence
    variance_term
        Whether to add the information carried by a sigma that depends on the
        prediction (relative noise), `2 (∂sigma/∂θ)² / sigma²`, i.e. the exact
        Gaussian Fisher information instead of the Gauss-Newton one
    prior
        Priors of the parameters, as in the fit functions. Their
        pseudo-residual Jacobians add rows (`term` "prior") to the design,
        so `matrix` is the posterior precision of the Laplace approximation
        (the prior's curvature at the given values) and `covariance` the
        posterior covariance; `likelihood_matrix` is the data's part.
        Uniform priors and soft bounds add nothing inside their bounds,
        Laplace priors raise (no curvature)
    penalty
        Further penalties with pseudo-residuals, e.g. `fit.PriorPenalty`
        with a weight, added like `prior`
    y0
        Initial conditions the fit used, if any. Variables in `parameters`
        are fitted initial values, as in the fit functions
    protocol
        Protocol of a protocol time course
    runner
        How the model is simulated and differentiated, see `mxlpy.runners`
    transform
        `log` (or per parameter) to express uncertainties of these
        parameters in log10 units, i.e. relative uncertainties
    rtol
        Singular values of the design matrix below `rtol` times the largest
        count as zero. Sensitivities are only accurate to roughly the
        integration tolerance (or the finite-difference error), so much
        smaller values can't be told apart from zero

    Examples
    --------
        >>> res = fit.time_course(model, p0=p0, data=data).unwrap_or_err()
        >>> fim = identify.fisher_information(model, data, res, noise=0.1)
        >>> fim.wald_ci()
        >>> fim.non_identifiable()

    """
    if isinstance(parameters, fit.Fit):
        parameters = parameters.best_pars
    values = {k: float(v) for k, v in parameters.items()}
    model = deepcopy(model)
    p_names, v_names = _split_p0(model, values)
    conditions = as_conditions(data, y0=y0, protocol=protocol)
    parts = make_parts(model, data, fit.rmse, y0=y0, protocol=protocol)
    local = {v for part in parts for v in part.local.values()}
    if unknown := sorted(set(values) - set(p_names) - set(v_names) - local):
        msg = f"Unknown parameters or variables: {unknown}"
        raise ValueError(msg)
    check_estimable(parts, list(values))
    noises = [noise if c.noise is None else c.noise for c in conditions.values()]
    if any(i is None for i in noises) and not all(i is None for i in noises):
        msg = "Pass noise for all data sets or for none of them"
        raise ValueError(msg)
    estimated = all(i is None for i in noises)
    if variance_term and estimated:
        msg = "variance_term needs a known noise"
        raise ValueError(msg)
    resolved_runner: Any = default_runner(model) if runner is None else runner
    names = list(values)
    model_names = set(p_names) | set(v_names) | set(model.get_addressable_names())
    if not isinstance(model, SteadyStateModelBuilder):
        model_names |= set(model.get_variable_names())
    single = len(parts) == 1
    r_parts, row_parts = [], []
    block_parts: list[list[Any]] = []
    edited: dict[str, Any] = {}
    for part, cond_noise in zip(parts, noises, strict=True):
        m = model if single else deepcopy(model)
        if part.scenario is not None:
            m = _edited(model, m, part.scenario, edited)
        if part.parameters:
            m.update_addressable(part.parameters)
        skip = set(part.parameters) | set(part.local)
        sources = {k: k for k in names if k in model_names and k not in skip}
        sources |= {k: v for k, v in part.local.items() if v in values}
        fitted = {k: values[v] for k, v in sources.items()}
        if part.scenario is not None:
            check_condition(
                part.name,
                part.scenario,
                m,  # type: ignore[arg-type]
                set(fitted),
                differentiable=True,
            )
        part_p, part_v = _split_p0(m, fitted)
        settings = _Settings(
            model=m,
            data=part.data,
            y0=part.y0,
            runner=resolved_runner,
            loss_fn=fit.rmse if cond_noise is None else fit.GaussianNll(cond_noise),
            p_names=part_p,
            v_names=part_v,
            standard_scale=False,
            protocol=part.protocol,
            scenario=part.scenario,
        )
        residual = GradientResidual(
            residual_fn(part.data, part.protocol, part.scenario), settings
        )
        pred = residual._pred_vector(residual._predict(fitted))  # noqa: SLF001
        if not np.isfinite(pred).all():
            msg = "Simulation failed at the given parameters"
            raise ValueError(msg)
        jac = np.zeros((len(pred), len(names)))
        if sources:
            jac[:, [names.index(v) for v in sources.values()]] = (
                residual.prediction_jacobian(fitted)
            )
        if (bound := residual.noise) is None:
            r = pred - residual.data_vector
            blocks = [jac]
        else:
            sigma, _ = bound.sigma(pred)
            # censored entries have no residual, only a limit
            r = np.where(bound.censored, np.nan, (pred - bound.y) / sigma)
            blocks = [
                w[:, None] * jac
                for w in bound.fisher_weights(pred, variance_term=variance_term)
            ]
        mask = residual.mask
        rows: pd.Index
        if isinstance(part.data, pd.DataFrame):
            rows = cast(
                pd.Index,
                pd.MultiIndex.from_product(
                    [part.data.index, part.data.columns], names=["time", "observable"]
                )[mask],
            )
        else:
            rows = pd.Index(part.data.index, name="observable")[mask]
        if not single:
            level_names = list(rows.names)
            rows = pd.MultiIndex.from_tuples(
                [(part.name, *(i if isinstance(i, tuple) else (i,))) for i in rows],
                names=["condition", *level_names],
            )
        r_parts.append(r)
        block_parts.append(blocks)
        row_parts.append(rows)
    r = np.concatenate(r_parts)
    rows = row_parts[0] if single else row_parts[0].append(row_parts[1:])
    design = np.vstack([b[0] for b in block_parts])

    # Weights stay linear (sign-random), as in design.information
    check_linear_weights([model], transform)
    log = _log_names(values, without_weights([model], values, transform))
    factors = np.array([values[k] * np.log(10) if k in log else 1.0 for k in values])

    if estimated:
        n, p = design.shape
        if n <= p:
            msg = "Estimating sigma needs more data points than parameters, pass noise"
            raise ValueError(msg)
        residual_variance = float(np.square(r).sum() / (n - p))
        if residual_variance == 0:
            msg = "The residuals are zero, so the noise can't be estimated, pass noise"
            raise ValueError(msg)
        # Weighting with the estimated noise makes F⁻¹ the covariance as well
        scale = 1 / np.sqrt(residual_variance)
        design, r = design * scale, r * scale
    else:
        residual_variance = 1.0
    design_rows: pd.Index = rows
    extra_rows, extra_labels = [], []
    if variance_term:
        extra_rows.append(np.vstack([b[1] for b in block_parts]))
        extra_labels.append(_with_term(rows, "variance"))
    if penalties := collect_penalties(prior, penalty, names):
        prior_rows, prior_labels = _prior_rows(penalties, values, rows)
        extra_rows.append(prior_rows)
        extra_labels.append(prior_labels)
    if extra_rows:
        design = np.vstack([design, *extra_rows])
        design_rows = _with_term(rows, "mean").append(extra_labels)

    return FisherInformation(
        parameters=pd.Series(values, name="value"),
        design=pd.DataFrame(design * factors, index=design_rows, columns=list(values)),
        residuals=pd.Series(r, index=rows, name="residual"),
        residual_variance=residual_variance,
        sigma_estimated=estimated,
        log_parameters=log,
        rtol=rtol,
    )


def _prior_rows(
    penalties: list[Penalty], values: dict[str, float], rows: pd.Index
) -> tuple[Array, pd.MultiIndex]:
    """Pseudo-residual Jacobian rows of the penalties and their labels.

    A row is labelled with its parameter (or penalty and position) in the
    observable level, the other data levels empty.
    """
    names = list(values)
    blocks, labels = [], []
    for p in penalties:
        if isinstance(p, PriorPenalty) and (
            laplace := [k for k, v in p.prior.items() if isinstance(v, Laplace)]
        ):
            msg = (
                f"Laplace priors (of {laplace}) aren't differentiable at their "
                "location and have no curvature elsewhere, so they have no "
                "Laplace approximation; leave them out of the Fisher information"
            )
            raise ValueError(msg)
        if not _residual_capable(p):
            msg = (
                "The Fisher information needs penalties with pseudo-residuals, "
                f"{type(p).__name__} has none"
            )
            raise TypeError(msg)
        jac = _penalty_jacobian(p, np.array([values[k] for k in p.names], dtype=float))
        block = np.zeros((jac.shape[0], len(names)))
        block[:, [names.index(k) for k in p.names]] = jac
        blocks.append(block)
        labels += (
            list(p.names)
            if isinstance(p, PriorPenalty)
            else [f"{type(p).__name__}[{i}]" for i in range(jac.shape[0])]
        )
    empty = (np.nan,) * (rows.nlevels - 1)
    index = pd.MultiIndex.from_tuples(
        [(*empty, label, "prior") for label in labels],
        names=[*rows.names, "term"],
    )
    return np.vstack(blocks), index


def _with_term(rows: pd.Index, term: str) -> pd.MultiIndex:
    """`rows` with a last index level `term`."""
    tuples = [(*(i if isinstance(i, tuple) else (i,)), term) for i in rows]
    return pd.MultiIndex.from_tuples(tuples, names=[*rows.names, "term"])
