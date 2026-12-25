# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Model adequacy / Markov check with a library of augmented-ODE corrections (#267).

`adequacy` asks whether a fitted mechanism explains the data at all:

1. the measurement noise is fixed once (given, else estimated from the data
   alone with `fit.estimate_sigma`, never from the residuals, which would
   make the χ² test vacuous);
2. the residuals of the base fit are checked for whiteness (Ljung-Box),
   runs and χ²; the triggers are informational, every correction is fitted;
3. every correction of the library is one hidden-state block, trained with
   `fit.augmented_time_course` from the base optimum;
4. each is scored by leave-one-condition-out cross-validation (the folds
   are the h(0) groups of `augmented_time_course`: data sets, or chain roots
   of scenario data sets), by the effective degrees of freedom of the
   penalised fit and by a parametric bootstrap likelihood-ratio test
   against the base model;
5. the mechanistic parameters are re-profiled with one correction present.

Selection of `best`, with ΔNLL the held-out NLL of a correction minus the
base's, summed over the folds, and SE its standard error from the per-fold
differences: a correction is a candidate if ΔNLL < -SE and its bootstrap
p-value is below 0.05. Among the candidates within one SE (of the
lowest-NLL candidate's differences) of the lowest held-out NLL, the one with
the fewest effective degrees of freedom wins; without candidates, `"base"`.
With fewer than three folds the held-out NLL is reported but not used (the
p-value alone makes a candidate), without bootstrap replicates the
p-value isn't used. There is no correction for testing several corrections.

References
----------
- Ljung-Box test: Ljung & Box (1978). On a measure of lack of fit in time series models.
  Biometrika 65(2). https://doi.org/10.1093/biomet/65.2.297
- Parametric bootstrap of the likelihood ratio: McLachlan (1987). On bootstrapping the
  likelihood ratio test statistic for the number of components in a normal mixture.
  Appl. Stat. 36(3). https://doi.org/10.2307/2347790
- Cross-validation, one-standard-error rule and effective degrees of freedom: Hastie,
  Tibshirani & Friedman (2009). The elements of statistical learning, 2nd ed. Springer.
  https://doi.org/10.1007/978-0-387-84858-7
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from wadler_lindig import pformat

from mxlpy import fit
from mxlpy.distributions import Normal
from mxlpy.fit._augmented import (
    _condition_model,
    _h0_groups,
    _run,
    penalty_observations,
)
from mxlpy.fit._problem import setup_problem, start_values
from mxlpy.fit.abstract import as_conditions
from mxlpy.fit.diagnostics import _difference_sigma, _replicate_sigma
from mxlpy.fit.losses import GaussianNll, Noise, as_noise
from mxlpy.fit.residuals import predicted
from mxlpy.parallel import parallelise

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy.distributions import Prior
    from mxlpy.fit import AugmentedFit, NoiseLike
    from mxlpy.fit.diagnostics import GoodnessOfFit, ResidualCheck
    from mxlpy.identify import ProfileLikelihood
    from mxlpy.minimizers.abstract import Bounds
    from mxlpy.types import DynamicModel

__all__ = ["Adequacy", "CorrectionLibrary", "adequacy"]

BLOCK = "adequacy"
"""Name of the hidden-state block of every correction."""
_LAYERS = (8,)
_WEIGHT_PRIOR_SCALE = 0.1  # augmented_time_course's defaults
_CORRECTION_PENALTY = 1e-2
_SIGNIFICANCE = 0.05
_MIN_CV_FOLDS = 3
_MIN_POINTS = 10
_MAX_FAILED = 0.1
_SIGMA_FLOOR = 0.01  # estimate_sigma's floor


@dataclass(kw_only=True)
class CorrectionLibrary:
    """Correction types to test against the base model.

    Every correction is one hidden-state block named `"adequacy"`
    (`add_hidden_states`, hidden layer of width 8) added to the base model.

    Parameters
    ----------
    additive
        Variables that each get an additive learned term (a block without
        hidden states targeting that variable), rows `"additive X"`
    relative
        Reactions (or variables) that each get a relative (multiplicative)
        learned correction, rows `"relative R"`
    hidden_states
        Numbers of hidden states to try, each a block with that many hidden
        states correcting all variables additively, rows `"hidden_states=k"`

    """

    additive: list[str] = field(default_factory=list)
    relative: list[str] = field(default_factory=list)
    hidden_states: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Check for duplicates and numbers of hidden states."""
        for label, items in (
            ("additive", self.additive),
            ("relative", self.relative),
            ("hidden_states", self.hidden_states),
        ):
            if len(set(items)) != len(items):
                msg = f"Duplicate {label} corrections {items}"
                raise ValueError(msg)
        if bad := [k for k in self.hidden_states if k < 1]:
            msg = f"Corrections need at least one hidden state, not {bad}"
            raise ValueError(msg)

    def names(self) -> list[str]:
        """Names of all corrections (rows of `Adequacy.table`)."""
        return (
            [f"additive {x}" for x in self.additive]
            + [f"relative {r}" for r in self.relative]
            + [f"hidden_states={k}" for k in self.hidden_states]
        )

    def _spec(self, name: str) -> tuple[int, list[str] | None, str]:
        """Hidden states, targets (None: all variables) and mechanism of a correction."""
        for x in self.additive:
            if name == f"additive {x}":
                return 0, [x], "additive"
        for r in self.relative:
            if name == f"relative {r}":
                return 0, [r], "relative"
        for k in self.hidden_states:
            if name == f"hidden_states={k}":
                return k, None, "additive"
        msg = f"Unknown correction {name!r}, use one of {self.names()}"
        raise KeyError(msg)


@dataclass(kw_only=True)
class Adequacy:
    """Result of the adequacy check.

    Attributes
    ----------
    triggered
        Whether each residual trigger of the base fit fired (index
        whiteness, runs, chi2). Informational: every correction is fitted
    table
        One row per model, `"base"` first, then the corrections: full-data
        NLL (`nll`), held-out NLL summed over the folds (`heldout_nll`), its
        difference to the base (`delta_nll`) and that difference's standard
        error from the per-fold differences (`delta_nll_se`), effective
        degrees of freedom of the correction (`dof`; the base's is its
        number of parameters), the LRT statistic 2 (NLL_base - NLL) of every
        fitted correction (`lrt`) and its bootstrap p-value (`lrt_p`, NaN where
        the bootstrap didn't run), and for the re-profiled
        correction per mechanistic parameter `p` the ratio of its
        confidence-interval width with the correction to the base's
        (`width_ratio p`) and whether it is identifiable only without the
        correction (`identifiable_only_without p`). A correction whose fit
        failed has NaN entries, and so has `heldout_nll` of a row with a failed
        fold
    best
        Name of the best correction, or `"base"` if none is needed (see the
        module docstring for the rule). A `"base"` doesn't keep you from
        using `correction(name)` / `model(name)` of any correction, e.g. to
        design an experiment that detects it
    noise
        Measurement noise sigma per observable used throughout (for a given
        `fit.Noise`, the RMS of its sigma along the base prediction)
    noise_source
        Where each observable's sigma came from: `"given"`, `"replicates"`,
        `"differences"` (pseudo-residuals of neighbouring points) or
        `"floor"` (1 % of the data's RMS, no estimate possible)

    """

    triggered: pd.Series
    table: pd.DataFrame
    best: str
    noise: pd.Series
    noise_source: pd.Series
    _fits: dict[str, AugmentedFit] = field(repr=False)
    _models: dict[str, DynamicModel] = field(repr=False)
    _base: tuple[DynamicModel, dict[str, float]] = field(repr=False)
    _data: fit.Data = field(repr=False)
    _base_loss: float = field(default=math.nan, repr=False)
    _checks: tuple[ResidualCheck, GoodnessOfFit] | None = field(
        default=None, repr=False
    )
    _profiles: dict[str, ProfileLikelihood] = field(default_factory=dict, repr=False)
    _profiled: str | None = field(default=None, repr=False)
    _settings: _Settings = field(
        default_factory=lambda: _Settings(bounds=None, prior=None), repr=False
    )

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def _fit(self, name: str) -> AugmentedFit:
        if name == "base":
            msg = "The base model has no correction"
            raise ValueError(msg)
        if name not in self._fits:
            msg = f"No fit of correction {name!r}, use one of {sorted(self._fits)}"
            raise KeyError(msg)
        return self._fits[name]

    def correction(self, name: str) -> pd.DataFrame:
        """The learned correction over time.

        Contribution of the block to each of its targets, by data set (first
        index level) and time, see `fit.AugmentedFit.correction`.
        """
        return self._fit(name).correction

    def model(self, name: str) -> tuple[DynamicModel, fit.Fit]:
        """The augmented model with its fitted weights (input of #268 / #269 designs).

        The fit's parameters are the mechanistic values and the weights,
        its loss is the NLL of the data. A `hidden_states=k` correction
        depends on its hidden states. `"base"` gives the base model and its
        fit.
        """
        if name == "base":
            model, pars = self._base
            model = _with_values(model, pars)
            return model, cast(
                "fit.Fit",
                fit.Fit(model=model, best_pars=dict(pars), loss=self._base_loss),
            )
        f = self._fit(name)
        model = deepcopy(f.model)
        return model, cast(
            "fit.Fit", fit.Fit(model=model, best_pars=dict(f.best_pars), loss=f.loss)
        )

    def weights(self, name: str) -> list[str]:
        """Addressable weight names of one correction (`wrt` of correction designs).

        Empty for `"base"`. The hidden states start at the block's `h0`
        (not fitted), so there are no h(0) names.
        """
        if name == "base":
            return []
        if name not in self._models:
            msg = f"Unknown correction {name!r}, use one of {sorted(self._models)}"
            raise KeyError(msg)
        block = self._models[name].get_raw_hidden_states(as_copy=False)[BLOCK]
        return block.weight_names(BLOCK)


def adequacy(
    model: DynamicModel,
    data: fit.Data,
    parameters: Mapping[str, float] | fit.Fit,
    *,
    corrections: CorrectionLibrary,
    noise: NoiseLike | None = None,
    cv: Literal["leave_one_condition_out"] = "leave_one_condition_out",
    n_bootstrap: int = 199,
    seed: int | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
) -> Adequacy:
    """Residual triggers, then corrections ranked by held-out NLL and a bootstrap LRT.

    Is the candidate mechanism adequate for the data at all? Structured
    residuals (whiteness / runs / χ²) are reported; every correction of the
    library is fitted (`fit.augmented_time_course`, weights with Normal(0,
    0.1) priors and the default correction penalty, then jointly with the
    mechanistic parameters). Each is scored by leave-one-condition-out
    cross-validation, its effective degrees of freedom and a parametric
    bootstrap likelihood-ratio test, and the mechanistic parameters are
    re-profiled with one correction present (`best`, or the top-ranked one
    if `best` is `"base"`). See the module docstring for the selection rule.

    The base model is refitted from `parameters` with the fixed noise first
    (Gaussian likelihood), so all comparisons are between optima of the same
    likelihood.

    Cross-validation leaves out one fold at a time: a data set, or all data
    sets continuing from one scenario chain root. The base parameters are
    refitted on the training data and each correction is trained from that
    refit; the held-out fold starts its hidden states at the block's `h0`.
    Condition-specific names (`Condition.local`) of a held-out fold only
    keep their full-data values (a small leak, the same for the base and
    the corrections).

    The bootstrap simulates the refitted base model with Gaussian noise
    (`n_bootstrap` replicates, shared by all corrections), refits the base
    from `parameters` and each correction from its initial weights and the
    replicate's base fit, and compares T = 2 (NLL_base - NLL_corrected) with
    the replicates' max(0, T*); p = (1 + #{T* >= T}) / (B + 1) over the
    replicates that didn't fail. It runs only for corrections passing the
    cross-validation criterion (all, with fewer than three folds).

    The effective degrees of freedom are the trace of the Gauss-Newton hat
    matrix of the penalised fit (weight priors and correction penalty
    included) minus the number of base parameters; Gauss-Newton ignores the
    residuals' curvature, so it underestimates them for misspecified fits.
    The re-profiled intervals keep the weight priors and the correction
    penalty, so their threshold is approximate.

    Parameters
    ----------
    model
        The mechanistic model
    data
        Time courses (or `fit.Condition`s with time courses) it was fitted to
    parameters
        Its fitted values (start of the base refit), condition-specific
        names included
    corrections
        Correction library to test
    noise
        Measurement noise sigma, or a `fit.Noise`. By default estimated
        from the data (`fit.estimate_sigma`: replicates, else
        pseudo-residuals of neighbouring points; pooled over data sets) and
        then fixed. A condition's own noise takes precedence
    cv
        Cross-validation scheme
    n_bootstrap
        Parametric bootstrap replicates of the LRT, 0 to skip it
    seed
        Seed of the blocks' initial weights and the bootstrap
    bounds
        Bounds of the fitted values, for every fit and profile
    prior
        Priors of the mechanistic parameters, for every fit and profile

    """
    if cv != "leave_one_condition_out":
        msg = f"Unknown cross-validation scheme {cv!r}"
        raise ValueError(msg)
    if n_bootstrap < 0:
        msg = f"n_bootstrap can't be negative, got {n_bootstrap}"
        raise ValueError(msg)
    names = corrections.names()
    if not names:
        msg = "The correction library is empty"
        raise ValueError(msg)
    if "base" in names:
        msg = "'base' is reserved for the base model"
        raise ValueError(msg)
    start = start_values(parameters)
    block_seq, boot_seq = np.random.SeedSequence(seed).spawn(2)
    block_seed = int(np.random.default_rng(block_seq).integers(2**31))
    conditions = _time_courses(data)
    noisy, sources = _with_noise(conditions, noise)
    settings = _Settings(bounds=bounds, prior=prior)

    base_pars, base_loss = _fit_base(model, noisy, start, settings)
    base_pred = _predict(model, noisy, base_pars)
    residuals, gof_check = _triggers(noisy, base_pred, len(start))
    triggered = pd.Series(
        {
            "whiteness": bool(
                (residuals.table["ljung_box_p"] < residuals.threshold).any()
            ),
            "runs": bool((residuals.table["runs_p"] < residuals.threshold).any()),
            "chi2": not gof_check.passed(_SIGNIFICANCE),
        },
        dtype=bool,
    )

    models = {
        n: _augmented_model(model, n, corrections, seed=block_seed) for n in names
    }
    fits: dict[str, AugmentedFit] = {}
    for n in names:
        try:
            fits[n] = _augment(models[n], noisy, base_pars, settings)
        except Exception as e:  # noqa: BLE001
            warnings.warn(
                f"Fitting correction {n!r} failed: {e}", RuntimeWarning, stacklevel=2
            )

    table = pd.DataFrame(index=pd.Index(["base", *names], name="model"))
    table["nll"] = pd.Series({"base": base_loss} | {n: f.loss for n, f in fits.items()})

    # cross-validation
    groups = _h0_groups(noisy)
    n_folds = len(set(groups.values()))
    cv_used = n_folds >= _MIN_CV_FOLDS
    if n_folds < _MIN_CV_FOLDS:
        warnings.warn(
            f"{n_folds} cross-validation fold(s) (data sets / scenario chain roots): "
            f"the held-out NLL isn't used for the selection (needs {_MIN_CV_FOLDS})",
            RuntimeWarning,
            stacklevel=2,
        )
    folds = _cv_folds(model, noisy, base_pars, settings, groups) if n_folds > 1 else {}
    base_cv = _loco_cv(model, folds, base_pars)
    held = {"base": base_cv} | {
        n: _loco_cv(models[n], folds, f.best_pars, settings=settings)
        for n, f in fits.items()
    }
    for n, scores in held.items():
        # a failed fold leaves the sum incomparable to the other rows'
        table.loc[n, "heldout_nll"] = (
            float(scores.sum())
            if len(scores) and bool(np.isfinite(scores.to_numpy()).all())
            else math.nan
        )
        diff = (scores - base_cv).dropna()
        table.loc[n, "delta_nll"] = float(diff.sum()) if len(diff) else math.nan
        table.loc[n, "delta_nll_se"] = (
            math.sqrt(len(diff)) * float(np.std(diff.to_numpy(), ddof=1))
            if len(diff) > 1 and n != "base"
            else math.nan
        )
    # every fold has to count (a failed one leaves `heldout_nll` NaN)
    cv_ok = {
        n: bool(table.loc[n, "delta_nll"] < -table.loc[n, "delta_nll_se"])
        and math.isfinite(table.loc[n, "heldout_nll"])
        for n in fits
    }

    # bootstrap LRT
    lrt_used = n_bootstrap > 0
    tested = [n for n in fits if cv_ok[n] or not cv_used] if lrt_used else []
    if not lrt_used:
        warnings.warn(
            "n_bootstrap=0: no likelihood-ratio test, it isn't used for the selection",
            RuntimeWarning,
            stacklevel=2,
        )
    observed = {n: 2 * (base_loss - fits[n].loss) for n in fits}
    table["lrt"] = pd.Series(observed, dtype=float)
    p_values = (
        _bootstrap_lrt(
            model,
            noisy,
            prediction=base_pred,
            start=start,
            augmented={n: models[n] for n in tested},
            observed={n: observed[n] for n in tested},
            n_bootstrap=n_bootstrap,
            rng=np.random.default_rng(boot_seq),
            settings=settings,
        )
        if tested
        else {}
    )
    table["lrt_p"] = pd.Series(p_values, dtype=float)

    # effective degrees of freedom
    table.loc["base", "dof"] = float(len(start))
    for n, f in fits.items():
        table.loc[n, "dof"] = _effective_dof(f, noisy, len(start))

    best = _select(table.loc[list(fits)], cv_ok, cv_used=cv_used, lrt_used=lrt_used)

    # re-profiling of one correction
    profiled = best if best != "base" else _top_ranked(table.loc[list(fits)], cv_used)
    profiles: dict[str, ProfileLikelihood] = {}
    if profiled is not None:
        try:
            profiles = _reprofile(
                model,
                fits[profiled],
                noisy,
                base=base_pars,
                names=list(start),
                settings=settings,
            )
        except Exception as e:  # noqa: BLE001
            warnings.warn(
                f"Re-profiling with correction {profiled!r} failed: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
    table = _profile_columns(table, profiles, profiled, list(start))

    return Adequacy(
        triggered=triggered,
        table=table,
        best=best,
        noise=_reported_noise(noisy, base_pred),
        noise_source=sources,
        _fits=fits,
        _models=models,
        _base=(model, base_pars),
        _data=dict(noisy),
        _base_loss=base_loss,
        _checks=(residuals, gof_check),
        _profiles=profiles,
        _profiled=profiled,
        _settings=settings,
    )


###############################################################################
# Settings, noise and data
###############################################################################


@dataclass(frozen=True)
class _Settings:
    """Bounds and priors shared by every fit and profile."""

    bounds: Bounds | None
    prior: Mapping[str, Prior] | None

    def restricted(self, names: Sequence[str]) -> _Settings:
        """Settings of a subset of the fitted names."""
        keep = set(names)
        return _Settings(
            bounds=None
            if self.bounds is None
            else {k: v for k, v in self.bounds.items() if k in keep},
            prior=None
            if self.prior is None
            else {k: v for k, v in self.prior.items() if k in keep},
        )


def _time_courses(data: fit.Data) -> dict[str, fit.Condition]:
    """The data as named time-course conditions (raises for steady-state data)."""
    conditions = as_conditions(data)
    if steady := sorted(
        k for k, c in conditions.items() if not isinstance(c.data, pd.DataFrame)
    ):
        msg = (
            f"The adequacy check needs time courses, data sets {steady} are steady "
            "states"
        )
        raise TypeError(msg)
    return conditions


def _frame(condition: fit.Condition) -> pd.DataFrame:
    return cast(pd.DataFrame, condition.data)


def _with_noise(
    conditions: dict[str, fit.Condition], noise: NoiseLike | None
) -> tuple[dict[str, fit.Condition], pd.Series]:
    """Every condition with its noise, and the source of each observable's sigma.

    A condition's own noise wins, then `noise`, else sigma is estimated per
    observable from all data sets without a noise: from replicates if any
    of them has replicates of it (pooled variance, weighted by points),
    else from pseudo-residuals of neighbouring points (pooled likewise),
    else 1 % of its RMS.
    """
    given = noise if noise is None else as_noise(noise)
    columns = list(
        dict.fromkeys(c for cond in conditions.values() for c in _frame(cond))
    )
    sources = dict.fromkeys(columns, "given")
    estimated = [k for k, c in conditions.items() if c.noise is None and given is None]
    sigma: dict[str, float] = {}
    if estimated:
        frames = [_frame(conditions[k]) for k in estimated]
        for col in dict.fromkeys(c for df in frames for c in df):
            sigma[col], sources[col] = _pooled_sigma(
                [cast(pd.Series, df[col]) for df in frames if col in df]
            )
        points = {
            col: sum(
                int(np.count_nonzero(~np.isnan(df[col].to_numpy(dtype=float))))
                for df in frames
                if col in df
            )
            for col in sigma
        }
        if floored := sorted(c for c in sigma if sources[c] == "floor"):
            warnings.warn(
                f"No noise estimate for {floored} (fewer than three time points or "
                f"smooth data): sigma is {_SIGMA_FLOOR:.0%} of their RMS; pass `noise`",
                RuntimeWarning,
                stacklevel=3,
            )
        if few := sorted(c for c, n in points.items() if n < _MIN_POINTS):
            warnings.warn(
                f"Fewer than {_MIN_POINTS} data points of {few}: their estimated "
                "sigma is unreliable; pass `noise`",
                RuntimeWarning,
                stacklevel=3,
            )
    out = {}
    for k, c in conditions.items():
        if c.noise is not None:
            out[k] = replace(c, noise=as_noise(c.noise))
        elif given is not None:
            out[k] = replace(c, noise=given)
        else:
            cols = list(_frame(c).columns)
            out[k] = replace(
                c, noise=Noise(absolute=pd.Series({col: sigma[col] for col in cols}))
            )
    return out, pd.Series(sources, dtype=object)


def _pooled_sigma(columns: list[pd.Series]) -> tuple[float, str]:
    """Pooled sigma of one observable over data sets and its source.

    Variances are weighted by their degrees of freedom: Σ (count - 1) over the
    replicated time points, or the number of pseudo-residuals.
    """
    for source, estimate, dof in (
        ("replicates", _replicate_sigma, _replicate_dof),
        ("differences", _difference_sigma, _difference_dof),
    ):
        found = [(estimate(c), dof(c)) for c in columns]
        if pooled := [(s, n) for s, n in found if s is not None and n > 0]:
            n_total = sum(n for _, n in pooled)
            return math.sqrt(sum(n * s * s for s, n in pooled) / n_total), source
    values = np.concatenate([c.dropna().to_numpy(dtype=float) for c in columns])
    rms = math.sqrt(float(np.mean(np.square(values)))) if values.size else 0.0
    return (_SIGMA_FLOOR * rms if rms > 0 else 1.0), "floor"


def _replicate_dof(column: pd.Series) -> int:
    """Degrees of freedom of the replicate estimate, Σ (count - 1)."""
    counts = column.dropna().groupby(level=0).count().to_numpy()
    return int(np.sum(np.clip(counts - 1, 0, None)))


def _difference_dof(column: pd.Series) -> int:
    """Number of pseudo-residuals of the difference estimate (see `_difference_sigma`)."""
    n = int(column.dropna().index.nunique())
    return max(n - 4, 0) if n >= 5 else max(n - 2, 0)  # noqa: PLR2004


def _reported_noise(
    conditions: Mapping[str, fit.Condition], prediction: Mapping[str, pd.DataFrame]
) -> pd.Series:
    """RMS of sigma along the prediction per observable, over the data sets."""
    squares: dict[str, list[float]] = {}
    for k, c in conditions.items():
        df = _frame(c)
        sig = cast(pd.DataFrame, cast(Noise, c.noise).sigma(prediction[k]))
        for col in df.columns:
            vals = sig[col].to_numpy(dtype=float)[df[col].notna().to_numpy()]
            squares.setdefault(col, []).extend(np.square(vals).tolist())
    return pd.Series(
        {
            k: math.sqrt(float(np.mean(v))) if v else math.nan
            for k, v in squares.items()
        },
        dtype=float,
    )


###############################################################################
# Base fit, predictions and triggers
###############################################################################


def _fit_base(
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    start: dict[str, float],
    settings: _Settings,
) -> tuple[dict[str, float], float]:
    """Maximum-likelihood refit of the base model from `start`: values and NLL."""
    problem = setup_problem(
        model,
        dict(conditions),
        start,
        loss_fn=None,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=None,
        bounds=settings.bounds,
        prior=settings.prior,
        penalty=None,
        transform=None,
        postprocess_fn=None,
        standard_scale=False,
    )
    if (res := problem.fit_result(deepcopy(problem.model), {}, start)) is None:
        msg = "Fitting the base model failed"
        raise ValueError(msg)
    return res.parameters, res.loss


def _with_values(model: DynamicModel, values: Mapping[str, float]) -> DynamicModel:
    """A copy of the model with the values of its parameters, weights and initial values."""
    out = deepcopy(model)
    states = set(out.get_variable_names())
    names = set(out.get_addressable_names())
    out.update_addressable(
        {k: v for k, v in values.items() if k in names and k not in states}
    )
    out.update_variables({k: v for k, v in values.items() if k in states})
    return out


def _predict(
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    values: Mapping[str, float],
) -> dict[str, pd.DataFrame]:
    """Simulated data columns of every data set with `values`."""
    fitted = _with_values(model, values)
    states = set(fitted.get_variable_names())
    out = {}
    for k, c in conditions.items():
        df = _frame(c)
        part = _condition_model(fitted, c, values)
        # fitted initial values override the condition's
        part.update_variables({s: v for s, v in values.items() if s in states})
        sim = _run(part, c, c.protocol, None, None)
        combined = predicted(sim, df.columns)
        pred = combined.reindex(np.asarray(df.index, dtype=float)).loc[
            :, list(df.columns)
        ]
        pred.index = df.index
        out[k] = pred
    return out


def _nll(
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    values: Mapping[str, float],
) -> float:
    """Gaussian NLL of the data sets with `values`."""
    pred = _predict(model, conditions, values)
    return float(
        sum(
            GaussianNll(cast(Noise, c.noise))(pred[k], _frame(c))
            for k, c in conditions.items()
        )
    )


def _triggers(
    conditions: Mapping[str, fit.Condition],
    prediction: Mapping[str, pd.DataFrame],
    n_parameters: int,
) -> tuple[ResidualCheck, GoodnessOfFit]:
    """Whiteness / runs check and χ² test of the base fit's residuals."""
    residuals = _standardised_residuals(conditions, prediction)
    return (
        fit.check_residuals(residuals, _SIGNIFICANCE),
        fit.chi2_test(residuals, n_parameters=n_parameters),
    )


def _standardised_residuals(
    conditions: Mapping[str, fit.Condition],
    prediction: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Residuals / sigma per condition, (prediction - data) / sigma(prediction)."""
    return {
        k: cast(
            pd.DataFrame,
            cast(Noise, c.noise).standardised_residuals(prediction[k], _frame(c)),
        )
        for k, c in conditions.items()
    }


###############################################################################
# Corrections
###############################################################################


def _augmented_model(
    model: DynamicModel, name: str, corrections: CorrectionLibrary, *, seed: int
) -> DynamicModel:
    """The model with one correction of the library added as block `adequacy`."""
    n_hidden, targets, mechanism = corrections._spec(name)  # noqa: SLF001
    augmented = deepcopy(model)
    if targets is None:
        hidden = {
            h
            for b, block in augmented.get_raw_hidden_states(as_copy=False).items()
            for h in block.state_names(b)
        }
        targets = [v for v in augmented.get_variable_names() if v not in hidden]
    augmented.add_hidden_states(
        BLOCK,
        n_hidden=n_hidden,
        targets=targets,
        mechanism=cast(Any, mechanism),
        layers=_LAYERS,
        seed=seed,
    )
    return augmented


def _augment(
    augmented: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    start: dict[str, float],
    settings: _Settings,
) -> AugmentedFit:
    """Fit of the base model plus one correction (noise from the conditions)."""
    return fit.augmented_time_course(
        augmented,
        data=dict(conditions),
        p0=start,
        blocks=[BLOCK],
        weight_prior_scale=_WEIGHT_PRIOR_SCALE,
        correction_penalty=_CORRECTION_PENALTY,
        bounds=settings.bounds,
        prior=settings.prior,
    ).unwrap_or_err()


###############################################################################
# Cross-validation
###############################################################################


def _estimable(
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    values: Mapping[str, float],
) -> dict[str, float]:
    """Values of `values` the conditions can estimate (model names, their local names)."""
    names = set(model.get_parameter_names()) | set(model.get_variable_names())
    local = {v for c in conditions.values() for v in (c.local or {}).values()}
    return {k: v for k, v in values.items() if k in names or k in local}


@dataclass(frozen=True)
class _Fold:
    """Training and held-out data sets of one fold with the training base refit."""

    training: dict[str, fit.Condition]
    held_out: dict[str, fit.Condition]
    base: dict[str, float] | None


def _cv_folds(
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    start: dict[str, float],
    settings: _Settings,
    groups: Mapping[str, str],
) -> dict[str, _Fold]:
    """One fold per h(0) group, with the base refitted on its training data."""
    out = {}
    for group in dict.fromkeys(groups.values()):
        training = {k: c for k, c in conditions.items() if groups[k] != group}
        held_out = {k: c for k, c in conditions.items() if groups[k] == group}
        p0 = _estimable(model, training, start)
        try:
            base, _ = _fit_base(model, training, p0, settings.restricted(list(p0)))
        except Exception as e:  # noqa: BLE001
            warnings.warn(
                f"Refitting the base model without fold {group!r} failed: {e}",
                RuntimeWarning,
                stacklevel=3,
            )
            base = None
        out[group] = _Fold(training=training, held_out=held_out, base=base)
    return out


def _loco_cv(
    model: DynamicModel,
    folds: Mapping[str, _Fold],
    full: Mapping[str, float],
    *,
    settings: _Settings | None = None,
) -> pd.Series:
    """Held-out negative log-likelihood of every fold (NaN where a fit failed).

    Without `settings`, `model` is the base model and the training fit is the
    fold's base refit; with them, `model` is an augmented model with its
    initial weights, trained from that refit. Values the training data can't estimate (local names of
    held-out data sets) keep their full-data values `full`.
    """
    out: dict[str, float] = {}
    for group, fold in folds.items():
        if fold.base is None:
            out[group] = math.nan
            continue
        try:
            if settings is None:
                trained_model, trained = model, fold.base
            else:
                # the trained model carries the block scales set from the
                # training data's mechanistic trajectory
                res = _augment(
                    model,
                    fold.training,
                    fold.base,
                    settings.restricted(list(fold.base)),
                )
                trained_model, trained = res.model, res.best_pars
            out[group] = _nll(trained_model, fold.held_out, dict(full) | trained)
        except Exception as e:  # noqa: BLE001
            warnings.warn(
                f"Cross-validation fold {group!r} failed: {e}",
                RuntimeWarning,
                stacklevel=3,
            )
            out[group] = math.nan
    return pd.Series(out, dtype=float)


###############################################################################
# Bootstrap likelihood-ratio test
###############################################################################


def _replicate(
    data: dict[str, pd.DataFrame],
    *,
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    start: dict[str, float],
    augmented: Mapping[str, DynamicModel],
    settings: _Settings,
) -> dict[str, float] | None:
    """max(0, T*) per correction of one replicate (NaN failed), None if the base failed."""
    replicate = {k: replace(c, data=data[k]) for k, c in conditions.items()}
    try:
        base, base_loss = _fit_base(model, replicate, start, settings)
    except Exception:  # noqa: BLE001
        return None
    out = {}
    for name, m in augmented.items():
        try:
            corrected = _augment(m, replicate, base, settings)
            out[name] = max(0.0, 2 * (base_loss - corrected.loss))
        except Exception:  # noqa: BLE001
            out[name] = math.nan
    return out


def _bootstrap_lrt(
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    *,
    prediction: Mapping[str, pd.DataFrame],
    start: dict[str, float],
    augmented: Mapping[str, DynamicModel],
    observed: Mapping[str, float],
    n_bootstrap: int,
    rng: np.random.Generator,
    settings: _Settings,
) -> dict[str, float]:
    """Parametric bootstrap p-values of the LRT base vs each correction.

    The replicates (refitted base + Gaussian noise, missing where the data
    is) and their base refits are shared by all corrections.
    """
    replicates = []
    for _ in range(n_bootstrap):
        rep = {}
        for k, c in conditions.items():
            df = _frame(c)
            pred = prediction[k]
            sigma = cast(pd.DataFrame, cast(Noise, c.noise).sigma(pred))
            noisy = pred + sigma * rng.standard_normal(pred.shape)
            rep[k] = noisy.where(df.notna())
        replicates.append(rep)
    results = parallelise(
        partial(
            _replicate,
            model=model,
            conditions=conditions,
            start=start,
            augmented=augmented,
            settings=settings,
        ),
        list(enumerate(replicates)),
        disable_tqdm=True,
    )
    stats = [r for _, r in results if r is not None]
    out = {}
    for name, t in observed.items():
        t_star = np.array([s[name] for s in stats], dtype=float)
        valid = t_star[np.isfinite(t_star)]
        if (failed := n_bootstrap - valid.size) > _MAX_FAILED * n_bootstrap:
            warnings.warn(
                f"{failed} of {n_bootstrap} bootstrap replicates of {name!r} failed",
                RuntimeWarning,
                stacklevel=3,
            )
        out[name] = (
            float((1 + np.sum(valid >= t)) / (valid.size + 1))
            if valid.size
            else math.nan
        )
    return out


###############################################################################
# Effective degrees of freedom
###############################################################################


def _penalised(
    conditions: Mapping[str, fit.Condition], scales: Mapping[str, float]
) -> tuple[dict[str, fit.Condition], dict[str, fit.Condition]]:
    """The data with the correction penalty's pseudo observations, and those alone.

    As in `fit.augmented_time_course` (`penalty_observations`).
    """
    merged, pseudo = {}, {}
    for k, c in conditions.items():
        df = _frame(c)
        observed, noise = penalty_observations(
            df, cast(Noise, c.noise), scales, _CORRECTION_PENALTY
        )
        merged[k] = replace(c, data=observed, noise=noise)
        pseudo[k] = replace(
            c,
            data=observed.loc[:, list(scales)],
            noise=pd.Series(
                {t: s / math.sqrt(2 * _CORRECTION_PENALTY) for t, s in scales.items()},
                dtype=float,
            ),
        )
    return merged, pseudo


def _jacobian(
    model: DynamicModel,
    conditions: Mapping[str, fit.Condition],
    values: dict[str, float],
) -> np.ndarray:
    """Jacobian of the standardised residuals (NLL = Σ r² / 2) w.r.t. `values`."""
    problem = setup_problem(
        model,
        dict(conditions),
        values,
        loss_fn=None,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=None,
        bounds=None,
        prior=None,
        penalty=None,
        transform=None,
        postprocess_fn=None,
        standard_scale=False,
    )
    jac, factor = problem.loss_jacobian(values)
    if factor is None:
        msg = "The noise has no residual vector (purely relative noise)"
        raise TypeError(msg)
    return np.sqrt(factor) * np.asarray(jac, dtype=float)


def _effective_dof(
    augmented: AugmentedFit,
    conditions: Mapping[str, fit.Condition],
    n_base: int,
) -> float:
    """Effective degrees of freedom of the correction (trace of the hat matrix).

    tr(J (JᵀJ + JₚᵀJₚ + Λ)⁻¹ Jᵀ) over all fitted values, J the Jacobian of
    the standardised data residuals, Jₚ of the correction penalty's pseudo
    observations and Λ the weight priors' curvature 1/s², minus the number
    of base parameters. NaN if the Jacobian can't be computed.
    """
    weights = augmented.model.get_raw_hidden_states(as_copy=False)[BLOCK].weight_names(
        BLOCK
    )
    values = dict(augmented.best_pars)
    try:
        _, pseudo = _penalised(conditions, augmented.scales)
        j_data = _jacobian(augmented.model, conditions, values)
        j_pen = _jacobian(augmented.model, pseudo, values)
    except Exception as e:  # noqa: BLE001
        warnings.warn(
            f"Effective degrees of freedom failed: {e}", RuntimeWarning, stacklevel=3
        )
        return math.nan
    curvature = np.array(
        [1 / _WEIGHT_PRIOR_SCALE**2 if k in weights else 0.0 for k in values]
    )
    gram = j_data.T @ j_data
    a = gram + j_pen.T @ j_pen + np.diag(curvature)
    total = float(np.trace(np.linalg.pinv(a, hermitian=True) @ gram))
    return total - n_base


###############################################################################
# Selection
###############################################################################


def _select(
    table: pd.DataFrame,
    cv_ok: Mapping[str, bool],
    *,
    cv_used: bool,
    lrt_used: bool,
) -> str:
    """Best correction by the rule of the module docstring, or `"base"`."""
    if not (cv_used or lrt_used):
        warnings.warn(
            "Neither cross-validation (fewer than three folds) nor the bootstrap "
            "(n_bootstrap=0) can select a correction: best is 'base'",
            RuntimeWarning,
            stacklevel=3,
        )
        return "base"
    candidates = [
        n
        for n in table.index
        if (cv_ok[n] or not cv_used)
        and (not lrt_used or bool(table.loc[n, "lrt_p"] < _SIGNIFICANCE))
    ]
    if not candidates:
        return "base"
    rows = table.loc[candidates]
    if cv_used:
        lowest = cast(str, rows["heldout_nll"].idxmin())
        tolerance = float(rows.loc[lowest, "delta_nll_se"])
        rows = rows.loc[
            rows["heldout_nll"] <= rows.loc[lowest, "heldout_nll"] + tolerance
        ]
        order = ["dof", "heldout_nll"]
    else:
        order = ["dof", "lrt_p"]
    return cast(str, rows.sort_values(order, na_position="last").index[0])


def _top_ranked(table: pd.DataFrame, cv_used: bool) -> str | None:  # noqa: FBT001
    """Top-ranked correction: lowest held-out NLL, else lowest LRT p, else NLL."""
    for column in ("heldout_nll", "lrt_p", "nll") if cv_used else ("lrt_p", "nll"):
        values = table[column].dropna()
        if len(values):
            return cast(str, values.idxmin())
    return None


###############################################################################
# Re-profiling
###############################################################################


def _reprofile(
    model: DynamicModel,
    augmented: AugmentedFit,
    conditions: Mapping[str, fit.Condition],
    *,
    base: dict[str, float],
    names: list[str],
    settings: _Settings,
) -> dict[str, ProfileLikelihood]:
    """Profiles of the mechanistic parameters without (`base`) and with the correction.

    The weights are re-optimised at every profile step, under their priors
    and the correction penalty (as pseudo observations), as in the fit.
    """
    from mxlpy.identify import profile_likelihood  # noqa: PLC0415

    weights = augmented.model.get_raw_hidden_states(as_copy=False)[BLOCK].weight_names(
        BLOCK
    )
    merged, _ = _penalised(conditions, augmented.scales)
    prior = dict(settings.prior or {}) | {
        w: Normal(0.0, _WEIGHT_PRIOR_SCALE) for w in weights
    }
    return {
        "base": profile_likelihood(
            model,
            dict(conditions),
            base,
            names=names,
            bounds=settings.bounds,
            prior=settings.prior,
        ),
        "corrected": profile_likelihood(
            augmented.model,
            merged,
            augmented.best_pars,
            names=names,
            bounds=settings.bounds,
            prior=prior,
        ),
    }


def _profile_columns(
    table: pd.DataFrame,
    profiles: Mapping[str, ProfileLikelihood],
    profiled: str | None,
    names: list[str],
) -> pd.DataFrame:
    """Width ratios and lost identifiability of the re-profiled correction."""
    table = table.copy()
    for p in names:
        table[f"width_ratio {p}"] = math.nan
        table[f"identifiable_only_without {p}"] = pd.Series(
            pd.NA, index=table.index, dtype="boolean"
        )
    if profiled is None or not profiles:
        return table
    base, corrected = profiles["base"].ci, profiles["corrected"].ci
    for p in names:
        b_lo, b_hi = float(base.loc[p, "lower"]), float(base.loc[p, "upper"])
        c_lo, c_hi = float(corrected.loc[p, "lower"]), float(corrected.loc[p, "upper"])
        b_width, c_width = b_hi - b_lo, c_hi - c_lo
        table.loc[profiled, f"width_ratio {p}"] = (
            c_width / b_width if b_width > 0 else math.nan
        )
        closed = math.isfinite(b_lo) and math.isfinite(b_hi)
        table.loc[profiled, f"identifiable_only_without {p}"] = closed and not (
            math.isfinite(c_lo) and math.isfinite(c_hi)
        )
    return table
