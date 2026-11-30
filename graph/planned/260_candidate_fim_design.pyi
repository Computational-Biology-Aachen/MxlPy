"""Candidate experiments + local FIM design criteria (phase 1 of the OED suite).

Module: mxlpy.design
Issue: 260
Title: oed_candidate_fim_design
Blocked-by: 257, 258

Grill 2026-11-30: shared `fit.Setting` base for `Condition` / `Candidate`; two-level
criteria (general `DesignCriterion.score(info, allocation)`, FIM criteria are thin
`(F) -> float` wrappers); one result type `Design` (`next_experiment` = `batch(k=1)`
without exchange); parameter-sample axis in `information` from the start; automatic
sample selection under a budget; designs default to `variance_term=True` with public
data-free `Noise.d_sigma` / `fisher_weights`; `prior_information=` FisherInformation or labelled
matrix + `ridge=`; greedy + Fedorov exchange, brute force for tiny spaces.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mxlpy import fit, identify, select
from mxlpy.distributions import Prior
from mxlpy.fit import McmcResult, NoiseLike
from mxlpy.fit.abstract import Transform
from mxlpy.types import AnyModel, Array

class Posterior(Protocol):
    """Weighted parameter samples (MCMC, SMC, sigma points); `parameters=` of designs.

    Module: mxlpy.fit
    Provides: posterior_samples
    """

    def samples(self) -> pd.DataFrame: ...
    def weights(self) -> pd.Series: ...

class McmcResult(Posterior):
    """Gains the `Posterior` protocol."""

    def weights(self) -> pd.Series:
        """Equal weights, one per sample."""

class Setting:
    """Experimental condition without data; base of `fit.Condition` and `design.Candidate`.

    Module: mxlpy.fit
    Provides: multi_condition_fit
    """

    y0: dict[str, float] | None
    protocol: pd.DataFrame | None
    parameters: dict[str, float] | None
    local: dict[str, str] | None
    noise: NoiseLike | None

class Condition(Setting):
    """Gains `Setting` as its base (data + setting).

    Module: mxlpy.fit
    """

class Noise:
    """Data-free noise weights on predictions.

    Module: mxlpy.fit
    """

    def d_sigma(self, prediction: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
        """dσ/dy evaluated on a prediction (no data needed).

        Provides: data_free_noise_weights
        """

    def fisher_weights(
        self, prediction: pd.Series | pd.DataFrame, *, variance_term: bool = True
    ) -> pd.Series | pd.DataFrame:
        """Per-entry weights of the Gaussian FIM, incl. the exact variance term.

        Calls: fit.losses._BoundNoise.fisher_weights
        Provides: data_free_noise_weights
        """

class Candidate(Setting):
    """A candidate experiment: a condition without data plus observables, times and costs.

    Provides: candidate_experiments
    """

    name: str
    observables: list[str]
    times: Array
    setup_cost: float
    sample_cost: float
    replicates: int
    min_spacing: float | None

    def to_condition(self, data: pd.DataFrame) -> fit.Condition:
        """The measured candidate as a `fit.Condition` (update step of the loop)."""

class CandidateInformation:
    """Lazy, memoised predictions / Jacobian rows per (model, parameter sample, candidate).

    Accessors compute on first use; `batch` prefetches the union of the criteria's
    `requires` in parallel (a hint: missing parts are computed lazily, never wrong).
    Several models (a mapping of (model, fit) or a `select.Selection`) add the model
    axis used by discrimination criteria; `model_weights` defaults to Akaike weights.

    Calls: parallel.parallelise
    """

    candidates: list[Candidate]
    models: list[str]
    model_weights: pd.Series
    sample_weights: pd.Series
    noise: NoiseLike

    def parameters(self, model_name: str | None = None) -> pd.DataFrame:
        """Parameter samples (rows) of one model."""

    def predictions(
        self, model_name: str | None = None, sample: int | None = None
    ) -> pd.DataFrame:
        """Predicted observables per (candidate, time, observable)."""

    def jacobian(
        self,
        model_name: str | None = None,
        sample: int | None = None,
        wrt: list[str] | None = None,
    ) -> pd.DataFrame:
        """Noise-weighted prediction Jacobian rows w.r.t. `wrt` (default: the design's `wrt`)."""

    def fisher(
        self, allocation: Allocation, sample: int = 0, model_name: str | None = None
    ) -> pd.DataFrame:
        """FIM of an allocation at one parameter sample (of one model if several)."""

    def prefetch(self, requires: frozenset[str]) -> None:
        """Compute `"predictions"` / `"jacobian"` for every model and sample in parallel."""

class Allocation:
    """Chosen candidates and, per candidate, the selected (time, observable) samples."""

    samples: dict[str, pd.DataFrame]
    cost: float

class DesignCriterion(Protocol):
    """Scores an allocation; used by every selection routine (local, robust, Bayesian).

    Provides: design_criterion
    """

    requires: frozenset[Literal["predictions", "jacobian"]]
    uses_samples: bool
    """False for local criteria: `batch` raises with >1 sample per model (wrap in `Expected`)."""

    def score(self, info: CandidateInformation, allocation: Allocation) -> float: ...

class StochasticCriterion(DesignCriterion):
    """Monte Carlo criterion with common random numbers and a standard error.

    The same draws (`seed`) are used for every candidate; the standard error is
    the `se` column of `Design.table`.
    """

    seed: int | None

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]: ...

class FimCriterion(DesignCriterion):
    """Criterion that is a function of the (prior + candidate) Fisher information.

    With `target`, it acts on the prediction covariance C F⁻¹ Cᵀ of the target
    predictions instead of F⁻¹ (goal-oriented design).

    Calls: fit._problem._Problem.prediction_jacobian
    """

    target: identify.Prediction | Sequence[identify.Prediction] | None

    def __call__(self, fim: Array) -> float: ...
    def score(self, info: CandidateInformation, allocation: Allocation) -> float: ...

class DOptimal(FimCriterion):
    """log det (F + τI) via Cholesky (Ds-optimal with `target`).

    With prior information P it reports ½[log det(F + P) − log det P] in nats: the
    Laplace EIG, comparable with `Eig` (Bayesian D-optimality).
    """

    ridge: float

class AOptimal(FimCriterion):
    """-tr F⁻¹; with one `target` c-optimal, with several V-optimal."""

class EOptimal(FimCriterion):
    """Smallest eigenvalue of F."""

class ModifiedE(FimCriterion):
    """-cond F."""

class Design:
    """Result of `next_experiment` / `batch` (one type for both)."""

    criterion: DesignCriterion
    best: Candidate
    candidates: list[Candidate]
    allocation: Allocation
    table: pd.DataFrame
    history: pd.DataFrame | None
    """Criterion per iteration and start (continuous `optimise`), else None."""

def information(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | select.Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    variance_term: bool = True,
    runner: Any | None = None,
    transform: Transform | None = None,
) -> CandidateInformation:
    """Information rows of all candidates (and parameter samples), no data required.

    `wrt` defaults to the estimated parameters; any addressable name (e.g. the
    correction weights of an augmented model) is allowed.

    Calls: fit._problem._Problem.prediction_jacobian, parallel.parallelise
    Requires: prediction_jacobian, data_free_noise_weights, parallel_map, model_weights
    Provides: data_free_prediction_rows, weight_sensitivities
    """

def batch(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | select.Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    k: int,
    criterion: DesignCriterion,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    prior_information: identify.FisherInformation
    | pd.DataFrame
    | Mapping[str, Prior]
    | None = None,
    ridge: float = 0.0,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
    prefilter: tuple[DesignCriterion, int] | None = None,
    select_samples: bool = True,
    exchange: bool = True,
    runner: Any | None = None,
) -> Design:
    """Batch of k experiments: greedy by gain per cost + Fedorov exchange (brute force if tiny).

    `prefilter=(cheap, n)` keeps the n best candidates by `cheap` before scoring
    with an expensive `criterion` (profile criteria, `Eig`).
    `scheduled` experiments (committed, not yet measured) add their information at
    zero cost and are never exchanged; `Design.table` marks them.

    Calls: information, DesignCriterion.score
    Requires: fisher_information, prior_precision
    Provides: design_selection
    """

def next_experiment(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | select.Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    criterion: DesignCriterion,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    prior_information: identify.FisherInformation
    | pd.DataFrame
    | Mapping[str, Prior]
    | None = None,
    ridge: float = 0.0,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
    prefilter: tuple[DesignCriterion, int] | None = None,
    select_samples: bool = True,
    runner: Any | None = None,
) -> Design:
    """The single best next experiment (`batch(k=1)` without exchange).

    Calls: batch
    Provides: design_selection
    """

def design_scores(design: Design) -> tuple[Figure, Axes]:
    """Criterion value, gain and cost per candidate.

    Module: mxlpy.plot
    """
