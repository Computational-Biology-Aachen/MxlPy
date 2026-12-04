# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Frequentist model-discrimination designs (#261)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mxlpy._planned import planned, todo
from mxlpy.design._select import batch
from mxlpy.fit._problem import Constraint, Prediction, setup_problem

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from mxlpy import fit
    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import DesignCriterion, Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.design._select import Design
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.select import Selection
    from mxlpy.types import AnyModel, Array

__all__ = [
    "BoxHill",
    "BuzziFerraris",
    "DiscriminationCriterion",
    "HunterReiner",
    "KullbackLeibler",
    "RobustMaxMin",
    "discriminate",
]


@planned(261)
@dataclass(kw_only=True)
class DiscriminationCriterion:
    """Scores how well an allocation separates rival models (weighted by model weights).

    Needs the model axis of `CandidateInformation` (several models); the
    pairwise terms are weighted by `info.model_weights`.
    """

    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions", "jacobian"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def pair(
        self,
        info: CandidateInformation,
        allocation: Allocation,
        a: str,
        b: str,
    ) -> float:
        """Separation of models `a` and `b` by the allocation."""
        todo(261, info, allocation, a, b)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Model-weighted sum of the pairwise separations."""
        w = info.model_weights
        terms = [
            float(w.loc[a]) * float(w.loc[b]) * self.pair(info, allocation, a, b)
            for i, a in enumerate(info.models)
            for b in info.models[i + 1 :]
        ]
        todo(261, terms)


@planned(261)
@dataclass(kw_only=True)
class HunterReiner(DiscriminationCriterion):
    """Sum of squared prediction differences between rivals."""

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Σ (y_a - y_b)² over the selected samples."""
        todo(261, _difference(info, allocation, a, b))


@planned(261)
@dataclass(kw_only=True)
class BoxHill(DiscriminationCriterion):
    """Expected entropy change of the model probabilities."""

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Box-Hill upper bound term of one pair."""
        todo(
            261,
            _difference(info, allocation, a, b),
            _prediction_covariance(info, allocation, a),
            _prediction_covariance(info, allocation, b),
        )


@planned(261)
@dataclass(kw_only=True)
class BuzziFerraris(DiscriminationCriterion):
    """Prediction differences relative to their covariances (default)."""

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """dᵀ (Σ + V_a + V_b)⁻¹ d with the parameter-induced covariances V."""
        todo(
            261,
            _difference(info, allocation, a, b),
            _prediction_covariance(info, allocation, a),
            _prediction_covariance(info, allocation, b),
        )


@planned(261)
@dataclass(kw_only=True)
class KullbackLeibler(DiscriminationCriterion):
    """Pairwise Gaussian KL divergence including variance terms."""

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Symmetrised Gaussian KL divergence of the two predictive distributions."""
        todo(
            261,
            _difference(info, allocation, a, b),
            _prediction_covariance(info, allocation, a),
            _prediction_covariance(info, allocation, b),
        )


@planned(261)
@dataclass(kw_only=True)
class RobustMaxMin(DiscriminationCriterion):
    """Worst case over each model's likelihood confidence region (Stegmaier 2013).

    Holds the data for the constrained refits (like the profile criteria).
    The robustification gap (nominal minus worst-case separation) is part
    of `Design.table`.

    Parameters
    ----------
    data
        The data the rival models were fitted to
    alpha
        Confidence level of the likelihood regions
    criterion
        Pairwise separation evaluated at the worst case

    """

    data: fit.Data
    alpha: float = 0.95
    criterion: DiscriminationCriterion = field(default_factory=BuzziFerraris)

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Minimum separation over the confidence regions of `a` and `b`."""
        worst_a = _confidence_region_worst(self, info, allocation, a, b)
        worst_b = _confidence_region_worst(self, info, allocation, b, a)
        todo(261, worst_a, worst_b, self.criterion.pair(info, allocation, a, b))


def discriminate(
    models: Mapping[str, tuple[AnyModel, fit.Fit]] | Selection,
    candidates: Sequence[Candidate],
    *,
    criterion: DesignCriterion | None = None,
    model_weights: Mapping[str, float] | None = None,
    noise: NoiseLike | None = None,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
) -> Design:
    """Next experiment that best separates rival models (`batch(k=1)`, `BuzziFerraris` default).

    Parameters
    ----------
    models
        Rival models with their fits, or a `select.Selection`
    candidates
        Candidate experiments
    criterion
        Discrimination criterion (default `BuzziFerraris`), or any model-axis
        criterion (`ModelEig`, `PredictiveDivergence`)
    model_weights
        Weight per model (default: Akaike weights)
    noise, scheduled, budget
        As in `design.batch`

    """
    todo(
        261,
        batch(
            models,
            None,
            candidates,
            model_weights=model_weights,
            k=1,
            criterion=BuzziFerraris() if criterion is None else criterion,
            noise=noise,
            scheduled=scheduled,
            budget=budget,
            exchange=False,
        ),
    )


def _difference(
    info: CandidateInformation, allocation: Allocation, a: str, b: str
) -> Array:
    """Prediction differences y_a - y_b at the selected samples (noise-scaled)."""
    todo(261, info.predictions(a, 0), info.predictions(b, 0), allocation)


def _prediction_covariance(
    info: CandidateInformation, allocation: Allocation, model_name: str
) -> Array:
    """Parameter-induced prediction covariance J F⁻¹ Jᵀ of one model at the selected samples."""
    jac = info.jacobian(model_name, 0)
    fim = info.fisher(allocation, 0, model_name)
    todo(261, jac, fim)


def _confidence_region_worst(
    criterion: RobustMaxMin,
    info: CandidateInformation,
    allocation: Allocation,
    model_name: str,
    rival: str,
) -> pd.Series:
    """Parameters of `model_name` within its confidence region closest to `rival`.

    Constrained refits (`_Problem.fit_constrained`) pull each selected
    prediction towards the rival's within the χ² threshold of `alpha`.
    """
    parameters = info.parameters(model_name).iloc[0]
    problem = setup_problem(
        info._models[model_name],  # noqa: SLF001
        criterion.data,
        parameters.to_dict(),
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
        standard_scale=True,
    )
    rival_pred = info.predictions(rival, 0)
    constraint = Constraint(
        prediction=Prediction(info.candidates[0].observables[0]),
        model=problem.model,
        z=float(rival_pred.to_numpy(dtype=float)[0, 0]),
        sigma=1.0,
    )
    todo(
        261,
        problem.fit_constrained(problem.model, {}, parameters.to_dict(), constraint),
        allocation,
    )
