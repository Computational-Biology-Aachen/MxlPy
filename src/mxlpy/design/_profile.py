# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Profile-likelihood based designs (frequentist, valid for non-identifiable models) (#263)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from mxlpy._planned import planned, todo
from mxlpy.identify import prediction_profile

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from mxlpy import fit
    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.fit import LossFn
    from mxlpy.fit._problem import Prediction
    from mxlpy.identify import PredictionProfile

__all__ = ["ExpectedShrinkage", "PredictionWidth"]


@planned(263)
@dataclass(kw_only=True)
class PredictionWidth:
    """Negative prediction-profile width of the targets at the candidates (D2D).

    The widest prediction profiles among the targets (default: the candidate
    observables) are where a measurement helps most. Holds the data for
    refits; profiles are cached per (model, prediction). Use
    `batch(prefilter=...)` for the two-stage variant.

    Parameters
    ----------
    data
        The data the model was fitted to
    targets
        Predictions whose profile width counts (names: at the candidate
        times); None: the candidate observables
    loss_fn
        Loss of data without noise (as in `identify.prediction_profile`)

    """

    data: fit.Data
    targets: Sequence[str | Prediction] | None = None
    loss_fn: LossFn | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)
    _cache: dict[tuple[str, int], PredictionProfile] = field(
        default_factory=dict, init=False, repr=False
    )

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Minus the summed widths of the targets' prediction profiles."""
        profiles = [
            _profile(self, info, p)
            for c in info.candidates
            if c.name in allocation.samples
            for p in _target_predictions(self.targets, c)
        ]
        todo(263, profiles)


@planned(263)
@dataclass(kw_only=True)
class ExpectedShrinkage:
    """Expected profile shrinkage over `n_draws` simulated outcomes (Steiert 2012).

    Simulates outcomes of the allocation at the profile's parameter samples,
    refits with them and averages the relative shrinkage of the targets'
    confidence intervals (two-dimensional profiles for parameter targets).

    Parameters
    ----------
    data
        The data the model was fitted to
    targets
        Predictions (or parameter names) whose intervals should shrink
    loss_fn
        Loss of data without noise
    n_draws
        Simulated outcomes per allocation
    seed
        Seed of the common random numbers

    """

    data: fit.Data
    targets: Sequence[str | Prediction] | None = None
    loss_fn: LossFn | None = None
    n_draws: int = 10
    seed: int | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Mean relative shrinkage of the targets' intervals."""
        todo(263, self.score_se(info, allocation)[0])

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """Mean shrinkage and its Monte Carlo standard error."""
        rng = np.random.default_rng(self.seed)
        outcomes = _simulate_outcomes(info, allocation, self.n_draws, rng)
        todo(263, outcomes)


def _target_predictions(
    targets: Sequence[str | Prediction] | None, candidate: Candidate
) -> list[Prediction]:
    """Target predictions in a candidate's setting (names: at its times)."""
    todo(263, targets, candidate)


def _profile(
    criterion: PredictionWidth, info: CandidateInformation, prediction: Prediction
) -> PredictionProfile:
    """Cached prediction profile of one prediction (single model, first sample)."""
    name = info.models[0]
    todo(
        263,
        prediction_profile(
            info._models[name],  # noqa: SLF001
            criterion.data,
            info.parameters(name).iloc[0].to_dict(),
            prediction=prediction,
            loss_fn=criterion.loss_fn,
        ),
    )


def _simulate_outcomes(
    info: CandidateInformation,
    allocation: Allocation,
    n_draws: int,
    rng: np.random.Generator,
) -> list[dict[str, pd.DataFrame]]:
    """Noisy outcomes of the allocation at profile-sampled parameters."""
    todo(263, info.predictions(), allocation, n_draws, rng)
