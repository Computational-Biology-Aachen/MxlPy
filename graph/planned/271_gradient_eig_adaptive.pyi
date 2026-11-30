"""Stochastic-gradient EIG bounds (PCE / ACE) and deep adaptive design (experimental).

Module: mxlpy.design
Issue: 271
Title: oed_gradient_eig_adaptive
Blocked-by: 260, 266, 270, 256
"""

from collections.abc import Mapping, Sequence
from typing import Literal

import pandas as pd

from mxlpy import design
from mxlpy.distributions import Prior
from mxlpy.types import DynamicModel

class Pce(design.StochasticCriterion):
    """Prior contrastive estimation lower bound on the EIG.

    Requires: posterior_samples, discrete_adjoint
    Provides: stochastic_gradient_eig
    """

    n_contrastive: int

    def score(
        self, info: design.CandidateInformation, allocation: design.Allocation
    ) -> float: ...

class Ace(Pce):
    """Adaptive contrastive estimation bound."""

class Policy:
    """Amortised design policy: history of (design, outcome) → next design."""

    def __call__(
        self, history: Sequence[tuple[design.Candidate, pd.DataFrame]]
    ) -> design.Candidate: ...

def train_policy(
    model: DynamicModel,
    prior: Mapping[str, Prior],
    candidate: design.Candidate,
    *,
    horizon: int,
    bound: Literal["sPCE", "sNMC"] = "sPCE",
    n_steps: int = 2000,
    seed: int | None = None,
) -> Policy:
    """Deep adaptive design: numpy MLP policy trained through Native pullbacks (in-house Adam).

    Calls: adjoint_sensitivities.time_course_pullback, parallel.parallelise
    Requires: discrete_adjoint, adjoint_gradient, parallel_map
    Provides: stochastic_gradient_eig
    """
