# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Optimal experimental design (MxlPy #260 to #271).

Which experiment should be done next to learn the most about a mechanism?

- Candidate experiments (`Candidate`) and their data-free information
  (`information`), selected under a budget by `next_experiment` / `batch`
  (greedy + Fedorov exchange)
- Parameter precision: local FIM criteria `DOptimal`, `AOptimal`,
  `EOptimal`, `ModifiedE` (goal-oriented with `target=`), robust over
  parameter samples with `Expected` / `SigmaPoints`, profile-likelihood
  criteria `PredictionWidth` / `ExpectedShrinkage`, Bayesian `Eig`
- Mechanism discrimination: `discriminate` with `BuzziFerraris`,
  `BoxHill`, `HunterReiner`, `KullbackLeibler`, `RobustMaxMin`, Bayesian
  `ModelEig`, `PredictiveDivergence`; misspecification with
  `CorrectionDetection`
- Continuous designs: `Free` variables in candidates, `optimise`;
  gradient-based EIG bounds `Pce` / `Ace` and adaptive policies
  (`train_policy`)

Candidates, `information`, the FIM criteria and `next_experiment` /
`batch` (#260), the frequentist discrimination criteria with
`discriminate` (#261), the robust criteria (#262) and the profile-likelihood
criteria (#263) are implemented. The rest of the API exists as typed
skeleton code; calling it raises `NotImplementedError("planned: MxlPy #N")`
until its issue is implemented. See `docs/optimal-experimental-design.ipynb`.
"""

from __future__ import annotations

from mxlpy.design._bayesian import Eig, ModelEig, PredictiveDivergence
from mxlpy.design._candidate import Candidate
from mxlpy.design._continuous import optimise
from mxlpy.design._criteria import (
    AOptimal,
    DesignCriterion,
    DOptimal,
    EOptimal,
    FimCriterion,
    ModifiedE,
    StochasticCriterion,
)
from mxlpy.design._discrimination import (
    BoxHill,
    BuzziFerraris,
    DiscriminationCriterion,
    HunterReiner,
    KullbackLeibler,
    RobustMaxMin,
    discriminate,
)
from mxlpy.design._free import Free
from mxlpy.design._gradient_eig import Ace, Pce, Policy, train_policy
from mxlpy.design._information import Allocation, CandidateInformation, information
from mxlpy.design._misspecification import CorrectionDetection
from mxlpy.design._profile import ExpectedShrinkage, PredictionWidth
from mxlpy.design._robust import Expected, SigmaPoints
from mxlpy.design._select import Design, batch, next_experiment

__all__ = [
    "AOptimal",
    "Ace",
    "Allocation",
    "BoxHill",
    "BuzziFerraris",
    "Candidate",
    "CandidateInformation",
    "CorrectionDetection",
    "DOptimal",
    "Design",
    "DesignCriterion",
    "DiscriminationCriterion",
    "EOptimal",
    "Eig",
    "Expected",
    "ExpectedShrinkage",
    "FimCriterion",
    "Free",
    "HunterReiner",
    "KullbackLeibler",
    "ModelEig",
    "ModifiedE",
    "Pce",
    "Policy",
    "PredictionWidth",
    "PredictiveDivergence",
    "RobustMaxMin",
    "SigmaPoints",
    "StochasticCriterion",
    "batch",
    "discriminate",
    "information",
    "next_experiment",
    "optimise",
    "train_policy",
]
