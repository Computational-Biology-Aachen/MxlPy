# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Stochastic-gradient EIG bounds (PCE / ACE) and deep adaptive design (experimental) (#271)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from mxlpy._planned import planned, todo
from mxlpy.adjoint_sensitivities import time_course_pullback
from mxlpy.design._candidate import _times
from mxlpy.design._continuous import _start_values, _with_values

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.distributions import Prior
    from mxlpy.types import Array, DynamicModel

__all__ = ["Ace", "Pce", "Policy", "train_policy"]


@planned(271)
@dataclass(kw_only=True)
class Pce:
    """Prior contrastive estimation lower bound on the EIG (Foster et al. 2020).

    A lower bound that is cheap to differentiate: gradients w.r.t. the
    design variables flow through Native pullbacks (#256), so it drives
    `design.optimise` for large design spaces.

    Parameters
    ----------
    n_outer
        Outer samples
    n_contrastive
        Contrastive samples per outer sample
    seed
        Seed of the common random numbers

    """

    n_outer: int = 200
    n_contrastive: int = 200
    seed: int | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=True, init=False, repr=False)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """The bound in nats."""
        todo(271, self.score_se(info, allocation)[0])

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """The bound and its Monte Carlo standard error."""
        rng = np.random.default_rng(self.seed)
        todo(271, _contrastive_bound(self, info, allocation, rng))


@planned(271)
@dataclass(kw_only=True)
class Ace(Pce):
    """Adaptive contrastive estimation bound (contrastive samples from an amortised proposal)."""


@planned(271)
@dataclass(kw_only=True)
class Policy:
    """Amortised design policy: history of (design, outcome) → next design.

    A numpy MLP over the encoded history; `train_policy` fits it.
    """

    candidate: Candidate
    weights: list[Array]

    def __call__(self, history: Sequence[tuple[Candidate, pd.DataFrame]]) -> Candidate:
        """The next experiment given the experiments and outcomes so far."""
        todo(271, _mlp(self.weights, _encode(history)), self.candidate)


def train_policy(
    model: DynamicModel,
    prior: Mapping[str, Prior],
    candidate: Candidate,
    *,
    horizon: int,
    bound: Literal["sPCE", "sNMC"] = "sPCE",
    n_steps: int = 2000,
    seed: int | None = None,
) -> Policy:
    """Deep adaptive design: numpy MLP policy trained through Native pullbacks (in-house Adam).

    Parameters
    ----------
    model
        The model
    prior
        Parameter priors
    candidate
        Candidate with `design.Free` fields the policy sets
    horizon
        Number of sequential experiments
    bound
        Training objective (sequential PCE or NMC bound)
    n_steps
        Optimisation steps
    seed
        Seed

    """
    rng = np.random.default_rng(seed)
    weights = _init_mlp(candidate, rng)
    state = _AdamState.start(weights)
    for _ in range(n_steps):
        grad = _bound_gradient(
            model, prior, candidate, weights, horizon=horizon, bound=bound, rng=rng
        )
        weights, state = _adam(weights, grad, state)
    todo(271, weights)


def _contrastive_bound(
    criterion: Pce,
    info: CandidateInformation,
    allocation: Allocation,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """PCE (or ACE) estimate over the parameter samples of `info`."""
    todo(271, criterion, info.predictions(), allocation, rng)


def _encode(history: Sequence[tuple[Candidate, pd.DataFrame]]) -> Array:
    """Permutation-invariant encoding of the (design, outcome) history."""
    todo(271, history)


def _mlp(weights: list[Array], x: Array) -> Array:
    """Forward pass of the policy network."""
    todo(271, weights, x)


def _init_mlp(candidate: Candidate, rng: np.random.Generator) -> list[Array]:
    """Initial weights sized by the candidate's free variables."""
    todo(271, candidate, rng)


@planned(271)
@dataclass(kw_only=True)
class _AdamState:
    """First / second moment estimates of Adam."""

    m: list[Array]
    v: list[Array]
    step: int = 0

    @classmethod
    def start(cls, weights: list[Array]) -> _AdamState:
        """Zero moments for `weights`."""
        todo(271, weights)


def _adam(
    weights: list[Array], grad: list[Array], state: _AdamState, *, lr: float = 1e-3
) -> tuple[list[Array], _AdamState]:
    """One Adam step (in-house, numpy)."""
    todo(271, weights, grad, state, lr)


def _bound_gradient(
    model: DynamicModel,
    prior: Mapping[str, Prior],
    candidate: Candidate,
    weights: list[Array],
    *,
    horizon: int,
    bound: Literal["sPCE", "sNMC"],
    rng: np.random.Generator,
) -> list[Array]:
    """Gradient of the sequential bound w.r.t. the policy weights (pullbacks through the ODE)."""
    # the policy sets the free values: times of the fixed candidate
    fixed = _with_values(candidate, _start_values(candidate))
    pullback = time_course_pullback(model, list(_times(fixed)), list(prior))
    todo(271, pullback, weights, horizon, bound, rng)
