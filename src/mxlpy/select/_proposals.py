# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""From a learned correction to readable candidate mechanisms (sparse regression) (#268)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mxlpy._planned import planned, todo
from mxlpy.select._select import compare

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from mxlpy import fit
    from mxlpy.select._adequacy import Adequacy
    from mxlpy.select._select import Selection
    from mxlpy.types import Array, DynamicModel

__all__ = ["Proposals", "RateLawLibrary", "propose_mechanisms"]


@planned(268)
@dataclass(kw_only=True)
class RateLawLibrary:
    """Biochemical rate-law terms to regress a learned correction on.

    Each term is a named function of the model's states / inputs with its own
    parameter grid: mass action, Michaelis-Menten / Hill grids, inhibition
    factors, chain-trick delay.
    """

    terms: dict[str, Callable[..., Array]] = field(default_factory=dict)
    grids: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    @classmethod
    def default(cls) -> RateLawLibrary:
        """Mass action, MM / Hill (n = 1, 2, 4) and inhibition factors over log grids."""
        todo(268, cls)

    def features(self, states: pd.DataFrame) -> pd.DataFrame:
        """Every term evaluated on the states (columns: term with its grid values)."""
        todo(268, states)


@planned(268)
@dataclass(kw_only=True)
class Proposals:
    """Ranked mechanism proposals.

    Attributes
    ----------
    table
        One row per proposal: terms, sparse-regression fit, refitted
        criterion (AICc) and weight

    """

    table: pd.DataFrame
    _selection: Selection = field(repr=False)
    _base: tuple[DynamicModel, fit.Fit] = field(repr=False)
    _corrected: tuple[DynamicModel, fit.Fit] | None = field(repr=False)

    def rivals(
        self, *, include_base: bool = True, include_corrected: bool = True
    ) -> dict[str, tuple[DynamicModel, fit.Fit]]:
        """Refitted rivals (proposals, base, corrected), usable as `model=` of designs."""
        todo(
            268,
            self._selection,
            self._base,
            self._corrected,
            include_base,
            include_corrected,
        )


def propose_mechanisms(
    adequacy: Adequacy,
    *,
    correction: str,
    library: RateLawLibrary | None = None,
    max_terms: int = 2,
    n_proposals: int = 5,
) -> Proposals:
    """STLSQ / best subset on the learned correction, then refit the full model and rank.

    A hidden-state correction is also matched against "intermediate"
    structure templates (an extra species between two existing ones).

    Parameters
    ----------
    adequacy
        Result of `select.adequacy`
    correction
        Name of the correction to explain (a row of `Adequacy.table`)
    library
        Rate-law library (default `RateLawLibrary.default()`)
    max_terms
        Maximum number of terms per proposal
    n_proposals
        Number of proposals refitted and ranked

    """
    lib = RateLawLibrary.default() if library is None else library
    target = adequacy.correction(correction)
    states = _states(adequacy, correction)
    base, base_pars = adequacy._base  # noqa: SLF001
    candidates = _best_subset(lib, states, target, max_terms=max_terms, n=n_proposals)
    models = {
        name: _build_model(base, terms, lib) for name, terms in candidates.items()
    }
    models |= _hidden_to_intermediate(adequacy, correction)
    selection = compare(models, adequacy._data, base_pars)  # noqa: SLF001
    todo(268, selection)


def _stlsq(features: pd.DataFrame, target: pd.Series, *, threshold: float) -> pd.Series:
    """Sequentially thresholded least squares coefficients."""
    todo(268, features, target, threshold)


def _states(adequacy: Adequacy, correction: str) -> pd.DataFrame:
    """States of the corrected fit at the times of the learned correction."""
    todo(268, adequacy, correction)


def _best_subset(
    library: RateLawLibrary,
    states: pd.DataFrame,
    target: pd.DataFrame,
    *,
    max_terms: int,
    n: int,
) -> dict[str, list[str]]:
    """The n best term subsets (≤ max_terms terms) by STLSQ / exhaustive search.

    Regresses each column of the learned correction (`target`) on the
    library evaluated on the corrected fit's states.
    """
    features = library.features(states)
    coefficients = {
        c: _stlsq(features, col, threshold=0.1) for c, col in target.items()
    }
    todo(268, coefficients, max_terms, n)


def _build_model(
    model: DynamicModel, terms: list[str], library: RateLawLibrary
) -> DynamicModel:
    """The base model (without correction) with the proposed rate-law terms added."""
    todo(268, model, terms, library)


def _hidden_to_intermediate(
    adequacy: Adequacy, correction: str
) -> dict[str, DynamicModel]:
    """Templates of a missing intermediate for a hidden-state correction."""
    todo(268, adequacy, correction)
