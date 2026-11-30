"""From a learned correction to readable candidate mechanisms (sparse regression).

Module: mxlpy.select
Issue: 268
Title: correction_to_mechanism_regression
Blocked-by: 267
"""

import pandas as pd

from mxlpy import KineticModelBuilder, fit, select

class RateLawLibrary:
    """Biochemical rate-law terms: mass action, MM / Hill grids, inhibition factors, chain-trick delay."""

    @classmethod
    def default(cls) -> RateLawLibrary: ...

class Proposals:
    """Ranked mechanism proposals."""

    table: pd.DataFrame

    def rivals(
        self, *, include_base: bool = True, include_corrected: bool = True
    ) -> dict[str, tuple[KineticModelBuilder, fit.Fit]]:
        """Refitted rivals (proposals, base, corrected), usable as `model=` of designs."""

def propose_mechanisms(
    adequacy: select.Adequacy,
    *,
    correction: str,
    library: RateLawLibrary | None = None,
    max_terms: int = 2,
    n_proposals: int = 5,
) -> Proposals:
    """STLSQ / best subset on the learned correction, then refit the full model and rank.

    Calls: select.compare
    Requires: model_adequacy, augmented_ode
    Provides: mechanism_proposals
    """
