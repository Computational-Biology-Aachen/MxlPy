# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Designs that detect / learn model misspecification (corrections) (#269)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from mxlpy._planned import planned, todo

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import Allocation, CandidateInformation

__all__ = ["CorrectionDetection"]


@planned(269)
@dataclass(kw_only=True)
class CorrectionDetection:
    """Signal-to-noise of a correction in the observables, or D-optimality over its weights.

    Use with the augmented model of `select.Adequacy.model(name)` and
    `wrt=Adequacy.weights(name)`; discriminating base vs corrected vs
    proposed rivals (`select.Proposals.rivals()`) uses `design.discriminate`.

    Parameters
    ----------
    weights
        Addressable weight names of the correction
    mode
        `"detect"`: expected signal-to-noise of the correction term in the
        selected samples; `"learn"`: D-optimality over its weights (the
        weight columns of `info.jacobian(wrt=weights)`)

    """

    weights: Sequence[str]
    mode: Literal["detect", "learn"] = "detect"
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions", "jacobian"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Signal-to-noise (detect) or log det of the weight information (learn)."""
        jac = info.jacobian(wrt=list(self.weights))
        if self.mode == "learn":
            todo(269, jac, allocation)
        todo(269, _correction_signal(info, allocation, self.weights))


def _correction_signal(
    info: CandidateInformation, allocation: Allocation, weights: Sequence[str]
) -> float:
    """Noise-scaled contribution of the correction term (weights vs zero weights)."""
    todo(269, info.predictions(), allocation, weights)
