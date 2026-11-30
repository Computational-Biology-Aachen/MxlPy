"""Designs that detect / learn model misspecification (corrections) and separate corrected rivals.

Module: mxlpy.design
Issue: 269
Title: oed_misspecification_design
Blocked-by: 260, 267
"""

from collections.abc import Sequence
from typing import Literal

from mxlpy import design

class CorrectionDetection(design.DesignCriterion):
    """Signal-to-noise of a correction in the observables, or D-optimality over its weights.

    `mode="detect"` scores the expected signal-to-noise of the correction term,
    `mode="learn"` D-optimality over its weights; the weight columns come from
    `info.jacobian(wrt=weights)`.

    Calls: design.CandidateInformation.jacobian
    Requires: weight_sensitivities, augmented_ode, data_free_prediction_rows
    """

    weights: Sequence[str]
    mode: Literal["detect", "learn"]
