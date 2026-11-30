"""Continuous designs: sampling times, input-function parameters and initial values.

Module: mxlpy.design
Issue: 270
Title: oed_continuous_design
Blocked-by: 260, 221
"""

from collections.abc import Mapping, Sequence

from mxlpy import design, fit
from mxlpy.types import DynamicModel

class Free:
    """A free design variable with bounds, allowed in `Candidate` fields.

    `times=Free([5, 10, 20, 40], bounds=(0, 60))` (n = len(value), `min_spacing`
    applies), `y0={"S": Free(1.0, (0.1, 10))}`, `parameters={"k_in": Free(...)}`
    (incl. `fns_input` parameters) and `Free` cells in a `protocol`. #270 widens the
    `Setting` / `Candidate` field types by `| Free`; `batch` / `information` raise
    on candidates that still contain one.

    Requires: input_functions
    """

    value: float | list[float]
    bounds: tuple[float, float]

def optimise(
    model: DynamicModel,
    parameters: Mapping[str, float] | fit.Fit,
    candidate: design.Candidate | Sequence[design.Candidate],
    *,
    criterion: design.DesignCriterion,
    n_starts: int = 8,
    seed: int | None = None,
    optimiser: str = "lbfgsb",
    n_steps: int | None = None,
) -> design.Design:
    """Multistart local optimisation of the design variables (exact time gradients, FD for inputs / y0).

    `Design.candidates` are the distinct local optima (ranked), `Design.history` the traces.

    Calls: design.information
    Exact time gradients come from the sensitivity RHS (J S + ∂f/∂θ), provided here.
    Inputs / y0 use FD over the design variables (v1); second-order sensitivities
    or adjoint-of-sensitivity are a later follow-up, not part of #270.

    Requires: forward_sensitivities, data_free_prediction_rows
    Provides: continuous_design, sensitivity_time_derivative
    """
