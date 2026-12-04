# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Candidate experiments: settings without data plus observables, times and costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mxlpy._planned import planned, todo
from mxlpy.fit.abstract import Condition, Setting, _check_scenario

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from mxlpy.types import Array

__all__ = ["Candidate"]


@planned(260)
@dataclass(frozen=True, eq=False, kw_only=True)
class Candidate(Setting):
    """A candidate experiment: a `fit.Setting` plus what is measured, when, at what cost.

    Parameters
    ----------
    name
        Unique name of the candidate (rows of `Design.table`)
    observables
        Measurable model outputs (variables / derived / readouts)
    times
        Possible sampling times (a steady state: empty)
    setup_cost
        Cost of running the experiment at all
    sample_cost
        Cost of one sample (one time point of one observable)
    replicates
        Maximum replicates per sample
    min_spacing
        Minimum distance between selected sampling times
    y0, protocol, parameters, local, noise, scenario
        As in `fit.Condition`

    """

    name: str
    observables: Sequence[str]
    times: Array | Sequence[float] = ()
    setup_cost: float = 0.0
    sample_cost: float = 0.0
    replicates: int = 1
    min_spacing: float | None = None

    def __post_init__(self) -> None:
        """Check the scenario against the other settings and the times."""
        if self.scenario is not None:
            _check_scenario(
                self.scenario,
                y0=self.y0,
                protocol=self.protocol,
                steady=len(_times(self)) == 0,
                times=_times(self),
                owner="candidate",
            )
        todo(260, self)

    def to_condition(self, data: pd.Series | pd.DataFrame) -> Condition:
        """The measured candidate as a `fit.Condition` (update step of the loop)."""
        todo(
            260,
            Condition(
                data,
                y0=self.y0,
                protocol=self.protocol,
                parameters=self.parameters,
                local=self.local,
                noise=self.noise,
                scenario=self.scenario,
            ),
        )


def _times(candidate: Candidate) -> Array:
    """Sampling times of a candidate as an array."""
    todo(260, np.asarray(candidate.times))
