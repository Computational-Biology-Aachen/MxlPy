# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Candidate experiments: settings without data plus observables, times and costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mxlpy.fit.abstract import Condition, Setting, _check_scenario

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy.types import Array

__all__ = ["Candidate"]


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

    Examples
    --------
        >>> design.Candidate(
        ...     name="inhibitor",
        ...     observables=["y"],
        ...     times=np.linspace(0, 60, 13),
        ...     parameters={"I": 5.0},
        ...     setup_cost=3.0,
        ...     sample_cost=0.05,
        ... )

    """

    name: str
    observables: Sequence[str]
    times: Array | Sequence[float] = ()
    setup_cost: float = 0.0
    sample_cost: float = 0.0
    replicates: int = 1
    min_spacing: float | None = None

    def __post_init__(self) -> None:
        """Check the observables, times, costs and the scenario."""
        if isinstance(self.observables, str):
            msg = f"observables of candidate {self.name!r} must be a sequence of names, not a string"
            raise TypeError(msg)
        object.__setattr__(self, "observables", tuple(self.observables))
        if not self.observables:
            msg = f"Candidate {self.name!r} has no observables"
            raise ValueError(msg)
        if len(set(self.observables)) != len(self.observables):
            msg = f"Candidate {self.name!r} lists an observable twice"
            raise ValueError(msg)
        times = np.asarray(self.times, dtype=float).ravel()
        if not (np.isfinite(times).all() and (times >= 0).all()):
            msg = f"Times of candidate {self.name!r} must be finite and non-negative"
            raise ValueError(msg)
        if (np.diff(times) <= 0).any():
            msg = f"Times of candidate {self.name!r} must be strictly increasing"
            raise ValueError(msg)
        object.__setattr__(self, "times", times)
        if self.protocol is not None and len(times) == 0:
            msg = f"Candidate {self.name!r} has a protocol, so it needs times"
            raise ValueError(msg)
        for name in ("setup_cost", "sample_cost"):
            value = float(getattr(self, name))
            if not (np.isfinite(value) and value >= 0):
                msg = (
                    f"{name} of candidate {self.name!r} must be finite and non-negative"
                )
                raise ValueError(msg)
        if isinstance(self.replicates, bool) or int(self.replicates) != self.replicates:
            msg = f"replicates of candidate {self.name!r} must be an integer"
            raise TypeError(msg)
        if self.replicates < 1:
            msg = f"replicates of candidate {self.name!r} must be at least 1"
            raise ValueError(msg)
        if self.min_spacing is not None and not (
            np.isfinite(self.min_spacing) and self.min_spacing >= 0
        ):
            msg = f"min_spacing of candidate {self.name!r} must be finite and non-negative"
            raise ValueError(msg)
        if self.scenario is not None:
            _check_scenario(
                self.scenario,
                y0=self.y0,
                protocol=self.protocol,
                steady=len(times) == 0,
                times=times,
                owner="candidate",
            )

    def to_condition(self, data: pd.Series | pd.DataFrame) -> Condition:
        """The measured candidate as a `fit.Condition` (update step of the loop).

        Parameters
        ----------
        data
            The measurements: a DataFrame indexed by time with one column per
            observable, or a Series (indexed by observable) for a steady state

        """
        steady = len(_times(self)) == 0
        if steady != isinstance(data, pd.Series):
            kind = "a Series" if steady else "a DataFrame indexed by time"
            msg = f"Data of candidate {self.name!r} must be {kind}"
            raise TypeError(msg)
        return Condition(
            data,
            y0=self.y0,
            protocol=self.protocol,
            parameters=self.parameters,
            local=self.local,
            noise=self.noise,
            scenario=self.scenario,
        )


def _times(candidate: Candidate) -> Array:
    """Sampling times of a candidate as an array."""
    return np.asarray(candidate.times, dtype=float)
