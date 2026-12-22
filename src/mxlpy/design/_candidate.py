# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Candidate experiments: settings without data plus observables, times and costs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from mxlpy.design._free import Free, _free_paths
from mxlpy.fit.abstract import Condition, Setting, _check_scenario

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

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
        Possible sampling times (a steady state: empty), or a `design.Free`
        of free sampling times (`design.optimise`)
    setup_cost
        Cost of running the experiment at all
    sample_cost
        Cost of one sample (one time point of one observable)
    replicates
        Maximum replicates per sample
    min_spacing
        Minimum distance between selected sampling times
    min_samples
        Minimum number of distinct samples (time, observable) per run that
        sample selection (`select_samples=True`) keeps; replicates don't
        count. Each run of a repeated experiment keeps at least this many.
        Must be reachable with `min_spacing`
    y0, protocol, parameters, local, noise, scenario
        As in `fit.Condition`. Values of `y0` / `parameters` and protocol
        cells may be a scalar `design.Free` (`design.optimise`)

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
    times: Array | Sequence[float] | Free = ()
    y0: Mapping[str, float | Free] | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    parameters: Mapping[str, float | Free] | None = None  # pyright: ignore[reportIncompatibleVariableOverride]
    setup_cost: float = 0.0
    sample_cost: float = 0.0
    replicates: int = 1
    min_spacing: float | None = None
    min_samples: int = 1
    # Free times: the template's start times, keying the common random numbers
    # of the stochastic criteria by time index (set by `design._continuous`)
    _crn_times: tuple[float, ...] | None = field(default=None, repr=False)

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
        for path, free in _free_paths(self):
            if path != "times" and isinstance(free.value, list):
                msg = (
                    f"{path} of candidate {self.name!r} takes a scalar Free, "
                    "only `times` takes a list"
                )
                raise ValueError(msg)
            if path.split(".", 1)[-1] in (self.local or {}) and path.startswith(
                ("y0.", "parameters.")
            ):
                msg = (
                    f"{path} of candidate {self.name!r} is Free but also set by "
                    "`local`, which wins: it would have no effect"
                )
                raise ValueError(msg)
        if isinstance(self.times, Free):
            n_times = self.times.size
            lo, hi = self.times.bounds
            if lo < 0:
                msg = f"Free times of candidate {self.name!r} need a lower bound >= 0"
                raise ValueError(msg)
            if (n_times - 1) * _spacing(self, self.times) > hi - lo:
                msg = (
                    f"{n_times} free times of candidate {self.name!r} don't fit into "
                    f"{self.times.bounds} with min_spacing {self.min_spacing}"
                )
                raise ValueError(msg)
            times = None
        else:
            times = np.asarray(self.times, dtype=float).ravel()
            if not (np.isfinite(times).all() and (times >= 0).all()):
                msg = (
                    f"Times of candidate {self.name!r} must be finite and non-negative"
                )
                raise ValueError(msg)
            if (np.diff(times) <= 0).any():
                msg = f"Times of candidate {self.name!r} must be strictly increasing"
                raise ValueError(msg)
            object.__setattr__(self, "times", times)
            n_times = len(times)
        if self._crn_times is not None and (
            times is None or len(self._crn_times) != n_times
        ):
            msg = f"Candidate {self.name!r}: _crn_times needs one entry per fixed time"
            raise ValueError(msg)
        if self.protocol is not None and n_times == 0:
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
        self._check_min_samples(times, n_times)
        # Free times: the time checks of the scenario run on the fixed candidate
        if self.scenario is not None and times is not None:
            _check_scenario(
                self.scenario,
                y0=cast("Mapping[str, float] | None", self.y0),
                protocol=self.protocol,
                steady=len(times) == 0,
                times=times,
                owner="candidate",
            )

    def _check_min_samples(self, times: Array | None, n_times: int) -> None:
        """Raise unless `min_samples` is an integer that the samples can reach."""
        if (
            isinstance(self.min_samples, bool)
            or int(self.min_samples) != self.min_samples
        ):
            msg = f"min_samples of candidate {self.name!r} must be an integer"
            raise TypeError(msg)
        if self.min_samples < 1:
            msg = f"min_samples of candidate {self.name!r} must be at least 1"
            raise ValueError(msg)
        # Fixed times: most times pairwise >= min_spacing apart (greedy from
        # the first time is optimal on a line); Free times keep their size
        if times is not None and len(times) and self.min_spacing:
            n_times, last = 1, times[0]
            for t in times[1:]:
                if t - last >= self.min_spacing:
                    n_times, last = n_times + 1, t
        n_max = max(n_times, 1) * len(self.observables)
        if self.min_samples > n_max:
            msg = (
                f"min_samples {self.min_samples} of candidate {self.name!r} exceeds "
                f"its {n_max} samples (times at least min_spacing apart x observables)"
            )
            raise ValueError(msg)

    def to_condition(self, data: pd.Series | pd.DataFrame) -> Condition:
        """The measured candidate as a `fit.Condition` (update step of the loop).

        Parameters
        ----------
        data
            The measurements: a DataFrame indexed by time with one column per
            observable, or a Series (indexed by observable) for a steady state

        """
        _require_fixed(self)
        steady = len(_times(self)) == 0
        if steady != isinstance(data, pd.Series):
            kind = "a Series" if steady else "a DataFrame indexed by time"
            msg = f"Data of candidate {self.name!r} must be {kind}"
            raise TypeError(msg)
        return Condition(
            data,
            y0=cast("Mapping[str, float] | None", self.y0),
            protocol=self.protocol,
            parameters=cast("Mapping[str, float] | None", self.parameters),
            local=self.local,
            noise=self.noise,
            scenario=self.scenario,
        )


def _times(candidate: Candidate) -> Array:
    """Sampling times of a candidate as an array."""
    return np.asarray(candidate.times, dtype=float)


def _spacing(candidate: Candidate, free: Free) -> float:
    """Minimum gap of a candidate's free times (`min_spacing`, else 1e-6 of the window)."""
    lo, hi = free.bounds
    return candidate.min_spacing or 1e-6 * (hi - lo)


def _require_fixed(candidate: Candidate) -> None:
    """Raise if a candidate still has `Free` design variables."""
    if paths := _free_paths(candidate):
        msg = (
            f"Candidate {candidate.name!r} has Free design variables "
            f"{[p for p, _ in paths]}: optimise them first (design.optimise)"
        )
        raise ValueError(msg)
