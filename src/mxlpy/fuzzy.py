# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Fuzzy / bayesian fitting methods.

References
----------
- Thompson sampling: Thompson (1933). On the likelihood that one unknown probability
  exceeds another in view of the evidence of two samples. Biometrika 25(3-4).
  https://doi.org/10.1093/biomet/25.3-4.285
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from math import ceil
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pd
from tqdm import tqdm, trange

from mxlpy.parallel import _pool_size, _reusing, parallelise_keyless
from mxlpy.runners import DynamicRunner, KineticRunner
from mxlpy.simulation import Simulation, _align_time, _simulation_times

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mxlpy import KineticModelBuilder

__all__ = [
    "ThompsonState",
    "thompson_sampling",
]


@dataclass
class ThompsonState:
    """State of thompson sampling."""

    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    state: dict[str, pd.DataFrame] = field(default_factory=dict)

    @classmethod
    def from_parameter_values(cls, parameters: dict[str, Iterable[float]]) -> Self:
        """Create state from parameter values.

        Parameters
        ----------
        parameters
            Mapping of parameter names to iterables of candidate values.

        """
        return cls(
            state={
                k: pd.DataFrame(
                    {
                        "x": v,
                        "success": np.ones_like(v, dtype=int),
                        "fail": np.ones_like(v, dtype=int),
                    }
                )
                for k, v in parameters.items()
            },
        )

    def sample(self) -> tuple[dict[str, int], dict[str, float]]:
        """Sample idxs and parameters."""
        idxs = {
            k: int(np.argmax(self.rng.beta(v["success"], v["fail"])))
            for k, v in self.state.items()
        }
        parameters = {k: v["x"][idxs[k]] for k, v in self.state.items()}
        return idxs, parameters

    def update(
        self,
        idxs: dict[str, int],
        pred: pd.DataFrame | None,
        data: pd.DataFrame,
        rtol: float,
    ) -> None:
        """Update state based on prediction accuracy.

        Parameters
        ----------
        idxs
            Mapping of parameter names to sampled indices.
        pred
            Predicted variables DataFrame, or None if simulation failed.
        data
            Observed data to compare against.
        rtol
            Tolerance for accepting a prediction as successful.

        """
        accept: bool = (
            False if pred is None else np.sqrt(np.mean(np.square(pred - data))) < rtol
        )
        for k, v in self.state.items():
            v.loc[idxs[k], "success" if accept else "fail"] += 1  # type: ignore


def _thompson_worker(
    inp: tuple[dict[str, int], dict[str, float]],
    model: KineticModelBuilder,
    data: pd.DataFrame,
    runner: DynamicRunner[KineticModelBuilder, Simulation],
) -> tuple[dict[str, int], pd.DataFrame | None]:
    idxs, parameters = inp
    res = runner.time_course(
        model.update_parameters(parameters), _simulation_times(data.index)
    )
    match val := res.value:
        case Simulation():
            return idxs, _align_time(val.get_variables(), data.index)
        case _:
            return idxs, None


def thompson_sampling(
    model: KineticModelBuilder,
    data: pd.DataFrame,
    state: ThompsonState,
    rtol: float,
    n: int,
    *,
    max_workers: int | None = None,
    disable_tqdm: bool = False,
    timeout: float | None = None,
    parallel: bool = True,
    runner: DynamicRunner[KineticModelBuilder, Simulation] | None = None,
) -> ThompsonState:
    """Perform thompson sampling.

    Parameters
    ----------
    model
        Model to fit.
    data
        Observed data to fit against.
    state
        Current Thompson sampling state.
    rtol
        Tolerance for accepting a prediction as successful.
    n
        Number of sampling iterations.
    max_workers
        Maximum number of worker processes, by default as many as there are
        available CPUs and workers fitting into the available memory.
    disable_tqdm
        Whether to disable the progress bar.
    timeout
        Maximum time in seconds per worker. If None, no timeout.
    parallel
        Whether to execute in parallel.
    runner
        How the model is simulated, see `mxlpy.runners`.
        Defaults to `KineticRunner()`.

    """
    worker = partial(
        _thompson_worker,
        model=deepcopy(model),
        data=data,
        runner=KineticRunner() if runner is None else runner,
    )

    if not parallel:
        for _ in trange(n):
            idxs, pred = worker(state.sample())
            state.update(idxs, pred, data=data, rtol=rtol)
    else:
        # FIXME: think about whether this is ok to do. Thompson sampling is state-
        # dependent. We are breaking up that state a bit by chunking the approach
        # Is that fine to do?
        with _reusing(max_workers), tqdm(total=n, disable=disable_tqdm) as pbar:
            chunk = _pool_size(max_workers)
            for _ in range(ceil(n / chunk)):
                for idxs, pred in parallelise_keyless(
                    worker,
                    [state.sample() for _ in range(chunk)],
                    timeout=timeout,
                    disable_tqdm=True,
                ):
                    state.update(idxs, pred, data=data, rtol=rtol)
                pbar.update(chunk)
    return state
