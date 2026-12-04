# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Data-free prediction / Jacobian rows of candidate experiments (#260)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from mxlpy._planned import planned, todo
from mxlpy.fit._problem import Prediction, _Problem, start_values
from mxlpy.fit.losses import Noise, as_noise
from mxlpy.parallel import parallelise
from mxlpy.select import Selection

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy import fit
    from mxlpy.design._candidate import Candidate
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.types import AnyModel, Array

__all__ = ["Allocation", "CandidateInformation", "information"]

type _Key = tuple[str, int, str]
"""(model name, parameter sample, candidate name)."""


@planned(260)
@dataclass(kw_only=True)
class Allocation:
    """Chosen candidates and, per candidate, the selected (time, observable) samples.

    Attributes
    ----------
    samples
        Per chosen candidate: replicates per sample, indexed by time with one
        column per observable (relaxed designs: non-negative weights)
    cost
        Setup plus sample costs of the chosen candidates

    """

    samples: dict[str, pd.DataFrame]
    cost: float

    @classmethod
    def whole(cls, candidates: Sequence[Candidate]) -> Allocation:
        """Every sample of every candidate once."""
        todo(260, candidates)

    def add(self, other: Allocation) -> Allocation:
        """Union of two allocations (replicates add up)."""
        todo(260, other)


@planned(260)
@dataclass(kw_only=True)
class CandidateInformation:
    """Lazy, memoised predictions / Jacobian rows per (model, parameter sample, candidate).

    Accessors compute on first use; `batch` prefetches the union of the criteria's
    `requires` in parallel (a hint: missing parts are computed lazily, never wrong).
    Several models (a mapping of (model, fit) or a `select.Selection`) add the
    model axis used by discrimination criteria.

    Attributes
    ----------
    candidates
        The candidate experiments
    models
        Names of the models (one unnamed model: `[""]`)
    model_weights
        Weight per model (Akaike weights of a `Selection` by default)
    sample_weights
        Weight per parameter sample, per model
    noise
        Measurement noise the information is weighted with
    prior
        Prior information matrix (wrt x wrt) added by FIM criteria, or None

    """

    candidates: list[Candidate]
    models: list[str]
    model_weights: pd.Series
    sample_weights: dict[str, pd.Series]
    noise: Noise
    wrt: list[str]
    variance_term: bool = True
    prior: pd.DataFrame | None = None
    _models: dict[str, AnyModel] = field(repr=False)
    _samples: dict[str, pd.DataFrame] = field(repr=False)
    _problems: dict[str, _Problem] = field(repr=False)
    _predictions: dict[_Key, pd.DataFrame] = field(default_factory=dict, repr=False)
    _jacobians: dict[_Key, pd.DataFrame] = field(default_factory=dict, repr=False)

    def _model_name(self, model_name: str | None) -> str:
        """`model_name`, or the only model's name (raises for several)."""
        todo(260, model_name, self.models)

    def parameters(self, model_name: str | None = None) -> pd.DataFrame:
        """Parameter samples (rows) of one model."""
        todo(260, self._samples[self._model_name(model_name)])

    def predictions(
        self, model_name: str | None = None, sample: int | None = None
    ) -> pd.DataFrame:
        """Predicted observables per (candidate, time, observable).

        One sample: rows (candidate, time), columns observables; all samples
        (`sample=None`) add a `sample` index level.
        """
        name = self._model_name(model_name)
        rows = [
            _predict(self._problems[name], self._models[name], pars, c)
            for _, pars in self._samples[name].iterrows()
            for c in self.candidates
        ]
        todo(260, rows, sample)

    def jacobian(
        self,
        model_name: str | None = None,
        sample: int | None = None,
        wrt: list[str] | None = None,
    ) -> pd.DataFrame:
        """Noise-weighted prediction Jacobian rows w.r.t. `wrt` (default: the design's `wrt`).

        Rows (candidate, time, observable) (+ `sample` for all samples),
        columns `wrt`; rows are scaled by the square root of the Fisher
        weights, so `J.T @ J` of selected rows is their information.
        """
        name = self._model_name(model_name)
        rows = [
            _jacobian_rows(
                self._problems[name],
                self._models[name],
                pars,
                c,
                wrt=wrt or self.wrt,
                noise=self.noise,
                variance_term=self.variance_term,
            )
            for _, pars in self._samples[name].iterrows()
            for c in self.candidates
        ]
        todo(260, rows, sample)

    def fisher(
        self, allocation: Allocation, sample: int = 0, model_name: str | None = None
    ) -> pd.DataFrame:
        """FIM of an allocation at one parameter sample (of one model if several).

        Excludes `prior`; FIM criteria add it.
        """
        jac = self.jacobian(model_name, sample)
        todo(260, _allocation_rows(jac, allocation))

    def target_jacobian(
        self,
        target: Prediction | Sequence[Prediction],
        sample: int = 0,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """Jacobian C of target predictions w.r.t. `wrt` (goal-oriented criteria)."""
        name = self._model_name(model_name)
        pars = self._samples[name].iloc[sample]
        targets = [target] if isinstance(target, Prediction) else list(target)
        rows = [
            self._problems[name].prediction_jacobian(
                t, self._models[name], pars.to_dict()
            )
            for t in targets
        ]
        todo(260, rows)

    def prefetch(self, requires: frozenset[Literal["predictions", "jacobian"]]) -> None:
        """Compute `"predictions"` / `"jacobian"` for every model and sample in parallel."""
        inputs = [
            ((m, i, c.name), (m, i, c))
            for m in self.models
            for i in range(len(self._samples[m]))
            for c in self.candidates
        ]
        out = parallelise(self._compute, inputs)
        todo(260, requires, out)

    def _compute(
        self, key: tuple[str, int, Candidate]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Predictions and Jacobian rows of one (model, sample, candidate)."""
        todo(260, key)


def information(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    variance_term: bool = True,
    runner: Any | None = None,
    transform: Transform | None = None,
) -> CandidateInformation:
    """Information rows of all candidates (and parameter samples), no data required.

    Parameters
    ----------
    model
        One model, a mapping of names to (model, fit) or a `select.Selection`
        (the model axis of discrimination designs)
    parameters
        Parameter values or samples: values / a fit (one sample), a DataFrame
        (one row per sample) or a `fit.Posterior` (weighted samples). None:
        the fits of a mapping / selection
    candidates
        Candidate experiments
    model_weights
        Weight per model (default: Akaike weights of a `Selection`, else equal)
    wrt
        Names the information is about: default the estimated parameters; any
        addressable name (e.g. correction weights of an augmented model)
    noise
        Measurement noise (`fit.Noise` or sigma); a candidate's `noise` wins
    variance_term
        Add the information of a prediction-dependent sigma (default True,
        unlike `identify.fisher_information`: designs choose where the
        relative noise is small)
    runner, transform
        As in `identify.fisher_information` (`"log"`: log-parameter scaling)

    """
    models = _as_models(model, parameters)
    weights = _model_weights(model, models, model_weights)
    names = wrt or _default_wrt(models)
    problems = {
        name: _Problem.data_free(m, runner=runner, transform=transform)
        for name, (m, _) in models.items()
    }
    todo(
        260,
        weights,
        names,
        problems,
        as_noise(1.0 if noise is None else noise),
        variance_term,
        candidates,
    )


def _as_models(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
) -> dict[str, tuple[AnyModel, pd.DataFrame]]:
    """Every model with its parameter samples (one row per sample)."""
    if isinstance(model, Selection):
        todo(260, {k: (c.model, c.best_pars) for k, c in model.candidates.items()})
    if isinstance(model, Mapping):
        todo(
            260,
            {k: (m, pd.DataFrame([start_values(f)])) for k, (m, f) in model.items()},
        )
    todo(260, _sample_axis(parameters))


def _sample_axis(
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Parameter samples (rows) and their weights from any parameter input."""
    todo(260, parameters)


def _model_weights(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | Selection,
    models: Mapping[str, tuple[AnyModel, pd.DataFrame]],
    model_weights: Mapping[str, float] | None,
) -> pd.Series:
    """Model weights: given, the Akaike weights of a selection, or equal."""
    if model_weights is None and isinstance(model, Selection):
        todo(260, model.table["weight"])
    todo(260, models, model_weights)


def _default_wrt(models: Mapping[str, tuple[AnyModel, pd.DataFrame]]) -> list[str]:
    """Estimated names: the columns of the parameter samples (union over models)."""
    todo(260, models)


def _settings_prediction(candidate: Candidate, observable: str) -> Prediction:
    """A candidate observable as an `identify.Prediction` (same settings, first time)."""
    times = list(candidate.times)
    todo(
        260,
        Prediction(
            observable,
            None if not times else float(times[0]),
            parameters=candidate.parameters,
            y0=candidate.y0,
            protocol=candidate.protocol,
            local=candidate.local,
            scenario=candidate.scenario,
        ),
    )


def _predict(
    problem: _Problem, model: AnyModel, pars: pd.Series, candidate: Candidate
) -> pd.DataFrame:
    """Predicted observables of one candidate at its times (rows time)."""
    preds = [
        problem.predict(
            _settings_prediction(candidate, o),
            model,
            pars.to_dict(),
            times=list(candidate.times),
        )
        for o in candidate.observables
    ]
    todo(260, preds)


def _jacobian_rows(
    problem: _Problem,
    model: AnyModel,
    pars: pd.Series,
    candidate: Candidate,
    *,
    wrt: list[str],
    noise: Noise,
    variance_term: bool,
) -> pd.DataFrame:
    """Rows (time, observable) of sqrt(w) * dy/dθ of one candidate.

    w = `Noise.fisher_weights` of the prediction (data-free), the candidate's
    own noise winning over `noise`.
    """
    cand_noise = noise if candidate.noise is None else as_noise(candidate.noise)
    prediction = _predict(problem, model, pars, candidate)
    weights = cand_noise.fisher_weights(prediction, variance_term=variance_term)
    # prediction_jacobian differentiates w.r.t. every value it gets: evaluate in
    # a model holding the whole sample, at the `wrt` values (sample or model)
    at_sample = _with_sample(model, pars)
    jac: list[Array] = [
        problem.prediction_jacobian(
            _settings_prediction(candidate, o),
            at_sample,
            _wrt_values(at_sample, wrt),
            times=list(candidate.times),
        )
        for o in candidate.observables
    ]
    todo(260, weights, jac)


def _with_sample(model: AnyModel, pars: pd.Series) -> AnyModel:
    """A copy of the model with every value of one parameter sample set."""
    todo(260, model, pars)


def _wrt_values(model: AnyModel, wrt: list[str]) -> dict[str, float]:
    """Current values of the `wrt` names in the model (parameters, initial values, weights)."""
    todo(260, model, wrt)


def _allocation_rows(jacobian: pd.DataFrame, allocation: Allocation) -> pd.DataFrame:
    """Jacobian rows of the selected samples, scaled by sqrt(replicates)."""
    todo(260, jacobian, allocation)
