# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Data-free prediction / Jacobian rows of candidate experiments (#260)."""

from __future__ import annotations

import hashlib
import math
import weakref
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import sympy

from mxlpy import fit
from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.design._candidate import _require_fixed, _times
from mxlpy.fit._gradient import _log_names
from mxlpy.fit._problem import Prediction, _Problem, start_values
from mxlpy.fit.abstract import _split_p0, check_linear_weights
from mxlpy.fit.losses import Noise, as_noise
from mxlpy.parallel import parallelise
from mxlpy.select import Selection

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mxlpy._hidden_states import HiddenStates
    from mxlpy.design._candidate import Candidate
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.types import AnyModel, Array

__all__ = ["Allocation", "CandidateInformation", "information"]

type _Key = tuple[str, int, str]
"""(model name, parameter sample, candidate name)."""

# Time label of the rows of a steady-state candidate
STEADY = math.inf


class _SimulationFailedError(ValueError):
    """The simulation of a candidate failed at a parameter sample."""


_AXES: weakref.WeakKeyDictionary[Candidate, tuple[pd.Index, pd.Index]] = (
    weakref.WeakKeyDictionary()
)


def _axes(candidate: Candidate) -> tuple[pd.Index, pd.Index]:
    """Time index and observable columns of a candidate's samples (cached)."""
    if (axes := _AXES.get(candidate)) is None:
        _require_fixed(candidate)
        times = _times(candidate)
        axes = (
            pd.Index(times if len(times) else [STEADY], name="time", dtype=float),
            pd.Index(list(candidate.observables), name="observable"),
        )
        _AXES[candidate] = axes
    return axes


def _grid(candidate: Candidate, value: float) -> pd.DataFrame:
    """Every (time, observable) sample of a candidate set to `value`."""
    index, columns = _axes(candidate)
    return pd.DataFrame(
        np.full((len(index), len(columns)), value, dtype=float),
        index=index,
        columns=columns,
    )


def _cell_hash(candidate: str, time: float, observable: str) -> int:
    """Stable 64-bit hash of a cell (independent of the process and its hash seed).

    Keys the common random numbers of the stochastic criteria, so a cell's
    noise doesn't depend on which other cells an allocation holds.
    """
    raw = f"{candidate}\0{float(time)!r}\0{observable}".encode()
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


def _cell_hashes(
    candidate: Candidate, times: Iterable[float], observables: Iterable[str]
) -> list[int]:
    """`_cell_hash` of the (time, observable) cells of a candidate, time-major.

    A candidate optimised from free times (`design.optimise`) keys a time by
    its index (the template's start time at that index), so the common
    random numbers stay fixed while the times move.
    """
    keys = {}
    if candidate._crn_times is not None:  # noqa: SLF001
        keys = dict(
            zip(
                _times(candidate).tolist(),
                candidate._crn_times,  # noqa: SLF001
                strict=True,
            )
        )
    observables = [str(o) for o in observables]
    return [
        _cell_hash(candidate.name, keys.get(float(t), float(t)), o)
        for t in times
        for o in observables
    ]


def _sample_count(allocation: Allocation) -> float:
    """Total number of samples of an allocation (replicates counted)."""
    return float(sum(s.to_numpy().sum() for s in allocation.samples.values()))


def _run_cost(candidate: Candidate, samples: pd.DataFrame) -> float:
    """Setup cost plus the cost of the replicates of one run of a candidate."""
    return candidate.setup_cost + candidate.sample_cost * float(
        samples.to_numpy().sum()
    )


def _aligned(samples: pd.DataFrame, candidate: Candidate) -> Array:
    """Replicates per (time, observable) row of the candidate's Jacobian, flat."""
    index, columns = _axes(candidate)
    if (samples.index is index or samples.index.equals(index)) and (
        samples.columns is columns or samples.columns.equals(columns)
    ):
        return samples.to_numpy(dtype=float).ravel()
    if unknown := sorted(set(samples.columns) - set(columns)):
        msg = f"Candidate {candidate.name!r} doesn't measure {unknown}"
        raise ValueError(msg)
    if unknown_t := sorted(set(samples.index) - set(index)):
        msg = f"Candidate {candidate.name!r} has no sampling times {unknown_t}"
        raise ValueError(msg)
    return (
        samples.reindex(index=index, columns=columns, fill_value=0.0)
        .to_numpy(dtype=float)
        .ravel()
    )


@dataclass(kw_only=True)
class Allocation:
    """Chosen candidates and, per candidate, the selected (time, observable) samples.

    Attributes
    ----------
    samples
        Per chosen candidate: replicates per sample, indexed by time with one
        column per observable (relaxed designs: non-negative weights). A
        steady-state candidate has the single time `inf`
    cost
        Setup plus sample costs of the chosen candidates

    """

    samples: dict[str, pd.DataFrame]
    cost: float

    @classmethod
    def whole(cls, candidates: Sequence[Candidate]) -> Allocation:
        """Every sample of every candidate once."""
        out = cls(samples={}, cost=0.0)
        for c in candidates:
            grid = _grid(c, 1.0)
            out = out.add(cls(samples={c.name: grid}, cost=_run_cost(c, grid)))
        return out

    def add(self, other: Allocation) -> Allocation:
        """Union of two allocations (replicates add up)."""
        samples = dict(self.samples)
        for name, s in other.samples.items():
            samples[name] = (
                s if name not in samples else samples[name].add(s, fill_value=0.0)
            )
        return Allocation(samples=samples, cost=self.cost + other.cost)


@dataclass(kw_only=True)
class CandidateInformation:
    """Lazy, memoised predictions / Jacobian rows per (model, parameter sample, candidate).

    Accessors compute on first use; `batch` prefetches the union of the criteria's
    `requires` in parallel (a hint: missing parts are computed lazily, never wrong).
    Several models (a mapping of (model, fit or posterior) or a
    `select.Selection`) add the model axis used by discrimination criteria.

    Jacobian columns of the `log_parameters` are derivatives w.r.t. their log10
    (`θ ln10 ∂y/∂θ`), as in `identify.fisher_information`.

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
    wrt
        Names the information is about
    variance_term
        Whether the information includes that of a prediction-dependent sigma
    prior
        Prior information matrix (wrt x wrt) added by FIM criteria, or None
    model_prior
        Several models: prior information per model (its own `wrt` names, in
        the design's units) used by the discrimination criteria; a model
        without an entry has no prior information
    log_parameters
        Names whose information is about their log10 (never the weights of
        a hidden-state block)
    failed
        Candidates whose simulation failed (at some parameter sample)

    """

    candidates: list[Candidate]
    models: list[str]
    model_weights: pd.Series
    sample_weights: dict[str, pd.Series]
    noise: Noise
    wrt: list[str]
    variance_term: bool = True
    prior: pd.DataFrame | None = None
    model_prior: dict[str, pd.DataFrame] = field(default_factory=dict)
    log_parameters: set[str] = field(default_factory=set)
    failed: list[str] = field(default_factory=list)
    _models: dict[str, AnyModel] = field(repr=False)
    _samples: dict[str, pd.DataFrame] = field(repr=False)
    _problems: dict[str, _Problem] = field(repr=False)
    _predictions: dict[_Key, pd.DataFrame] = field(default_factory=dict, repr=False)
    _jacobians: dict[_Key, pd.DataFrame] = field(default_factory=dict, repr=False)
    # Unweighted Jacobian rows (in the design's units), same keys as _jacobians
    _raw: dict[_Key, Array] = field(default_factory=dict, repr=False)
    # Criterion caches (e.g. the worst cases of RobustMaxMin)
    _cache: dict[Any, Any] = field(default_factory=dict, repr=False)
    # Predictions with the outputs of hidden-state blocks zeroed (#269):
    # (model, sample row, candidate, blocks) -> (time, observable)
    _references: dict[tuple[str, int, str, tuple[str, ...]], pd.DataFrame] = field(
        default_factory=dict, repr=False
    )
    # Outputs of corrections in the region experiments of `CorrectionDetection`
    # (`_misspecification._output_jacobians`), keyed by model, sample row, ...
    _outputs: dict[Any, Any] = field(default_factory=dict, repr=False)
    _targets: dict[
        tuple[str, int, tuple[int, ...]], tuple[list[Prediction], pd.DataFrame]
    ] = field(default_factory=dict, repr=False)
    # Per-sample views (`design._robust._at_sample`): model -> the row of the
    # shared caches that holds this view's only sample of the model
    _sample_rows: dict[str, int] = field(default_factory=dict, repr=False)

    def _row(self, model_name: str, sample: int) -> int:
        """Row of the caches holding `sample` of a model (translated in sample views)."""
        return self._sample_rows.get(model_name, sample)

    def _cache_key(self, key: _Key) -> _Key:
        return (key[0], self._row(key[0], key[1]), key[2])

    def _model_name(self, model_name: str | None) -> str:
        """`model_name`, or the only model's name (raises for several)."""
        if model_name is None:
            if len(self.models) > 1:
                msg = f"Several models ({self.models}): pass the model name"
                raise ValueError(msg)
            return self.models[0]
        if model_name not in self.models:
            msg = f"Unknown model {model_name!r}, the models are {self.models}"
            raise KeyError(msg)
        return model_name

    def _candidate(self, name: str) -> Candidate:
        for c in self.candidates:
            if c.name == name:
                return c
        msg = f"Unknown candidate {name!r}"
        raise KeyError(msg)

    def _wrt(self, model_name: str) -> list[str]:
        """The `wrt` names a model has (estimated or a model name), in `wrt` order.

        Rival models may have different parameters; each model's information
        is about its own names.
        """
        own = set(self._samples[model_name].columns) | _model_names(
            self._models[model_name]
        )
        return [k for k in self.wrt if k in own]

    def parameters(self, model_name: str | None = None) -> pd.DataFrame:
        """Parameter samples (rows) of one model."""
        return self._samples[self._model_name(model_name)]

    def _get(
        self, key: _Key, *, jacobian: bool
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Cached prediction (and Jacobian) of one key, computed if missing."""
        if key[2] in self.failed:
            msg = f"The simulation of candidate {key[2]!r} failed"
            raise _SimulationFailedError(msg)
        cached = self._cache_key(key)
        if cached not in self._predictions or (
            jacobian and cached not in self._jacobians
        ):
            self._store(cached, *self._compute(key, jacobian=jacobian))
        return self._predictions[cached], self._jacobians.get(cached)

    def _store(
        self,
        key: _Key,
        pred: pd.DataFrame,
        jac: pd.DataFrame | None,
        raw: Array | None = None,
    ) -> None:
        self._predictions[key] = pred
        if jac is not None:
            self._jacobians[key] = jac
        if raw is not None:
            self._raw[key] = raw

    def _raw_jacobian(self, model_name: str, sample: int, candidate: str) -> Array:
        """Unweighted rows dy/dθ (time, observable) x own `wrt` of one candidate.

        In the design's units (columns of log names are derivatives w.r.t.
        their log10), not scaled by the noise.
        """
        key = (model_name, sample, candidate)
        self._get(key, jacobian=True)
        return self._raw[self._cache_key(key)]

    def _reference_predictions(
        self, model_name: str, sample: int, candidate: str, blocks: Sequence[str]
    ) -> pd.DataFrame:
        """Predictions of a candidate with the outputs of hidden-state `blocks` zeroed.

        Rows time, columns the candidate's observables, as the cached
        predictions. Same parameter sample, with every term of the blocks
        zero: hidden-state blocks get the readout `W = 0`, Markovian ones
        zero weights and biases of the output layer (see
        `_zeroed_outputs`). The model without the corrections, the
        reference of `CorrectionDetection` (#269, reused by #270 / #271).
        One simulation per (model, sample, candidate, blocks), cached; raises
        `_SimulationFailedError` if it fails.
        """
        model_name, row, _ = self._cache_key((model_name, sample, candidate))
        key = (model_name, row, candidate, tuple(blocks))
        if (cached := self._references.get(key)) is not None:
            return cached
        if candidate in self.failed:
            msg = f"The simulation of candidate {candidate!r} failed"
            raise _SimulationFailedError(msg)
        c = self._candidate(candidate)
        model = self._models[model_name]
        zeros = _zeroed_outputs(model, blocks)
        pars = self._samples[model_name].iloc[sample]
        at_sample = _with_sample(model, pars).update_addressable(zeros)
        values = _evaluation_values(
            at_sample, pars, self._wrt(model_name), extra=_local_names(c)
        )
        try:
            pred = _predict(self._problems[model_name], at_sample, pd.Series(values), c)
        except _SimulationFailedError as e:
            msg = (
                f"The simulation of candidate {candidate!r} without the "
                f"corrections {list(blocks)} failed at parameter sample {sample}: {e}"
            )
            raise _SimulationFailedError(msg) from e
        self._references[key] = pred
        return pred

    def _view(self, samples: Mapping[str, pd.Series]) -> CandidateInformation:
        """The same design with other (single) parameter samples of some models.

        Shares models, problems, units and prior information. Starts with a
        copy of the other models' predictions and Jacobians (computed later
        in the view, they aren't written back); those of the replaced models
        are computed afresh. In a sample view (`_at_sample`) the kept models
        keep their translation to the parent's rows.
        """
        replaced = {
            m: pd.DataFrame([s.reindex(self._samples[m].columns)], dtype=float)
            for m, s in samples.items()
        }
        keep = [m for m in self.models if m not in replaced]

        def kept[T](cache: dict[_Key, T]) -> dict[_Key, T]:
            return {k: v for k, v in cache.items() if k[0] in keep}

        return replace(
            self,
            sample_weights={
                **self.sample_weights,
                **{m: pd.Series([1.0]) for m in replaced},
            },
            failed=list(self.failed),
            _samples={**self._samples, **replaced},
            _predictions=kept(self._predictions),
            _jacobians=kept(self._jacobians),
            _raw=kept(self._raw),
            _references={k: v for k, v in self._references.items() if k[0] in keep},
            _outputs={k: v for k, v in self._outputs.items() if k[0] in keep},
            _targets={},
            _cache={},
            _sample_rows={
                m: r for m, r in self._sample_rows.items() if m not in replaced
            },
        )

    def _n_samples(self, name: str) -> int:
        return len(self._samples[name])

    def predictions(
        self, model_name: str | None = None, sample: int | None = None
    ) -> pd.DataFrame:
        """Predicted observables per (candidate, time, observable).

        One sample: rows (candidate, time), columns observables; all samples
        (`sample=None`) add a `sample` index level.
        """
        name = self._model_name(model_name)
        samples = range(self._n_samples(name)) if sample is None else [sample]
        frames = {
            (i, c.name): self._get((name, i, c.name), jacobian=False)[0]
            for i in samples
            for c in self.candidates
            if c.name not in self.failed
        }
        out = pd.concat(frames, names=cast(Any, ["sample", "candidate"]))
        out.columns.name = "observable"
        return out.droplevel("sample") if sample is not None else out

    def jacobian(
        self,
        model_name: str | None = None,
        sample: int | None = None,
        wrt: list[str] | None = None,
    ) -> pd.DataFrame:
        """Noise-weighted prediction Jacobian rows w.r.t. `wrt`.

        Rows (candidate, time, observable) (+ `sample` for all samples),
        columns `wrt` (default: the design's `wrt` names the model has); rows
        are scaled by the square root of the Fisher weights, so `J.T @ J` of
        selected rows is their information.
        """
        name = self._model_name(model_name)
        own = self._wrt(name)
        samples = range(self._n_samples(name)) if sample is None else [sample]
        frames: dict[tuple[int, str], pd.DataFrame] = {}
        for i in samples:
            for c in self.candidates:
                if c.name in self.failed:
                    continue
                if wrt is None or list(wrt) == own:
                    jac = self._get((name, i, c.name), jacobian=True)[1]
                else:
                    jac = self._rows(name, i, c, list(wrt))
                frames[i, c.name] = cast(pd.DataFrame, jac)
        out = pd.concat(frames, names=cast(Any, ["sample", "candidate"]))
        return out.droplevel("sample") if sample is not None else out

    def _jacobian_array(self, model_name: str, sample: int, candidate: str) -> Array:
        jac = self._get((model_name, sample, candidate), jacobian=True)[1]
        return cast(pd.DataFrame, jac).to_numpy()

    def fisher(
        self, allocation: Allocation, sample: int = 0, model_name: str | None = None
    ) -> pd.DataFrame:
        """FIM of an allocation at one parameter sample (of one model if several).

        About the `wrt` names the model has. Excludes `prior`; FIM criteria
        add it.
        """
        own = self._wrt(self._model_name(model_name))
        return pd.DataFrame(
            self._fisher(allocation, sample, model_name), index=own, columns=own
        )

    def _fisher(
        self, allocation: Allocation, sample: int = 0, model_name: str | None = None
    ) -> Array:
        """`fisher` as an array (the selection's hot path)."""
        name = self._model_name(model_name)
        p = len(self._wrt(name))
        out = np.zeros((p, p))
        for cname, samples in allocation.samples.items():
            r = _aligned(samples, self._candidate(cname))
            if not r.any():
                continue
            j = self._jacobian_array(name, sample, cname)
            out += j.T @ (r[:, None] * j)
        return out

    def target_jacobian(
        self,
        target: Prediction | Sequence[Prediction],
        sample: int = 0,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """Jacobian C of target predictions w.r.t. the model's `wrt` (goal-oriented criteria).

        One row per target, in the units of `jacobian` (log10 for
        `log_parameters`).
        """
        name = self._model_name(model_name)
        targets = [target] if isinstance(target, Prediction) else list(target)
        key = (name, self._row(name, sample), tuple(id(t) for t in targets))
        if (cached := self._targets.get(key)) is not None and all(
            a is b for a, b in zip(cached[0], targets, strict=True)
        ):
            return cached[1]
        pars = self._samples[name].iloc[sample]
        at_sample = _with_sample(self._models[name], pars)
        problem = replace(self._problems[name], model=at_sample)
        own = self._wrt(name)
        local = tuple(v for t in targets for v in (t.local or {}).values())
        values = _evaluation_values(at_sample, pars, own, extra=local)
        factors = _unit_factors(values, own, self.log_parameters)
        rows = []
        for t in targets:
            jac = problem.prediction_jacobian(t, problem.condition(t), values)
            rows.append(jac[0, : len(own)] * factors)
        out = pd.DataFrame(
            np.vstack(rows),
            index=pd.Index([t.target for t in targets], name="target"),
            columns=own,
        )
        # Holding the targets keeps their ids from being reused
        self._targets[key] = (targets, out)
        return out

    def target_predictions(
        self,
        target: Prediction | Sequence[Prediction],
        sample: int | None = None,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """Values of target predictions per parameter sample (goal-oriented Bayesian criteria).

        Rows are the parameter samples (all, or only `sample`), one column
        per target. One simulation per sample and target, cached like
        `target_jacobian`. Raises if a target can't be simulated at a sample.
        """
        name = self._model_name(model_name)
        targets = [target] if isinstance(target, Prediction) else list(target)
        key = ("target-predictions", name, tuple(id(t) for t in targets))
        cached = self._cache.get(key)
        if cached is None or not all(
            a is b for a, b in zip(cached[0], targets, strict=True)
        ):
            # Holding the targets keeps their ids from being reused
            cached = (targets, {})
            self._cache[key] = cached
        values: dict[int, Array] = cached[1]
        samples = range(self._n_samples(name)) if sample is None else [sample]
        rows = []
        for i in samples:
            row = self._row(name, i)
            if row not in values:
                values[row] = self._target_values(name, i, targets)
            rows.append(values[row])
        return pd.DataFrame(
            np.vstack(rows),
            index=pd.Index(list(samples), name="sample"),
            columns=pd.Index([t.target for t in targets], name="target"),
        )

    def _target_values(
        self, name: str, sample: int, targets: Sequence[Prediction]
    ) -> Array:
        """Target predictions at one parameter sample of a model."""
        pars = self._samples[name].iloc[sample]
        at_sample = _with_sample(self._models[name], pars)
        problem = replace(self._problems[name], model=at_sample)
        local = tuple(v for t in targets for v in (t.local or {}).values())
        values = _evaluation_values(at_sample, pars, self._wrt(name), extra=local)
        out = np.empty(len(targets))
        for j, t in enumerate(targets):
            try:
                pred = problem.predict(t, problem.condition(t), values)
            except ArithmeticError as e:
                msg = (
                    f"The target {t.target!r} failed at parameter sample {sample}: {e}"
                )
                raise ValueError(msg) from e
            if pred is None:
                msg = f"The target {t.target!r} failed at parameter sample {sample}"
                raise ValueError(msg)
            out[j] = float(np.asarray(pred, dtype=float).ravel()[0])
        return out

    def prefetch(self, requires: frozenset[Literal["predictions", "jacobian"]]) -> None:
        """Compute `"predictions"` / `"jacobian"` for every model and sample in parallel.

        Candidates whose simulation fails are added to `failed`.
        """
        if not requires:
            return
        jacobian = "jacobian" in requires
        inputs: list[tuple[_Key, _Key]] = []
        for m in self.models:
            for i in range(self._n_samples(m)):
                for c in self.candidates:
                    key = (m, i, c.name)
                    cached = self._cache_key(key)
                    if c.name not in self.failed and (
                        cached not in self._predictions
                        or (jacobian and cached not in self._jacobians)
                    ):
                        inputs.append((key, key))
        if not inputs:
            return
        out = parallelise(
            partial(_task, self, jacobian=jacobian),
            inputs,
            parallel=len(inputs) > 1,
            disable_tqdm=True,
        )
        for key, result in out:
            if result is None:
                if key[2] not in self.failed:
                    self.failed.append(key[2])
                continue
            self._store(self._cache_key(key), *result)

    def _compute(
        self, key: _Key, *, jacobian: bool = True
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, Array | None]:
        """Predictions and Jacobian rows of one (model, sample, candidate)."""
        name, i, cname = key
        candidate = self._candidate(cname)
        pars = self._samples[name].iloc[i]
        if not jacobian:
            at_sample = _with_sample(self._models[name], pars)
            values = _evaluation_values(
                at_sample, pars, self._wrt(name), extra=_local_names(candidate)
            )
            pred = _predict(
                self._problems[name], at_sample, pd.Series(values), candidate
            )
            return pred, None, None
        return _jacobian_rows(
            self._problems[name],
            self._models[name],
            pars,
            candidate,
            wrt=self._wrt(name),
            noise=self.noise,
            variance_term=self.variance_term,
            log=self.log_parameters,
        )

    def _rows(
        self, name: str, i: int, candidate: Candidate, wrt: list[str]
    ) -> pd.DataFrame:
        """Jacobian rows w.r.t. other names than the design's (not cached)."""
        _, jac, _ = _jacobian_rows(
            self._problems[name],
            self._models[name],
            self._samples[name].iloc[i],
            candidate,
            wrt=wrt,
            noise=self.noise,
            variance_term=self.variance_term,
            log=self.log_parameters & set(wrt),
        )
        return jac


def _task(
    info: CandidateInformation, key: _Key, *, jacobian: bool
) -> tuple[pd.DataFrame, pd.DataFrame | None, Array | None] | None:
    """`_compute` of one key, None if the simulation fails."""
    try:
        return info._compute(key, jacobian=jacobian)  # noqa: SLF001
    except _SimulationFailedError:
        return None


def information(
    model: AnyModel
    | Mapping[str, tuple[AnyModel, fit.Fit | fit.Posterior]]
    | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    variance_term: bool = True,
    runner: Any | None = None,
    transform: Transform | None = "log",
) -> CandidateInformation:
    """Information rows of all candidates (and parameter samples), no data required.

    Nothing is simulated here: rows are computed on first use (or by
    `CandidateInformation.prefetch`, in parallel).

    Parameters
    ----------
    model
        One model, a mapping of names to (model, fit) or a `select.Selection`
        (the model axis of discrimination designs). In a mapping a model may
        take a `fit.Posterior` (e.g. an `SmcResult`) instead of a fit: its
        weighted samples (for `ModelEig` / `PredictiveDivergence`; local
        criteria then need `design.Expected`)
    parameters
        Parameter values or samples: values / a fit (one sample), a DataFrame
        (one row per sample) or a `fit.Posterior` (weighted samples). None:
        the fits of a mapping / selection
    candidates
        Candidate experiments (unique names)
    model_weights
        Weight per model (default: Akaike weights of a `Selection`, else equal)
    wrt
        Names the information is about: default the estimated parameters; any
        addressable name (e.g. correction weights of an augmented model)
    noise
        Measurement noise (`fit.Noise` or sigma, default 1); a candidate's
        `noise` wins
    variance_term
        Add the information of a prediction-dependent sigma (default True,
        unlike `identify.fisher_information`: designs choose where the
        relative noise is small)
    runner
        As in `identify.fisher_information`
    transform
        `"log"` (default): information about log10 parameters, like
        `identify.fisher_information(transform="log")`, for every `wrt` name
        whose nominal value (first sample) is positive; others stay linear.
        `"linear"` / None: natural units. A mapping sets it per name (`"log"`
        then needs a positive value). The weights of hidden-state blocks
        always stay linear (a mapping can't set them to `"log"`)

    """
    unique = _unique(candidates)
    for c in unique:
        _require_fixed(c)
    axes = _as_models(model, parameters)
    models = {k: (m, samples) for k, (m, samples, _) in axes.items()}
    if len(models) > 1:
        _check_rivals({k: m for k, (m, _) in models.items()}, unique)
    weights = _model_weights(model, models, model_weights)
    names = wrt or _default_wrt(models)
    if len(set(names)) != len(names):
        msg = f"wrt lists a name twice: {names}"
        raise ValueError(msg)
    nominal = _nominal(models, names)
    # Network weights are sign-random: never about their log10
    network = check_linear_weights([m for m, _ in models.values()], transform)
    problems = {
        name: _Problem.data_free(m, runner=runner, transform=transform)
        for name, (m, _) in models.items()
    }
    sample_weights = {k: w for k, (_, _, w) in axes.items()}
    return CandidateInformation(
        candidates=unique,
        models=list(models),
        model_weights=weights,
        sample_weights=sample_weights,
        noise=as_noise(1.0 if noise is None else noise),
        wrt=list(names),
        variance_term=variance_term,
        log_parameters=_log_parameters(nominal, transform) - network,
        _models={name: problems[name].model for name in models},
        _samples={name: s for name, (_, s) in models.items()},
        _problems=problems,
    )


def _unique(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Candidates without repeats of the same object; raises for clashing names."""
    out: dict[str, Candidate] = {}
    for c in candidates:
        if c.name in out and out[c.name] is not c:
            msg = f"Two different candidates are named {c.name!r}"
            raise ValueError(msg)
        out[c.name] = c
    if not out:
        msg = "No candidates"
        raise ValueError(msg)
    return list(out.values())


def _check_rivals(
    models: Mapping[str, AnyModel], candidates: Sequence[Candidate]
) -> None:
    """Raise if a candidate measures or sets a name some rival model doesn't have."""
    problems = []
    for name, m in models.items():
        ids = set(m.ids)
        addressable = set(m.get_addressable_names())
        variables = (
            set()
            if isinstance(m, SteadyStateModelBuilder)
            else set(m.get_variable_names())
        )
        for c in candidates:
            missing = sorted(
                {o for o in c.observables if o not in ids}
                | {k for k in (c.parameters or {}) if k not in addressable}
                | {k for k in (c.local or {}) if k not in addressable}
                | {k for k in (c.y0 or {}) if k not in variables}
            )
            if missing:
                problems.append(
                    f"model {name!r} lacks {missing} of candidate {c.name!r}"
                )
    if problems:
        msg = "Every rival model needs the names of every candidate: " + "; ".join(
            problems
        )
        raise ValueError(msg)


def _as_models(
    model: AnyModel
    | Mapping[str, tuple[AnyModel, fit.Fit | fit.Posterior]]
    | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
) -> dict[str, tuple[AnyModel, pd.DataFrame, pd.Series]]:
    """Every model with its parameter samples (one row per sample) and their weights.

    Rival models in a mapping take a fit (one sample) or a `fit.Posterior`
    (its weighted samples, e.g. an `SmcResult`).
    """
    if isinstance(model, Selection | Mapping) and parameters is not None:
        msg = (
            "Several models take their parameters from their fits; pass parameters=None"
        )
        raise ValueError(msg)
    if isinstance(model, Selection):
        return {
            k: (
                c.model,
                pd.DataFrame([dict(c.best_pars)], dtype=float),
                pd.Series([1.0]),
            )
            for k, c in model.candidates.items()
        }
    if isinstance(model, Mapping):
        rivals = cast("Mapping[str, tuple[Any, fit.Fit | fit.Posterior]]", model)
        return {k: (m, *_sample_axis(f)) for k, (m, f) in rivals.items()}
    if parameters is None:
        msg = "Pass the parameter values (or samples) of the model"
        raise ValueError(msg)
    return {"": (model, *_sample_axis(parameters))}


def _sample_axis(
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Parameter samples (rows) and their weights from any parameter input."""
    if parameters is None:
        msg = "Pass the parameter values (or samples)"
        raise ValueError(msg)
    if isinstance(parameters, fit.Fit | Mapping):
        samples = pd.DataFrame([start_values(parameters)], dtype=float)
        weights = pd.Series([1.0])
    elif isinstance(parameters, pd.DataFrame):
        samples = parameters.astype(float).reset_index(drop=True)
        weights = pd.Series(np.full(len(samples), 1 / max(len(samples), 1)))
    else:
        samples = parameters.samples().astype(float)
        weights = parameters.weights().reindex(samples.index).astype(float)
        samples = samples.reset_index(drop=True)
        weights = weights.reset_index(drop=True)
    if samples.empty or len(samples.columns) == 0:
        msg = "No parameter samples"
        raise ValueError(msg)
    if not np.isfinite(samples.to_numpy()).all():
        msg = "Parameter samples must be finite"
        raise ValueError(msg)
    w = weights.to_numpy()
    if not (np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0):
        msg = "Sample weights must be finite, non-negative and not all zero"
        raise ValueError(msg)
    return samples, weights / w.sum()


def _model_weights(
    model: AnyModel
    | Mapping[str, tuple[AnyModel, fit.Fit | fit.Posterior]]
    | Selection,
    models: Mapping[str, tuple[AnyModel, pd.DataFrame]],
    model_weights: Mapping[str, float] | None,
) -> pd.Series:
    """Model weights: given, the Akaike weights of a selection, or equal."""
    names = list(models)
    if model_weights is None and isinstance(model, Selection):
        table = model.table
        if "weight" in table.columns:
            w = cast(pd.Series, table["weight"]).reindex(names).fillna(0.0)
        else:
            w = pd.Series(1.0, index=names)
    elif model_weights is None:
        w = pd.Series(1.0, index=names)
    else:
        if set(model_weights) != set(names):
            msg = f"model_weights need a weight for every model {names}"
            raise ValueError(msg)
        w = pd.Series({k: float(model_weights[k]) for k in names})
    values = w.to_numpy(dtype=float)
    if not (np.isfinite(values).all() and (values >= 0).all() and values.sum() > 0):
        msg = "Model weights must be finite, non-negative and not all zero"
        raise ValueError(msg)
    return (w / values.sum()).rename("weight")


def _default_wrt(models: Mapping[str, tuple[AnyModel, pd.DataFrame]]) -> list[str]:
    """Estimated names: the columns of the parameter samples (union over models)."""
    out: dict[str, None] = {}
    for _, samples in models.values():
        out |= dict.fromkeys(samples.columns)
    return list(out)


def _nominal(
    models: Mapping[str, tuple[AnyModel, pd.DataFrame]], wrt: Sequence[str]
) -> dict[str, float]:
    """Nominal value of every `wrt` name: first sample, else the model's value."""
    out: dict[str, float] = {}
    for name in wrt:
        for model, samples in models.values():
            if name in samples.columns:
                out[name] = float(samples[name].iloc[0])
                break
            if name in (values := _wrt_values(model, [name])):
                out[name] = values[name]
                break
        else:
            msg = f"{name!r} is neither estimated (in the parameters) nor a name of the model"
            raise ValueError(msg)
    return out


def _log_parameters(
    nominal: Mapping[str, float], transform: Transform | None
) -> set[str]:
    """Names whose information is about their log10 (decided once, at the nominal values)."""
    if transform is None or transform == "linear":
        return set()
    if transform == "log":
        return {k for k, v in nominal.items() if v > 0}
    if isinstance(transform, str):
        msg = f"transform must be 'log', 'linear', None or a mapping, not {transform!r}"
        raise TypeError(msg)
    return _log_names(dict(nominal), transform)


def _unit_factors(
    values: Mapping[str, float], wrt: Sequence[str], log: set[str]
) -> Array:
    """Column factors θ ln10 of log names (1 for linear ones) at `values`."""
    if bad := sorted(k for k in wrt if k in log and values[k] <= 0):
        msg = f"Log units need positive values, a parameter sample has {bad} <= 0"
        raise ValueError(msg)
    return np.array([values[k] * math.log(10) if k in log else 1.0 for k in wrt])


def _settings_prediction(candidate: Candidate, observable: str) -> Prediction:
    """A candidate observable as an `identify.Prediction` (same settings, first time)."""
    times = list(_times(candidate))
    return Prediction(
        observable,
        None if not times else float(times[0]),
        parameters=cast("Mapping[str, float] | None", candidate.parameters),
        y0=cast("Mapping[str, float] | None", candidate.y0),
        protocol=candidate.protocol,
        local=candidate.local,
        scenario=candidate.scenario,
    )


def _local_names(candidate: Candidate) -> tuple[str, ...]:
    """Estimated names a candidate's condition-specific parameters read."""
    return tuple((candidate.local or {}).values())


def _evaluation_values(
    model: AnyModel, pars: pd.Series, wrt: Sequence[str], *, extra: Sequence[str]
) -> dict[str, float]:
    """Values the predictions are evaluated (and differentiated) at.

    `wrt` (from the model holding the sample, else the sample, e.g.
    condition-specific names) first, then the `extra` names of the sample.
    """
    in_model = _wrt_values(model, list(wrt))
    out: dict[str, float] = {}
    for k in [*wrt, *(e for e in extra if e not in wrt)]:
        if k in in_model:
            out[k] = in_model[k]
        elif k in pars.index:
            out[k] = float(pars.loc[k])
        else:
            msg = f"{k!r} is neither in the parameter samples nor a name of the model"
            raise ValueError(msg)
    return out


def _predict(
    problem: _Problem, model: AnyModel, pars: pd.Series, candidate: Candidate
) -> pd.DataFrame:
    """Predicted observables of one candidate at its times (rows time).

    `model` holds the parameter sample, `pars` are the values the
    prediction is evaluated at (see `_evaluation_values`).
    """
    times = list(_times(candidate))
    at = replace(problem, model=model)
    values = {str(k): float(v) for k, v in pars.items()}
    columns = {}
    for o in candidate.observables:
        prediction = _settings_prediction(candidate, o)
        try:
            pred = at.predict(prediction, at.condition(prediction), values, times=times)
        except ArithmeticError as e:
            msg = f"The simulation of candidate {candidate.name!r} failed: {e}"
            raise _SimulationFailedError(msg) from e
        if pred is None:
            msg = f"The simulation of candidate {candidate.name!r} failed"
            raise _SimulationFailedError(msg)
        columns[o] = np.asarray(pred, dtype=float)[: max(len(times), 1)]
    return pd.DataFrame(
        columns,
        index=pd.Index(times or [STEADY], name="time", dtype=float),
    ).rename_axis(columns="observable")


def _jacobian_rows(
    problem: _Problem,
    model: AnyModel,
    pars: pd.Series,
    candidate: Candidate,
    *,
    wrt: list[str],
    noise: Noise,
    variance_term: bool,
    log: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, Array]:
    """Prediction, rows (time, observable) of sqrt(w) * dy/dθ and the unweighted dy/dθ.

    w = `Noise.fisher_weights` of the prediction (data-free), the candidate's
    own noise winning over `noise`. Columns of `log` names are derivatives
    w.r.t. their log10 (in both row sets).
    """
    cand_noise = noise if candidate.noise is None else as_noise(candidate.noise)
    # prediction_jacobian differentiates w.r.t. every value it gets: evaluate in
    # a model holding the whole sample, at the `wrt` values (sample or model),
    # plus the estimated names the candidate's condition-specific parameters read
    at_sample = _with_sample(model, pars)
    values = _evaluation_values(at_sample, pars, wrt, extra=_local_names(candidate))
    prediction = _predict(problem, at_sample, pd.Series(values), candidate)
    weights = cand_noise.fisher_weights(prediction, variance_term=variance_term)
    times = list(_times(candidate))
    at = replace(problem, model=at_sample)
    jac: list[Array] = []
    for o in candidate.observables:
        p = _settings_prediction(candidate, o)
        jac.append(
            at.prediction_jacobian(p, at.condition(p), values, times=times)[
                :, : len(wrt)
            ]
        )
    # (time, observable, wrt), rows in the order of the allocation grid
    rows = np.stack(jac, axis=1)
    if not np.isfinite(rows).all():
        msg = f"The sensitivities of candidate {candidate.name!r} aren't finite"
        raise _SimulationFailedError(msg)
    scale = np.sqrt(weights.to_numpy(dtype=float))[:, :, None]
    factors = _unit_factors(values, wrt, log)
    flat = (rows * scale).reshape(-1, len(wrt)) * factors
    raw = rows.reshape(-1, len(wrt)) * factors
    index = pd.MultiIndex.from_product(
        [prediction.index, list(candidate.observables)], names=["time", "observable"]
    )
    return prediction, pd.DataFrame(flat, index=index, columns=list(wrt)), raw


def _with_sample(model: AnyModel, pars: pd.Series) -> AnyModel:
    """A copy of the model with every value of one parameter sample set.

    Names of the sample that aren't model names (condition-specific
    estimates) are left out.
    """
    out = deepcopy(model)
    known = {str(k): float(v) for k, v in pars.items() if k in _model_names(out)}
    p_names, v_names = _split_p0(out, known)
    if p_names:
        out.update_addressable({k: known[k] for k in p_names})
    if v_names and not isinstance(out, SteadyStateModelBuilder):
        out.update_variables({k: known[k] for k in v_names})
    return out


def _model_names(model: AnyModel) -> set[str]:
    names = set(model.get_addressable_names())
    if not isinstance(model, SteadyStateModelBuilder):
        names |= set(model.get_variable_names())
    return names


def _wrt_values(model: AnyModel, wrt: list[str]) -> dict[str, float]:
    """Current values of the `wrt` names in the model (parameters, initial values, weights).

    Names the model doesn't have are left out.
    """
    values: dict[str, Any] = dict(model.get_addressable_values())
    if not isinstance(model, SteadyStateModelBuilder):
        values |= model.get_initial_conditions()
    return {k: float(values[k]) for k in wrt if k in values}


def _hidden_state_blocks(model: AnyModel) -> dict[str, HiddenStates]:
    """The model's hidden-state blocks by name (not copied), none for steady-state models."""
    if isinstance(model, SteadyStateModelBuilder):
        return {}
    return model.get_raw_hidden_states(as_copy=False)


def _zeroed_outputs(model: AnyModel, blocks: Sequence[str]) -> dict[str, float]:
    """Weights (zero) that make every term of `blocks` zero, exactly.

    A block with hidden states: its readout `W` (the states don't feed the
    targets). A Markovian block: weights and biases of its output layer,
    whose activation must have f(0) = 0 (linear, tanh, relu). The mechanism
    must be a preset (`"additive"` / `"relative"`), where a zero term leaves
    its target unchanged. Raises ValueError otherwise.
    """
    raw = _hidden_state_blocks(model)
    out: dict[str, float] = {}
    for name in blocks:
        if (block := raw.get(name)) is None:
            msg = f"The model has no hidden-state block {name!r}"
            raise ValueError(msg)
        if block.mechanism.name is None:
            msg = (
                f"The block {name!r} has a custom mechanism: only 'additive' and "
                "'relative' corrections vanish with a zero term"
            )
            raise ValueError(msg)
        if block.n_hidden > 0:
            out |= dict.fromkeys(block.readout_names(name), 0.0)
            continue
        last = len(block.layers) - 1
        at_zero = sympy.simplify(block.layers[last].apply(sympy.Integer(0)))
        if at_zero != 0:
            msg = (
                f"The output activation {block.layers[last].activation!r} of the "
                f"block {name!r} isn't zero at zero ({at_zero}), so zero weights "
                "don't remove the correction; use a linear or tanh output layer"
            )
            raise ValueError(msg)
        w, b = block.weights[last], block.biases[last]
        out |= {
            k: 0.0
            for k, (array, _) in block._weight_slots(name).items()  # noqa: SLF001
            if array is w or array is b
        }
    return out


def _allocation_rows(jacobian: pd.DataFrame, allocation: Allocation) -> pd.DataFrame:
    """Jacobian rows of the selected samples, scaled by sqrt(replicates).

    `jacobian` has rows (candidate, time, observable), as
    `CandidateInformation.jacobian` of one sample.
    """
    frames = []
    for name, samples in allocation.samples.items():
        rows = cast(
            pd.DataFrame, jacobian.xs(name, level="candidate", drop_level=False)
        )
        lookup = samples.to_dict()
        r = pd.Series(
            [
                float(lookup.get(o, {}).get(t, 0.0))
                for t, o in zip(
                    rows.index.get_level_values("time"),
                    rows.index.get_level_values("observable"),
                    strict=True,
                )
            ]
        )
        keep = r.to_numpy() > 0
        frames.append(rows[keep] * np.sqrt(r.to_numpy()[keep])[:, None])
    if not frames:
        return jacobian.iloc[:0]
    return pd.concat(frames)
