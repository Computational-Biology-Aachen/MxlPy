# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Stochastic-gradient EIG bound (PCE) and deep adaptive design (experimental) (#271).

`Pce` is the prior contrastive estimation lower bound of Foster et al.
(2020) on the weighted parameter samples of the design (e.g. an
`SmcResult`) and their cached predictions, with the conventions of the
nested-MC `Eig` (outcomes, detection limits, common random numbers; see
`design._bayesian`). `design.optimise` differentiates it analytically
(`_pce_gradient`).

`train_policy` fits a deep adaptive design policy (Foster et al. 2021): a
numpy MLP from the history of (design, outcome) pairs to the next design,
trained on the sequential PCE bound by Adam, with gradients through the
simulations of every rollout (`adjoint_sensitivities` pullbacks for free
initial values, parameters, protocol cells and step durations, finite
differences on the same simulation for free times).

References
----------
- Prior contrastive estimation: Foster, Jankowiak, O'Meara, Teh & Rainforth (2020). A
  unified stochastic gradient approach to designing Bayesian-optimal experiments.
  AISTATS. https://arxiv.org/abs/1911.00294
- Deep adaptive design: Foster, Ivanova, Malik & Rainforth (2021). Deep adaptive design:
  amortizing sequential Bayesian experimental design. ICML.
  https://arxiv.org/abs/2103.02438
- Adam: Kingma & Ba (2015). Adam: a method for stochastic optimization. ICLR.
  https://arxiv.org/abs/1412.6980
"""

from __future__ import annotations

import contextlib
import math
import re
import warnings
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from scipy.special import expit, log_ndtr

from mxlpy.adjoint_sensitivities import (
    AdjointSensitivities,
    Pullback,
    protocol_time_course_pullback,
    scenario_pullback,
    time_course_pullback,
)
from mxlpy.analysis._model import Ids, apply_edits
from mxlpy.design._bayesian import (
    _LOG_2PI,
    _cell_limits,
    _cell_log_density,
    _Cells,
    _cells,
    _check_sizes,
    _log_likelihood_own,
    _logsumexp,
    _multinomial,
    _noise,
    _random_seed,
    _row_ids,
    _value_se,
)
from mxlpy.design._candidate import _require_fixed, _times
from mxlpy.design._continuous import (
    _TIME_FLOOR,
    _Block,
    _blocks,
    _start_values,
    _time_steps,
    _unit,
    _values,
    _with_values,
)
from mxlpy.design._discrimination import _signature
from mxlpy.design._free import Free, _free_paths
from mxlpy.design._information import (
    Allocation,
    _SimulationFailedError,
    _with_sample,
    _wrt_values,
    information,
)
from mxlpy.design._select import _PACKAGE
from mxlpy.fit.abstract import _split_p0
from mxlpy.fit.losses import Noise, as_noise
from mxlpy.runners import default_runner
from mxlpy.simulation import _align_time
from mxlpy.simulator import _normalise_protocol_index
from mxlpy.types import Result

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from mxlpy.analysis._spec import Scenario, Value
    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import CandidateInformation
    from mxlpy.distributions import Prior
    from mxlpy.types import Array, DynamicModel

__all__ = ["Pce", "Policy", "train_policy"]

type _Bound = Literal["sPCE", "sNMC"]

# Pce._saturated: margin (nats) below the cap log(L + 1) that already counts as saturated
_CAP_MARGIN = math.log(2)
# Policy network: hidden width, embedding size
_HIDDEN = 32
_EMBEDDING = 16
# Adam (Kingma & Ba 2015); the learning rate decays exponentially to this fraction
_LR = 1e-3
_LR_FINAL = 0.1
_BETAS = (0.9, 0.999)
_EPS = 1e-8
# Prior draws of the outcome standardisation at initialisation
_N_STANDARDISE = 64
# Clipping of the initial output (scaled start values) away from 0 and 1
_U_CLIP = 1e-6
# Training: fraction of failed rollouts in a step that raises; overall that warns;
# fraction of skipped (non-finite) steps that raises
_MAX_DROPPED_STEP = 0.5
_WARN_DROPPED = 0.01
_MAX_SKIPPED = 0.1
# Policy.__call__: relative tolerance of an outcome's times against the round's times
_TIME_RTOL = 1e-9
# Protocol step ends are rounded to nanoseconds: absolute tolerance (s) of a
# duration read back from them and of a time on an end
_DURATION_TOL = 1e-8
# _pce_gradient: relative agreement of a pullback's simulation with the cached predictions
_REPRODUCE_RTOL = 1e-4


###############################################################################
# PCE bound
###############################################################################


@dataclass(kw_only=True)
class Pce:
    """Prior contrastive estimation lower bound on the EIG (Foster et al. 2020), in nats.

    The parameter samples of the design (`parameters=`, e.g. an
    `SmcResult`, weighted) are the prior. For outer draws θ0_n and outcomes
    y_n simulated from them (with the conventions of `Eig`: multinomial
    draws from the weighted samples, the design's noise, censoring at
    detection limits, common random numbers), and L = `n_contrastive`
    contrastive samples θ_nl drawn independently per outer draw (also
    multinomially by weight), the estimate is

        mean_n [log p(y_n | θ0_n) - log (p(y_n | θ0_n) + Σ_l p(y_n | θ_nl)) / (L + 1)]

    Every term is at most log(L + 1), so the bound can't exceed that cap:
    choose L well above exp(expected EIG). `score_se` gives the Monte Carlo
    standard error of the outer draws; `Design.table` shows it (`se`),
    whether a candidate is tied with the best one (`tied`) and whether the
    estimate is saturated (`saturated`: within log 2 of the cap, or above
    log(ESS) of the distinct parameter samples; a heuristic margin).

    On a cached cloud, `Pce` is a downward-biased (it is a lower bound),
    cheaper (L much smaller than the number of samples) relative of `Eig`.
    Its point is an analytic gradient w.r.t. the design variables
    (`design.optimise` uses it for every free variable; see `optimise`) and sampled priors (`train_policy`).
    Experimental.

    Parameters
    ----------
    n_outer
        Outer (outcome) draws
    n_contrastive
        Contrastive samples L per outer draw
    seed
        Seed of the common random numbers, drawn once if None

    """

    n_outer: int = 200
    n_contrastive: int = 200
    seed: int | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=True, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the sample sizes and fix the seed."""
        _check_sizes(self.n_outer)
        if self.n_contrastive < 1:
            msg = f"n_contrastive has to be at least 1, got {self.n_contrastive}"
            raise ValueError(msg)
        if self.seed is None:
            self.seed = _random_seed()

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """The bound in nats."""
        return self.score_se(info, allocation)[0]

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """The bound and its Monte Carlo standard error."""
        rng = np.random.default_rng([cast("int", self.seed), 3])
        return _contrastive_bound(self, info, allocation, rng)

    def _outer_terms(
        self, info: CandidateInformation, allocation: Allocation
    ) -> list[tuple[float, Array]]:
        """Per-outer-draw terms (one stratum) of the estimate."""
        return [(1.0, _pce_draws(self, info, allocation).terms)]

    def _saturated(self, info: CandidateInformation, allocation: Allocation) -> bool:
        """Whether the estimate is close to log(L + 1) or above log(ESS) of the samples."""
        draws = _pce_draws(self, info, allocation)
        if draws.cells is None:
            return False
        value = float(np.mean(draws.terms))
        cap = math.log(self.n_contrastive + 1) - _CAP_MARGIN
        return value >= min(cap, draws.log_ess)


@dataclass(frozen=True)
class _PceDraws:
    """Draws and terms of one `Pce` estimate (`cells` None: nothing allocated).

    `outer` (n_outer) and `contrastive` (n_outer x L) are sample indices,
    `z` the standard normal noise and `y` the (censored) outcomes
    (n_outer x cells).
    """

    terms: Array
    log_ess: float
    cells: _Cells | None = None
    outer: NDArray[np.intp] | None = None
    contrastive: NDArray[np.intp] | None = None
    z: Array | None = None
    y: Array | None = None


def _contrastive_bound(
    criterion: Pce,
    info: CandidateInformation,
    allocation: Allocation,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """PCE estimate and its standard error over the parameter samples of `info`."""
    return _value_se([(1.0, _pce_draws(criterion, info, allocation, rng).terms)])


def _pce_draws(
    criterion: Pce,
    info: CandidateInformation,
    allocation: Allocation,
    rng: np.random.Generator | None = None,
) -> _PceDraws:
    """The draws and terms of `criterion` (cached per criterion and allocation in `info`).

    `rng` draws the contrastive indices (`default_rng([seed, 3])` if None).
    """
    name = info._model_name(None)  # noqa: SLF001
    key = ("bayes-pce", id(criterion), _signature(allocation))
    if (cached := info._cache.get(key)) is not None and cached[0] is criterion:  # noqa: SLF001
        return cached[1]
    seed = cast("int", criterion.seed)  # fixed in __post_init__
    w = info.sample_weights[name].to_numpy(dtype=float)
    rows = _row_ids(info, name)
    if np.unique(rows).size == 1:
        msg = (
            "Pce needs a cloud of parameter samples (e.g. an SmcResult), "
            "got a single parameter vector"
        )
        raise ValueError(msg)
    w_rows = np.bincount(rows, weights=w)
    log_ess = float(2 * np.log(w_rows.sum()) - np.log(np.sum(w_rows**2)))
    cells = _cells(info, name, allocation)
    if cells is None:
        out = _PceDraws(terms=np.zeros(criterion.n_outer), log_ess=log_ess)
    else:
        rng = np.random.default_rng([seed, 3]) if rng is None else rng
        outer = _multinomial(np.random.default_rng([seed, 0]), w, criterion.n_outer)
        contrastive = np.asarray(
            rng.choice(
                len(w), size=(criterion.n_outer, criterion.n_contrastive), p=w / w.sum()
            ),
            dtype=np.intp,
        )
        z = np.column_stack([_noise(info, criterion, (seed,), h) for h in cells.hashes])
        y = np.clip(cells.mean[outer] + cells.sd[outer] * z, cells.lower, cells.upper)
        own = _log_likelihood_own(y, cells, outer)
        other = _log_likelihood_paired(y, cells, contrastive)
        out = _PceDraws(
            terms=_contrastive_terms(own, other, "sPCE"),
            log_ess=log_ess,
            cells=cells,
            outer=outer,
            contrastive=contrastive,
            z=z,
            y=y,
        )
    info._cache[key] = (criterion, out)  # noqa: SLF001
    return out


def _log_likelihood_paired(y: Array, cells: _Cells, index: NDArray[np.intp]) -> Array:
    """Log p(y_n | θ_{index[n, l]}) (n_outer x L), summed over the cells."""
    out = np.zeros(index.shape)
    for c in range(y.shape[1]):
        out += _cell_log_density(
            y[:, c][:, None],
            cells.mean[index, c],
            cells.sd[index, c],
            cells.lower[c],
            cells.upper[c],
        )
    return out


def _contrastive_terms(own: Array, other: Array, bound: _Bound) -> Array:
    """Per-draw terms of the contrastive bounds from log p(y | θ0) and log p(y | θ_l).

    sPCE: own - log[(e^own + Σ_l e^other_l) / (L + 1)] (a lower bound, at
    most log(L + 1)); sNMC: own - log[Σ_l e^other_l / L] (an upper bound).
    """
    n_contrastive = other.shape[1]
    if bound == "sNMC":
        return own - (_logsumexp(other, axis=1) - math.log(n_contrastive))
    both = np.column_stack([own, other])
    return own - (_logsumexp(both, axis=1) - math.log(n_contrastive + 1))


def _term_weights(own: Array, other: Array, bound: _Bound) -> tuple[Array, Array]:
    """Derivatives of the terms w.r.t. log p(y | θ0) (n) and log p(y | θ_l) (n x L)."""
    if bound == "sNMC":
        top = _logsumexp(other, axis=1, keepdims=True)
        return np.ones(len(own)), -np.exp(other - top)
    both = np.column_stack([own, other])
    p = np.exp(both - _logsumexp(both, axis=1, keepdims=True))
    return 1 - p[:, 0], -p[:, 1:]


def _cell_partials(
    y: Array, mu: Array, sd: Array, lower: Array, upper: Array
) -> tuple[Array, Array, Array]:
    """Derivatives of `_cell_log_density` w.r.t. y, mu and sd (broadcast shapes).

    Dense: d/dy = -r/sd, d/dmu = r/sd, d/dsd = (r² - 1)/sd with r = (y - mu)/sd.
    Censored at a limit (y fixed there): log Φ(a), a = ±(limit - mu)/sd, with
    the inverse Mills ratio λ = φ(a)/Φ(a): d/dmu = ∓λ/sd, d/dsd = -λa/sd.
    """
    r = (y - mu) / sd
    d_y = -r / sd
    d_mu = r / sd
    d_sd = (r * r - 1) / sd
    shape = np.broadcast_shapes(y.shape, mu.shape, sd.shape)
    d_y, d_mu, d_sd = (np.broadcast_to(a, shape).copy() for a in (d_y, d_mu, d_sd))
    for limit, sign in ((lower, -1.0), (upper, 1.0)):
        finite = np.isfinite(limit)
        if not finite.any():
            continue
        at = np.where(finite, limit, 0.0)
        hit = finite & ((y <= at) if sign < 0 else (y >= at))
        hit = np.broadcast_to(hit, shape)
        if not hit.any():
            continue
        a = sign * (mu - at) / sd
        mills = np.exp(-0.5 * a * a - 0.5 * _LOG_2PI - log_ndtr(a))
        d_y = np.where(hit, 0.0, d_y)
        d_mu = np.where(hit, sign * mills / sd, d_mu)
        d_sd = np.where(hit, -mills * a / sd, d_sd)
    return d_y, d_mu, d_sd


###############################################################################
# PCE gradient (design.optimise)
###############################################################################


def _pce_gradient(
    info: CandidateInformation,
    candidate: Candidate,
    criterion: Pce,
    blocks: list[_Block],
) -> Array | None:
    """Gradient of `Pce` w.r.t. the natural free values of a fixed candidate (None: not available).

    `blocks` are those of the candidate's template (`_blocks`); the result
    is in the order of their values. Chain rule of every term through the
    predictions ŷ(θ, d) of every sample it uses (outer and contrastive),
    with the pathwise derivative of uncensored outcomes, dy/dŷ = 1 +
    dsigma/dŷ·z, and sigma(ŷ) of prediction-dependent noise in every density.
    Censored outcomes are fixed at the limit (the derivative of the
    censoring boundary itself is ignored). dŷ/dt of free times are
    differences on one finer time grid (`_Stencil`), the other free values
    one pullback per sample used: a time course's, or a
    protocol's / scenario's through the op tree (`_pullback_of`). FIM
    criteria keep finite differences of the criterion: their design gradient
    needs second-order sensitivities. None (the caller then takes finite
    differences) for steady states, free parameters the protocol also sets,
    or a simulation that fails or that the pullback doesn't reproduce.
    """
    times = _times(candidate)
    names = [_free_name(b) for b in blocks if b.kind != "times"]
    if not times.size or _protocol_sets(candidate, names):
        return None
    name = info._model_name(None)  # noqa: SLF001
    draws = _pce_draws(criterion, info, Allocation.whole([candidate]))
    if draws.cells is None:
        return np.zeros(sum(b.size for b in blocks))
    try:
        g_pred = _prediction_cotangents(info, name, candidate, draws, criterion)
    except _SimulationFailedError:
        return None
    used = np.flatnonzero(np.abs(g_pred).sum(axis=1) > 0)
    g_pred = g_pred.reshape(len(g_pred), len(times), len(candidate.observables))
    by_name: dict[str, float] = {}
    if names:
        found = _pullback_gradient(info, name, candidate, g_pred, used, names=names)
        if found is None:
            return None
        by_name = found
    out: list[Array] = []
    for b in blocks:
        if b.kind == "times":
            floor = _TIME_FLOOR * (b.free.bounds[1] - b.free.bounds[0])
            dt = _pce_time_gradient(info, name, candidate, g_pred, used, floor=floor)
            if dt is None:
                return None
            out.append(dt)
        else:
            out.append(np.array([by_name[_free_name(b)]]))
    return np.concatenate(out)


def _protocol_sets(candidate: Candidate, names: list[str]) -> list[str]:
    """The free names a candidate's protocol also sets."""
    if candidate.protocol is None:
        return []
    return sorted(set(names) & {str(c) for c in candidate.protocol.columns})


type _SamplePullback = Callable[[DynamicModel, Candidate, list[str]], Result[Pullback]]
"""The pullback of a candidate's prediction in a model holding one sample."""


def _time_course_pullback(
    model: DynamicModel, candidate: Candidate, names: list[str]
) -> Result[Pullback]:
    return time_course_pullback(
        model, _times(candidate), names, columns=list(candidate.observables)
    )


_CELL = re.compile(r"(?P<column>.+)\[(?P<row>\d+)\]")
_DURATION = re.compile(r"durations\.(?P<row>\d+)")


def _free_name(block: _Block) -> str:
    """The name a free variable is differentiated by.

    Model names for `y0.` / `parameters.`, `<column>[<row>]` for protocol
    cells, the whole path for step durations (`durations.<row>`).
    """
    if _DURATION.fullmatch(block.path):
        return block.path
    return block.path.split(".", 1)[1]


def _stand_in(name: str) -> str | None:
    """The stand-in parameter of a free protocol cell / step duration, else None."""
    if match := _DURATION.fullmatch(name):
        return f"_protocol_duration_{match['row']}"
    if match := _CELL.fullmatch(name):
        return f"_protocol_cell_{match['column']}_{match['row']}"
    return None


def _stand_in_values(protocol: pd.DataFrame, names: list[str]) -> dict[str, float]:
    """Stand-ins of the free cells / durations among `names` at the protocol's values."""
    protocol = _normalise_protocol_index(protocol)
    grid = protocol.to_numpy(dtype=float)
    ends = protocol.index.total_seconds().to_numpy(dtype=float)  # type: ignore[attr-defined]
    durations = np.diff(ends, prepend=0.0)
    out = {}
    for name in names:
        if match := _DURATION.fullmatch(name):
            value = durations[int(match["row"])]
        elif match := _CELL.fullmatch(name):
            column = cast("int", protocol.columns.get_loc(match["column"]))
            value = grid[int(match["row"]), column]
        else:
            continue
        out[cast("str", _stand_in(name))] = float(value)
    return out


# (structure, stand-ins) -> the model with the stand-in parameters, so the
# per-sample copies of one candidate share their compiled derivatives
# stand-in models by (structure, stand-in names, initial values), most
# recently used last
_STAND_IN_MODELS: dict[tuple[Any, ...], DynamicModel] = {}
_STAND_IN_CACHE_SIZE = 8


def _with_stand_ins(
    base: DynamicModel, candidate: Candidate, names: list[str]
) -> DynamicModel:
    """`base` with a stand-in parameter per free protocol cell / step duration.

    At the candidate's values; the cells (levels, #288 Phase 3a) and
    durations (switch times, Phase 3b) read their stand-ins, see
    `_tree_pullback`.
    """
    values = _stand_in_values(cast("pd.DataFrame", candidate.protocol), names)
    # the same structure may come with other initial values
    key = (
        cast(Any, base)._structure.key,  # noqa: SLF001
        tuple(values),
        tuple(sorted(base.get_initial_conditions().items())),
    )
    if (model := _STAND_IN_MODELS.pop(key, None)) is None:
        model = deepcopy(base)
        model.add_parameters(values)
        if len(_STAND_IN_MODELS) >= _STAND_IN_CACHE_SIZE:
            del _STAND_IN_MODELS[next(iter(_STAND_IN_MODELS))]
    _STAND_IN_MODELS[key] = model
    model.update_parameters({**base.get_parameter_values(), **values})
    return model


def _protocol_scenario(
    protocol: pd.DataFrame, times: Array, durations: Mapping[int, Value], ids: Ids
) -> Scenario:
    """A protocol (cells may be expressions) as a scenario with these step durations."""
    from mxlpy.analysis._spec import Scenario  # noqa: PLC0415

    protocol = _normalise_protocol_index(protocol)
    ends = protocol.index.total_seconds().to_numpy(dtype=float)  # type: ignore[attr-defined]
    fixed = np.diff(ends, prepend=0.0)
    steps = [
        {
            "duration": durations.get(i, float(fixed[i])),
            "set": {ids.id(str(k)): v for k, v in row.items()},
        }
        for i, (_, row) in enumerate(protocol.iterrows())
    ]
    return Scenario(
        name="protocol",
        simulate={
            "kind": "protocol",
            "tEval": [float(t) for t in times],
            "steps": steps,
        },
    )


def _renamed(pullback: Pullback, back: Mapping[str, str], names: list[str]) -> Pullback:
    """`pullback` with its gradient's stand-ins renamed to the free names."""

    def backward(
        cotangents: pd.DataFrame | pd.Series,
    ) -> Result[AdjointSensitivities]:
        out = pullback(cotangents)
        if isinstance(val := out.value, Exception):
            return out
        return Result(replace(val, gradient=val.gradient.rename(index=back)))

    return Pullback(
        simulated=pullback.simulated,
        wrt=list(names),
        method=pullback.method,
        _backward=backward,
    )


def _tree_pullback(
    model: DynamicModel, candidate: Candidate, names: list[str]
) -> Result[Pullback]:
    """A protocol's or scenario's pullback, both lowered onto the op tree.

    Free protocol cells (`<column>[<row>]`) and step durations
    (`durations.<row>`) among `names` read their stand-in parameters
    (`_with_stand_ins`), whose gradients are theirs: a protocol with free
    durations runs as a scenario with expression durations.
    """
    times = _times(candidate)
    columns = list(candidate.observables)
    if candidate.scenario is not None:
        res = scenario_pullback(
            model,
            {candidate.name: candidate.scenario},
            {candidate.name: times},
            names,
            columns=columns,
        )
        if isinstance(tree := res.value, Exception):
            return Result(tree)
        return Result(tree.leaf(candidate.name))
    protocol = _normalise_protocol_index(cast("pd.DataFrame", candidate.protocol))
    stand_ins = {n: p for n in names if (p := _stand_in(n)) is not None}
    ids = Ids.of(model)

    def read(parameter: str) -> Value:
        return {"type": "Name", "value": f"param.{ids.id(parameter)}"}

    if stand_ins:
        grid = protocol.to_numpy(dtype=object).copy()
        for name, parameter in stand_ins.items():
            if match := _CELL.fullmatch(name):
                column = cast("int", protocol.columns.get_loc(match["column"]))
                grid[int(match["row"]), column] = read(parameter)
        protocol = pd.DataFrame(grid, index=protocol.index, columns=protocol.columns)
    wrt = [stand_ins.get(n, n) for n in names]
    durations = {
        int(match["row"]): read(parameter)
        for name, parameter in stand_ins.items()
        if (match := _DURATION.fullmatch(name))
    }
    # a time on a step's end is that end up to rounding, however the ends add up
    ends = protocol.index.total_seconds().to_numpy(dtype=float)  # type: ignore[attr-defined]
    if durations:
        ends = np.cumsum(np.diff(ends, prepend=0.0))
    near = ends[np.argmin(np.abs(times[:, None] - ends), axis=1)]
    times = np.where(np.abs(times - near) <= _DURATION_TOL, near, times)
    if durations:
        scenario = _protocol_scenario(protocol, times, durations, ids)
        tree = scenario_pullback(
            model, {"protocol": scenario}, {"protocol": times}, wrt, columns=columns
        )
        if isinstance(val := tree.value, Exception):
            return Result(val)
        res = Result(val.leaf("protocol"))
    else:
        res = protocol_time_course_pullback(
            model, protocol, times, wrt, columns=columns
        )
    if not stand_ins or isinstance(inner := res.value, Exception):
        return res
    return Result(_renamed(inner, {v: k for k, v in stand_ins.items()}, names))


def _prediction_cotangents(
    info: CandidateInformation,
    name: str,
    candidate: Candidate,
    draws: _PceDraws,
    criterion: Pce,
) -> Array:
    """Gradient of `Pce` w.r.t. the predictions (samples x cells of `Allocation.whole([candidate])`)."""
    cells = cast("_Cells", draws.cells)
    outer = cast("NDArray[np.intp]", draws.outer)
    contrastive = cast("NDArray[np.intp]", draws.contrastive)
    y, z = cast("Array", draws.y), cast("Array", draws.z)
    n_cells = y.shape[1]
    own = _log_likelihood_own(y, cells, outer)
    other = _log_likelihood_paired(y, cells, contrastive)
    w_own, w_other = _term_weights(own, other, "sPCE")
    lower, upper = cells.lower, cells.upper
    a_y, a_mu, a_sd = _cell_partials(
        y, cells.mean[outer], cells.sd[outer], lower, upper
    )
    b_y, b_mu, b_sd = _cell_partials(
        y[:, None, :], cells.mean[contrastive], cells.sd[contrastive], lower, upper
    )
    g_y = w_own[:, None] * a_y + np.einsum("nl,nlc->nc", w_other, b_y)
    free = (y > lower) & (y < upper)
    g_own_mu = w_own[:, None] * a_mu + np.where(free, g_y, 0.0)
    g_own_sd = w_own[:, None] * a_sd + np.where(free, g_y * z, 0.0)
    n_samples = cells.mean.shape[0]
    g_mu = np.zeros((n_samples, n_cells))
    g_sd = np.zeros((n_samples, n_cells))
    np.add.at(g_mu, outer, g_own_mu)
    np.add.at(g_sd, outer, g_own_sd)
    np.add.at(
        g_mu, contrastive.ravel(), (w_other[:, :, None] * b_mu).reshape(-1, n_cells)
    )
    np.add.at(
        g_sd, contrastive.ravel(), (w_other[:, :, None] * b_sd).reshape(-1, n_cells)
    )
    # sd = sigma(ŷ) / sqrt(r) with r = 1 (Allocation.whole)
    noise = info.noise if candidate.noise is None else as_noise(candidate.noise)
    used = np.flatnonzero(np.abs(g_sd).sum(axis=1) > 0)
    d_sd = np.zeros((n_samples, n_cells))
    for s in used:
        frame = info._get((name, int(s), candidate.name), jacobian=False)[0]  # noqa: SLF001
        d_sd[s] = noise.d_sigma(frame).to_numpy(dtype=float).ravel()
    return (g_mu + g_sd * d_sd) / criterion.n_outer


def _window(candidate: Candidate) -> tuple[float, float]:
    """First and last time a fixed candidate can be measured at.

    Unbounded for scenarios whose step durations depend on parameters.
    """
    if (scenario := candidate.scenario) is not None:
        from mxlpy.analysis._conditions import output_window  # noqa: PLC0415
        from mxlpy.analysis._switch_times import moves  # noqa: PLC0415

        return (0.0, math.inf) if moves(scenario) else output_window(scenario)
    if candidate.protocol is None:
        return 0.0, math.inf
    index = _normalise_protocol_index(candidate.protocol).index
    return 0.0, float(cast("pd.TimedeltaIndex", index).total_seconds()[-1])


@dataclass(frozen=True, kw_only=True)
class _Stencil:
    """Extra points of a time grid that give dŷ/dt at its times from one simulation.

    Central differences (t ± h) where both points are within the window,
    second-order one-sided ones into it at its start (t, t + h, t + 2h) and
    end (t, t - h, t - 2h, e.g. where a protocol ends). Steps as
    `_time_gradient`, h = 1e-3 (t - start) + `floor`, at most a quarter of
    the window. At a protocol step's end, where the slope jumps, central
    differences average both sides.

    `grid`: all points; `rows`, `near`, `far`: the rows of the times and of
    the two other points; `step`: signed steps.
    """

    grid: Array
    rows: NDArray[np.intp]
    near: NDArray[np.intp]
    far: NDArray[np.intp]
    step: Array
    central: NDArray[np.bool_]

    @classmethod
    def of(cls, times: Array, *, floor: float, window: tuple[float, float]) -> _Stencil:
        """The stencil of `times` within `window`."""
        lo, hi = window
        # a time on the window's end can be past it by rounding
        t = np.clip(times, lo, hi)
        h, _ = _time_steps(t - lo, floor)
        h = np.minimum(h, (hi - lo) / 4)
        above = t + h <= hi
        central = above & (t - h >= lo)
        step = np.where(above, h, -h)
        near = t + step
        far = np.where(central, t - h, t + 2 * step)
        grid = np.unique(np.concatenate([t, near, far]))
        return cls(
            grid=grid,
            rows=np.searchsorted(grid, t),
            near=np.searchsorted(grid, near),
            far=np.searchsorted(grid, far),
            step=step,
            central=central,
        )

    def derivative(self, values: Array) -> Array:
        """dŷ/dt at the times from the values at `grid` (points x observables)."""
        p0, near, far = values[self.rows], values[self.near], values[self.far]
        return np.where(self.central[:, None], near - far, -3 * p0 + 4 * near - far) / (
            2 * self.step[:, None]
        )


def _at_times(candidate: Candidate, times: Array, **changes: Any) -> Candidate:
    """A fixed candidate at other (closer) times, only to simulate it."""
    return replace(
        candidate,
        times=times,
        min_samples=1,
        min_spacing=None,
        _crn_times=None,
        **changes,
    )


def _pce_time_gradient(
    info: CandidateInformation,
    name: str,
    candidate: Candidate,
    g_pred: Array,
    used: NDArray[np.intp],
    *,
    floor: float,
) -> Array | None:
    """Σ_s Σ_o g_pred[s, k, o] dŷ_s(t_k, o)/dt_k by differences on one finer grid.

    One extra simulation per sample used, see `_Stencil`. None if it isn't a
    valid candidate or fails to simulate.
    """
    times = _times(candidate)
    stencil = _Stencil.of(times, floor=floor, window=_window(candidate))
    try:
        finer = _at_times(candidate, stencil.grid, name=f"{candidate.name}\0dt")
    except ValueError:
        return None
    ext = replace(info, candidates=[*info.candidates, finer])
    out = np.zeros(len(times))
    for s in used:
        try:
            values = ext._get((name, int(s), finer.name), jacobian=False)[0]  # noqa: SLF001
        except _SimulationFailedError:
            return None
        dy = stencil.derivative(values.to_numpy(dtype=float))
        out += np.sum(g_pred[s] * dy, axis=1)
    return out


def _pullback_of(
    base: DynamicModel, candidate: Candidate, names: list[str]
) -> tuple[DynamicModel, _SamplePullback]:
    """How to differentiate a candidate w.r.t. the free `names`: the model and pullback.

    Protocols and scenarios run on the op tree (#294), with stand-in
    parameters in the model for free protocol cells / step durations.
    """
    if candidate.protocol is None and candidate.scenario is None:
        return base, _time_course_pullback
    if any(_stand_in(n) for n in names):
        base = _with_stand_ins(base, candidate, names)
    return base, _tree_pullback


def _pullback_gradient(
    info: CandidateInformation,
    name: str,
    candidate: Candidate,
    g_pred: Array,
    used: NDArray[np.intp],
    *,
    names: list[str],
) -> dict[str, float] | None:
    """Σ_s pullback_s(g_pred[s]) w.r.t. the free variables `names` (`_free_name`).

    One pullback (`_pullback_of`) per sample used, in a copy of the model with
    the sample's values and the candidate's parameters / initial values.
    None if a simulation fails or doesn't reproduce the cached predictions.
    """
    observables = list(candidate.observables)
    samples = info.parameters(name)
    base, pullback_of = _pullback_of(
        cast("DynamicModel", info._models[name]),  # noqa: SLF001
        candidate,
        names,
    )
    total = dict.fromkeys(names, 0.0)
    for s in used:
        model = _model_at(base, samples.iloc[int(s)].to_dict(), candidate)
        try:
            res = pullback_of(model, candidate, names)
        except (ArithmeticError, ValueError):
            return None
        if isinstance(res.value, Exception):
            return None
        pullback = res.value
        cached = info._get((name, int(s), candidate.name), jacobian=False)[0]  # noqa: SLF001
        sim = pullback.simulated.loc[:, observables].to_numpy(dtype=float)
        ref = cached.to_numpy(dtype=float)
        scale = float(np.max(np.abs(ref))) or 1.0
        if sim.shape != ref.shape or not np.allclose(
            sim, ref, rtol=_REPRODUCE_RTOL, atol=_REPRODUCE_RTOL * scale
        ):
            return None
        cot = pd.DataFrame(
            g_pred[s], index=pullback.simulated.index, columns=observables
        )
        grad = pullback(cot)
        if isinstance(grad.value, Exception):
            return None
        for k in names:
            total[k] += float(grad.value.gradient.loc[k])
    return total


def _model_at(
    base: DynamicModel, values: Mapping[str, float], candidate: Candidate
) -> DynamicModel:
    """A copy of `base` with a parameter sample and the candidate's settings.

    The sample is set as by `design.information` (`_with_sample`: every
    model name, e.g. estimated initial values; condition-specific names left
    out), then the candidate's parameters and initial values win, then its
    condition-specific parameters (`local`), which take the sample's value of
    the name they read (not one the candidate sets). Initial
    values go into the model (not a `y0` dict of every variable), so
    initial assignments of the other variables stay differentiated.
    """
    model = cast("DynamicModel", _with_sample(base, pd.Series(dict(values))))
    local = candidate.local or {}
    read = {**values, **_wrt_values(model, list(local.values()))}
    local_values = {k: float(read[v]) for k, v in local.items()}
    if candidate.parameters:
        model.update_parameters(
            {k: float(cast("float", v)) for k, v in candidate.parameters.items()}
        )
    if candidate.y0:
        model.update_variables(
            {k: float(cast("float", v)) for k, v in candidate.y0.items()}
        )
    if local_values:
        p_names, v_names = _split_p0(model, local_values)
        model.update_addressable({k: local_values[k] for k in p_names})
        model.update_variables({k: local_values[k] for k in v_names})
    return model


###############################################################################
# Adaptive design policy
###############################################################################


@dataclass(kw_only=True)
class Policy:
    """Amortised design policy: history of (design, outcome) → next design (experimental).

    A numpy MLP over the encoded history (see `train_policy`). Calling it
    with the experiments run so far and their outcomes returns the next
    experiment, a fixed copy of `candidate` (same name) with its
    `design.Free` fields set.

    Attributes
    ----------
    candidate
        The template whose `design.Free` fields the policy sets
    weights
        Network weights
    horizon
        Number of experiments the policy was trained for

    """

    candidate: Candidate
    weights: list[Array]
    horizon: int

    def __call__(self, history: Sequence[tuple[Candidate, pd.DataFrame]]) -> Candidate:
        """The next experiment given the experiments and outcomes so far.

        Parameters
        ----------
        history
            (experiment, outcome) pairs in the order they were run: each
            experiment has the template's free fields fixed, each outcome is
            indexed by that experiment's times with a column per observable (values beyond the template's
            detection limits count as at the limit)

        """
        if len(history) >= self.horizon:
            msg = (
                f"The policy was trained for {self.horizon} experiments, the history "
                f"already has {len(history)}"
            )
            raise ValueError(msg)
        rounds = [_history_round(self.candidate, c, data) for c, data in history]
        x = _encode(rounds, horizon=self.horizon)
        u = _mlp(self.weights, x, horizon=self.horizon)
        values = _values(_blocks(self.candidate), u)
        return replace(_with_values(self.candidate, values), _crn_times=None)

    def evaluate(
        self,
        model: DynamicModel,
        prior: Mapping[str, Prior],
        *,
        n_rollouts: int = 256,
        n_contrastive: int = 1023,
        seed: int | None = None,
    ) -> pd.Series:
        """Sequential PCE (lower) and NMC (upper) bounds on the policy's total EIG.

        Forward simulations only: per rollout a θ0 and `n_contrastive`
        contrastive values drawn from the prior, the policy's experiments
        run on θ0 with simulated outcomes, and every θ simulated at each
        experiment. Pick `n_contrastive` well above exp(expected EIG), the
        sPCE bound can't exceed log(n_contrastive + 1). Compare with the
        static `design.optimise` design (a policy ignoring the history) and
        random designs.

        Parameters
        ----------
        model
            The model
        prior
            Parameter priors (as in `train_policy`)
        n_rollouts
            Rollouts (outer draws)
        n_contrastive
            Contrastive prior draws per rollout
        seed
            Seed of the draws (random if None)

        Returns
        -------
            `sPCE`, `sPCE_se`, `sNMC`, `sNMC_se` (nats) and `dropped`
            (rollouts whose simulation failed, left out)

        """
        _check_sizes(n_rollouts)
        if n_contrastive < 1:
            msg = f"n_contrastive has to be at least 1, got {n_contrastive}"
            raise ValueError(msg)
        setup = _Setup.of(model, prior, self.candidate, horizon=self.horizon)
        rng = np.random.default_rng(seed)
        terms: dict[_Bound, list[float]] = {"sPCE": [], "sNMC": []}
        dropped = 0
        for _ in range(n_rollouts):
            rollout = _rollout(setup, self.weights, n_contrastive, rng, gradient=False)
            if rollout is None:
                dropped += 1
                continue
            for bound in ("sPCE", "sNMC"):
                own, other = rollout.own[None], rollout.other[None, :]
                terms[bound].append(float(_contrastive_terms(own, other, bound)[0]))
        if len(terms["sPCE"]) < 2:  # noqa: PLR2004
            msg = f"{dropped} of {n_rollouts} rollouts failed to simulate"
            raise ValueError(msg)
        out: dict[str, float] = {}
        for bound in ("sPCE", "sNMC"):
            value, se = _value_se([(1.0, np.asarray(terms[bound]))])
            out[bound] = value
            out[f"{bound}_se"] = se
        out["dropped"] = float(dropped)
        return pd.Series(out)


def train_policy(
    model: DynamicModel,
    prior: Mapping[str, Prior],
    candidate: Candidate,
    *,
    horizon: int,
    bound: Literal["sPCE", "sNMC"] = "sPCE",
    n_steps: int = 2000,
    seed: int | None = None,
    batch_size: int = 16,
    n_contrastive: int = 31,
) -> Policy:
    """Deep adaptive design: numpy MLP policy trained through solver gradients (in-house Adam).

    Experimental. The policy maps the history of experiments and outcomes
    to the next experiment's free values (Foster et al. 2021): each round's
    scaled design u, outcomes and round fraction are embedded (2 x 32 tanh
    → 16) and summed over the rounds; a head (2 x 32 tanh → sigmoid) maps
    that sum and the next round's fraction to u ∈ [0, 1]^d (the scaled box
    of `design.optimise`). The untrained policy proposes the template's
    start values; outcomes are standardised by the prior predictive at the
    start design (folded into the first layer at initialisation).

    Each step draws `batch_size` rollouts (θ0 and `n_contrastive` values
    from the prior, outcomes simulated on θ0 with the candidate's noise,
    else sigma 1, censored at its detection limits with the tail mass as
    likelihood) and takes an Adam step (learning rate 1e-3 decaying
    exponentially to 1e-4) on the sequential bound, with the gradient back
    through every design (directly and through the outcomes entering later
    rounds) and the simulations: free times by central differences on extra
    points of the same simulation (one-sided at the ends of a protocol),
    the other free values by `adjoint_sensitivities` pullbacks, for
    protocols and scenarios through the op tree. A censored outcome adds
    the unbiased estimate of its boundary's (Leibniz) term instead of the
    pathwise one.

    Cost: batch_size · (n_contrastive + 1) · horizon simulations and
    pullbacks per step (about 4 million over the defaults at horizon 4);
    the sPCE bound is capped at log(n_contrastive + 1) (3.47 nats for the
    default). Check the result with `Policy.evaluate`.

    Parameters
    ----------
    model
        The model
    prior
        Parameter priors (with `.sample(num, rng)`), keyed by model parameters
        and the names the candidate's `local` reads
    candidate
        Candidate with `design.Free` fields (times, initial values,
        parameters, protocol cells, step durations) the policy sets, with
        or without a protocol, scenario or condition-specific parameters.
        Every time has to lie within the protocol at every design (free
        durations at their lower bounds); in scenarios whose step durations
        depend on parameters this isn't checked, and rollouts measuring
        after the end are dropped. Detection limits (one per
        observable or for all) censor the simulated outcomes
    horizon
        Number of sequential experiments
    bound
        Training objective: `"sPCE"` (lower bound) or `"sNMC"` (upper bound,
        unstable for training: warns)
    n_steps
        Optimisation steps; 0 returns the untrained policy, which proposes
        the template's start values in every round (a static baseline for
        `Policy.evaluate`)
    seed
        Seed (random if None)
    batch_size
        Rollouts per step
    n_contrastive
        Contrastive prior draws per rollout

    Returns
    -------
        The trained `Policy`

    """
    if horizon < 1:
        msg = f"horizon has to be at least 1, got {horizon}"
        raise ValueError(msg)
    if n_steps < 0:
        msg = f"n_steps has to be non-negative, got {n_steps}"
        raise ValueError(msg)
    if batch_size < 1 or n_contrastive < 1:
        msg = "batch_size and n_contrastive have to be at least 1"
        raise ValueError(msg)
    if bound not in ("sPCE", "sNMC"):
        msg = f"Unknown bound {bound!r}, use 'sPCE' or 'sNMC'"
        raise ValueError(msg)
    if bound == "sNMC":
        warnings.warn(
            "train_policy(bound='sNMC') trains on an upper bound, which is unstable; "
            "use it for evaluation (Policy.evaluate) rather than training",
            stacklevel=2,
            skip_file_prefixes=(_PACKAGE,),
        )
    setup = _Setup.of(model, prior, candidate, horizon=horizon)
    seed = _random_seed() if seed is None else seed
    rng = np.random.default_rng([seed, 0])
    mean, sd = _outcome_scale(setup, rng)
    weights = _init_mlp(candidate, rng, mean=mean, sd=sd)
    state = _AdamState.start(weights)
    skipped = dropped = 0
    warned = False
    for step in range(n_steps):
        lr = _LR * _LR_FINAL ** (step / max(n_steps - 1, 1))
        _, grad, n_dropped = _batch_bound(
            setup,
            weights,
            bound=bound,
            batch_size=batch_size,
            n_contrastive=n_contrastive,
            rng=np.random.default_rng([seed, 1, step]),
        )
        dropped += n_dropped
        if not warned and dropped > _WARN_DROPPED * (step + 1) * batch_size:
            warned = True
            warnings.warn(
                f"train_policy: {dropped} rollouts failed to simulate so far and were "
                "dropped (the bound is then over the region that simulates)",
                stacklevel=2,
                skip_file_prefixes=(_PACKAGE,),
            )
        if grad is None or not all(np.isfinite(g).all() for g in grad):
            skipped += 1
            if skipped > _MAX_SKIPPED * n_steps:
                msg = (
                    f"train_policy: {skipped} of {step + 1} steps had a non-finite "
                    "gradient"
                )
                raise ArithmeticError(msg)
            continue
        weights, state = _adam(weights, grad, state, lr=lr)
    return Policy(candidate=candidate, weights=weights, horizon=horizon)


@dataclass(frozen=True, kw_only=True)
class _Setup:
    """What a rollout needs: model, priors, template, its blocks and noise."""

    model: DynamicModel
    prior: dict[str, Prior]
    candidate: Candidate
    blocks: list[_Block]
    noise: Noise
    horizon: int
    # free variables other than times (`_free_name`) in block order
    names: list[str]

    @property
    def n_values(self) -> int:
        return sum(b.size for b in self.blocks)

    @property
    def n_outcomes(self) -> int:
        return len(_round_times(self, np.zeros(self.n_values))) * len(
            self.candidate.observables
        )

    @classmethod
    def of(
        cls,
        model: DynamicModel,
        prior: Mapping[str, Prior],
        candidate: Candidate,
        *,
        horizon: int,
    ) -> _Setup:
        """Validate the inputs of `train_policy` / `Policy.evaluate`."""
        if not prior:
            msg = "The policy needs a prior for at least one parameter"
            raise ValueError(msg)
        for k, p in prior.items():
            if not callable(getattr(p, "sample", None)):
                msg = f"The prior of {k!r} has no .sample(num, rng)"
                raise TypeError(msg)
        local = set((candidate.local or {}).values())
        if bad := sorted(set(prior) - set(model.get_parameter_names()) - local):
            msg = (
                f"The priors {bad} aren't parameters of the model (or names the "
                "candidate's `local` reads)"
            )
            raise ValueError(msg)
        blocks = _blocks(candidate)
        if not blocks:
            msg = f"Candidate {candidate.name!r} has no design.Free variables"
            raise ValueError(msg)
        noise = as_noise(1.0 if candidate.noise is None else candidate.noise)
        if isinstance(noise.lower_limit, pd.DataFrame) or isinstance(
            noise.upper_limit, pd.DataFrame
        ):
            msg = (
                "The policy needs detection limits per observable or one for all, "
                "not per data point (a DataFrame)"
            )
            raise ValueError(msg)  # noqa: TRY004, an unsupported value like the others
        names = [_free_name(b) for b in blocks if b.kind != "times"]
        if both := _protocol_sets(candidate, names):
            msg = f"The free parameters {both} are also set by the candidate's protocol"
            raise ValueError(msg)
        if clash := sorted(set(names) & set(prior)):
            msg = f"The free parameters {clash} also have a prior"
            raise ValueError(msg)
        setup = cls(
            model=cast("DynamicModel", deepcopy(model)),
            prior=dict(prior),
            candidate=candidate,
            blocks=blocks,
            noise=noise,
            horizon=horizon,
            names=names,
        )
        start = _with_values(candidate, _start_values(candidate))
        if not _times(start).size:
            msg = f"Candidate {candidate.name!r} is a steady state: the policy needs times"
            raise ValueError(msg)
        _check_window(setup)
        _check_settings(setup, start)
        return setup


def _check_window(setup: _Setup) -> None:
    """Raise if some design would measure outside its protocol / scenario."""
    values = _start_values(setup.candidate)
    times = _round_times(setup, values)
    first, last = float(times[0]), float(times[-1])
    i = 0
    for b in setup.blocks:
        if b.kind == "times":
            first, last = b.free.bounds
        elif _DURATION.fullmatch(b.path):
            values[i] = b.free.bounds[0]
        i += b.size
    lo, hi = _window(_with_values(setup.candidate, values))
    tol = 1e-9 * max(1.0, abs(lo), abs(last))
    if first < lo - tol or last > hi + tol:
        msg = (
            f"Candidate {setup.candidate.name!r} can be measured from {lo:g} to {hi:g} "
            f"(free step durations at their lower bounds), but its times range from "
            f"{first:g} to {last:g}: change their bounds or make the last step longer"
        )
        raise ValueError(msg)


def _check_settings(setup: _Setup, start: Candidate) -> None:
    """Raise as `design.information` for settings it can't predict.

    E.g. a scenario that sets a parameter with a prior: in the rollouts, it
    would only show as failed simulations.
    """
    sample = pd.DataFrame(_draw_prior(setup, 1, np.random.default_rng(0)))
    info = information(setup.model, sample, [start], transform="linear")
    with contextlib.suppress(_SimulationFailedError):
        info._get((info._model_name(None), 0, start.name), jacobian=False)  # noqa: SLF001


def _round_times(setup: _Setup, values: Array) -> Array:
    """Measurement times of one round (fixed candidate times or the free ones)."""
    i = 0
    for b in setup.blocks:
        if b.kind == "times":
            return values[i : i + b.size]
        i += b.size
    return _times(setup.candidate)


@dataclass(frozen=True)
class _Sim:
    """One simulation of a round: predictions, sigma and what their derivatives need.

    `pred`, `sigma`, `d_sigma`: (times x observables); `lower`, `upper`:
    the flat detection limits of the cells; `rows`: the rows of the
    simulated grid holding the round's times; `d_time`: dŷ/dt at the
    round's times (free times only); `pullback`: of the other free values
    (if any), on the whole grid.
    """

    pred: Array
    sigma: Array
    d_sigma: Array
    lower: Array
    upper: Array
    rows: NDArray[np.intp]
    d_time: Array | None = None
    pullback: Pullback | None = None


def _simulate(
    setup: _Setup, theta: Mapping[str, float], values: Array, *, gradient: bool
) -> _Sim | None:
    """Simulate a round at parameters `theta` and free values (None if it fails)."""
    fixed = _with_values(setup.candidate, values)
    times = _round_times(setup, values)
    observables = list(setup.candidate.observables)
    time_block = next((b for b in setup.blocks if b.kind == "times"), None)
    stencil = None
    grid, rows = times, np.arange(len(times))
    if gradient and time_block is not None:
        lo, hi = time_block.free.bounds
        stencil = _Stencil.of(
            times, floor=_TIME_FLOOR * (hi - lo), window=_window(fixed)
        )
        grid, rows = stencil.grid, stencil.rows
    pullback = None
    try:
        experiment = _at_times(fixed, grid)
        if gradient and setup.names:
            base, pullback_of = _pullback_of(setup.model, fixed, setup.names)
            res = pullback_of(_model_at(base, theta, fixed), experiment, setup.names)
            if isinstance(res.value, Exception):
                return None
            pullback = res.value
            sim = pullback.simulated.loc[:, observables].to_numpy(dtype=float)
        else:
            sim = _plain(_model_at(setup.model, theta, fixed), experiment)
            if sim is None:
                return None
    except (ArithmeticError, ValueError):
        return None
    if len(sim) != len(grid) or not np.isfinite(sim).all():
        return None
    pred = sim[rows]
    d_time = None if stencil is None else stencil.derivative(sim)
    frame = pd.DataFrame(pred, columns=observables)
    sigma = setup.noise.sigma(frame).to_numpy(dtype=float)
    if not (np.isfinite(sigma).all() and (sigma > 0).all()):
        return None
    d_sigma = setup.noise.d_sigma(frame).to_numpy(dtype=float)
    lower, upper = _cell_limits(setup.noise, frame)
    return _Sim(
        pred=pred,
        sigma=sigma,
        d_sigma=d_sigma,
        lower=lower,
        upper=upper,
        rows=rows,
        d_time=d_time,
        pullback=pullback,
    )


def _plain(model: DynamicModel, candidate: Candidate) -> Array | None:
    """Simulated observables of a fixed candidate (None if the simulation fails)."""
    times = _times(candidate)
    runner: Any = default_runner(model)
    if (scenario := candidate.scenario) is not None:
        from mxlpy.analysis import _conditions  # noqa: PLC0415

        root = scenario.chain()[0]
        edited = apply_edits(model, root.edits, root.data)
        res = _conditions.simulate(edited, scenario, times, runner)
    elif candidate.protocol is not None:
        res = runner.protocol_time_course(model, candidate.protocol, times)
    else:
        res = runner.time_course(model, times)
    if isinstance(res.value, Exception):
        return None
    frame = _align_time(res.value.get_args(), times)
    return frame.loc[:, list(candidate.observables)].to_numpy(dtype=float)


@dataclass
class _Rollout:
    """One rollout: log p(h | θ0), log p(h | θ_l) and the cache of its backward pass."""

    own: Array
    other: Array
    rounds: list[_Round]


@dataclass
class _Round:
    """One round of a rollout: the network input / output, outcomes and simulations.

    `y`: the flat outcomes, censored (clipped) at the detection limits;
    `censored`: the cells at a limit.
    """

    x: Array
    u: Array
    cache: _Forward
    eps: Array
    y: Array
    censored: NDArray[np.bool_]
    sims: list[_Sim]


def _draw_prior(
    setup: _Setup, n: int, rng: np.random.Generator
) -> list[dict[str, float]]:
    """`n` parameter vectors from the prior."""
    columns = {
        k: np.asarray(p.sample(n, rng), dtype=float).ravel()  # pyright: ignore[reportAttributeAccessIssue]
        for k, p in setup.prior.items()
    }
    return [{k: float(v[i]) for k, v in columns.items()} for i in range(n)]


def _rollout(
    setup: _Setup,
    weights: list[Array],
    n_contrastive: int,
    rng: np.random.Generator,
    *,
    gradient: bool,
) -> _Rollout | None:
    """Simulate one rollout of the policy (None if a simulation fails).

    The draws (prior, then the noise of each round) come from `rng` in a
    fixed order, also when the rollout fails.
    """
    thetas = _draw_prior(setup, n_contrastive + 1, rng)
    n_y = setup.n_outcomes
    eps_all = rng.standard_normal((setup.horizon, n_y))
    rounds: list[_Round] = []
    history: list[tuple[Array, Array]] = []
    own = 0.0
    other = np.zeros(n_contrastive)
    for t in range(setup.horizon):
        x = _encode(history, horizon=setup.horizon)
        u, cache = _forward(weights, x, horizon=setup.horizon)
        values = _values(setup.blocks, u)
        sims: list[_Sim] = []
        for theta in thetas:
            sim = _simulate(setup, theta, values, gradient=gradient)
            if sim is None:
                return None
            sims.append(sim)
        eps = eps_all[t]
        y = _outcome(sims[0], eps)
        own += float(np.sum(_log_density(y, sims[0])))
        other += np.array([float(np.sum(_log_density(y, s))) for s in sims[1:]])
        history.append((u, y))
        censored = (y <= sims[0].lower) | (y >= sims[0].upper)
        rounds.append(
            _Round(x=x, u=u, cache=cache, eps=eps, y=y, censored=censored, sims=sims)
        )
    return _Rollout(own=np.array(own), other=other, rounds=rounds)


def _outcome(sim: _Sim, eps: Array) -> Array:
    """Flat outcomes ŷ + sigma ε of one simulation, censored at the detection limits."""
    y = sim.pred.ravel() + sim.sigma.ravel() * eps
    return np.clip(y, sim.lower, sim.upper)


def _log_density(y: Array, sim: _Sim) -> Array:
    """Log density of the flat outcomes `y` per cell (tail mass at a limit)."""
    return _cell_log_density(
        y, sim.pred.ravel(), sim.sigma.ravel(), sim.lower, sim.upper
    )


def _boundary_cotangent(rnd: _Round, own: Array, other: Array, bound: _Bound) -> Array:
    """Leibniz term of the censoring boundaries: cotangent of θ0's flat predictions.

    The rollout's term jumps where an outcome crosses a limit (tail mass on
    one side, density on the other), which the pathwise gradient misses.
    With ε* = (limit - ŷ0)/sigma0 the boundary of cell c adds
    ±φ(ε*) J dε*/dŷ0 to the gradient of the expected term, J = term with c
    censored - term with c's density at y = limit (for every θ; the later
    rounds see y = limit either way). Its unbiased estimate uses the
    rollouts where c is censored, weighted by φ(ε*) over the probability
    of being censored, Φ(±ε*); dε*/dŷ0 = -(1 + ε* dsigma/dŷ)/sigma.
    """
    out = np.zeros(len(rnd.y))
    cells = np.flatnonzero(rnd.censored)
    if not cells.size:
        return out
    sims = rnd.sims
    y = rnd.y[cells]
    delta = np.empty((len(cells), len(sims)))
    for j, sim in enumerate(sims):
        mu, sd = sim.pred.ravel()[cells], sim.sigma.ravel()[cells]
        dense = _cell_log_density(y, mu, sd, -np.inf, np.inf)
        censored = _cell_log_density(y, mu, sd, sim.lower[cells], sim.upper[cells])
        delta[:, j] = dense - censored
    value = _contrastive_terms(own, other[None, :], bound)[0]
    swapped = _contrastive_terms(
        own + delta[:, 0], other[None, :] + delta[:, 1:], bound
    )
    jump = value - swapped
    sim0 = sims[0]
    mu0, sd0 = sim0.pred.ravel()[cells], sim0.sigma.ravel()[cells]
    d_sd0 = sim0.d_sigma.ravel()[cells]
    upper = y >= sim0.upper[cells]
    # the censored side is ε <= ε* (lower) or ε >= ε* (upper)
    sign = np.where(upper, -1.0, 1.0)
    e_star = (y - mu0) / sd0
    a = sign * e_star
    mills = np.exp(-0.5 * a * a - 0.5 * _LOG_2PI - log_ndtr(a))
    d_e_star = -(1 + e_star * d_sd0) / sd0
    out[cells] = sign * mills * jump * d_e_star
    return out


def _rollout_gradient(
    setup: _Setup, weights: list[Array], rollout: _Rollout, bound: _Bound
) -> tuple[float, list[Array]]:
    """The rollout's bound term and its gradient w.r.t. the weights.

    Reverse mode over the rounds: d term / d (ŷ, sigma, y) of every round, then
    from the last round back, the outcome's gradient (its own density and
    the later rounds' policy inputs) flows pathwise into θ0's prediction
    (not where censored; there the boundary term `_boundary_cotangent`),
    every prediction into the round's free values (dŷ/dt on the extra
    points of the simulation, pullbacks for the other free values),
    the free values into u and the network, and the network's input
    gradient into the earlier rounds' u and y.
    """
    own, other = rollout.own[None], rollout.other[None, :]
    value = float(_contrastive_terms(own, other, bound)[0])
    w_own, w_other = (a[0] for a in _term_weights(own, other, bound))
    grads = [np.zeros_like(w) for w in weights]
    n_values = setup.n_values
    rounds = rollout.rounds
    g_u_later = [np.zeros(n_values) for _ in rounds]
    g_y_later = [np.zeros(setup.n_outcomes) for _ in rounds]
    for t in range(len(rounds) - 1, -1, -1):
        rnd = rounds[t]
        sims = rnd.sims
        y = rnd.y
        g_y = g_y_later[t].copy()
        g_preds: list[Array] = []
        for j, sim in enumerate(sims):
            weight = w_own if j == 0 else float(w_other[j - 1])
            d_y, d_mu, d_sd = _cell_partials(
                y, sim.pred.ravel(), sim.sigma.ravel(), sim.lower, sim.upper
            )
            g_y += weight * d_y
            g_preds.append(weight * (d_mu + d_sd * sim.d_sigma.ravel()))
        # pathwise: y = ŷ0 + sigma(ŷ0) ε, fixed at the limit where censored
        free = ~rnd.censored
        g_preds[0] = g_preds[0] + np.where(
            free, g_y * (1 + sims[0].d_sigma.ravel() * rnd.eps), 0.0
        )
        g_preds[0] = g_preds[0] + _boundary_cotangent(
            rnd, rollout.own, rollout.other, bound
        )
        g_values = np.zeros(n_values)
        for sim, g_pred in zip(sims, g_preds, strict=True):
            g_values += _values_vjp(setup, sim, g_pred.reshape(sim.pred.shape))
        g_u = _blocks_vjp(setup.blocks, rnd.u, g_values) + g_u_later[t]
        w_grads, g_x = _backward(weights, rnd.cache, g_u)
        for i, g in enumerate(w_grads):
            grads[i] += g
        for k in range(t):
            g_u_later[k] += g_x[k, :n_values]
            g_y_later[k] += g_x[k, n_values : n_values + setup.n_outcomes]
    return value, grads


def _values_vjp(setup: _Setup, sim: _Sim, g_pred: Array) -> Array:
    """g_pred · dŷ/d(free values) of one simulation, in block order."""
    out: list[Array] = []
    by_name: dict[str, float] = {}
    if sim.pullback is not None:
        cot = pd.DataFrame(
            np.zeros((len(sim.pullback.simulated), g_pred.shape[1])),
            index=sim.pullback.simulated.index,
            columns=list(setup.candidate.observables),
        )
        cot.iloc[sim.rows] = g_pred
        res = sim.pullback(cot)
        if isinstance(res.value, Exception):
            return np.full(setup.n_values, np.nan)
        by_name = {k: float(res.value.gradient.loc[k]) for k in setup.names}
    for b in setup.blocks:
        if b.kind == "times":
            out.append(np.sum(g_pred * cast("Array", sim.d_time), axis=1))
        else:
            out.append(np.array([by_name[_free_name(b)]]))
    return np.concatenate(out)


def _blocks_vjp(blocks: list[_Block], u: Array, g_values: Array) -> Array:
    """g_values · d(values)/du in the scaled box, block by block."""
    out, i = [], 0
    for b in blocks:
        span = slice(i, i + b.size)
        out.append(b.jacobian(u[span]).T @ g_values[span])
        i += b.size
    return np.concatenate(out)


def _batch_bound(
    setup: _Setup,
    weights: list[Array],
    *,
    bound: _Bound,
    batch_size: int,
    n_contrastive: int,
    rng: np.random.Generator,
) -> tuple[float, list[Array] | None, int]:
    """Mean bound over a batch of rollouts, the gradient of its negative, and the drops.

    Rollouts are processed one at a time (their pullbacks are freed after
    their backward pass). Raises if more than half of them fail.
    """
    total = 0.0
    grads = [np.zeros_like(w) for w in weights]
    kept = 0
    for _ in range(batch_size):
        rollout = _rollout(setup, weights, n_contrastive, rng, gradient=True)
        if rollout is None:
            continue
        value, g = _rollout_gradient(setup, weights, rollout, bound)
        total += value
        for i, gi in enumerate(g):
            grads[i] += gi
        kept += 1
    dropped = batch_size - kept
    if dropped > _MAX_DROPPED_STEP * batch_size:
        msg = f"train_policy: {dropped} of {batch_size} rollouts in a step failed to simulate"
        raise ValueError(msg)
    if not kept:
        return math.nan, None, dropped
    return total / kept, [-g / kept for g in grads], dropped


def _bound_gradient(
    model: DynamicModel,
    prior: Mapping[str, Prior],
    candidate: Candidate,
    weights: list[Array],
    *,
    horizon: int,
    bound: Literal["sPCE", "sNMC"],
    rng: np.random.Generator,
    batch_size: int = 16,
    n_contrastive: int = 31,
) -> list[Array]:
    """Gradient of the NEGATIVE sequential bound w.r.t. the policy weights (a batch of rollouts)."""
    setup = _Setup.of(model, prior, candidate, horizon=horizon)
    _, grad, _ = _batch_bound(
        setup,
        weights,
        bound=bound,
        batch_size=batch_size,
        n_contrastive=n_contrastive,
        rng=rng,
    )
    if grad is None:
        msg = "Every rollout failed to simulate"
        raise ValueError(msg)
    return grad


###############################################################################
# Network
###############################################################################


def _history_round(
    template: Candidate, candidate: Candidate, data: pd.DataFrame
) -> tuple[Array, Array]:
    """(u, flat outcomes) of one past experiment (validated against the template)."""
    values: list[float] = []
    for path, free in _free_paths(template):
        match path.split(".", 1):
            case ["times"]:
                times = _times(candidate)
                if isinstance(candidate.times, Free) or len(times) != free.size:
                    msg = (
                        f"Experiment {candidate.name!r} needs {free.size} fixed times, "
                        f"as the template's free times"
                    )
                    raise ValueError(msg)
                values.extend(times.tolist())
            case ["protocol" | "durations", _]:
                values.append(_protocol_value(template, candidate, path, free))
            case [field_name, key]:
                mapping = getattr(candidate, field_name)
                value = None if mapping is None else mapping.get(key)
                if not isinstance(value, (int, float)):
                    msg = (
                        f"Experiment {candidate.name!r} needs a fixed value of {path}, "
                        "as the template frees it"
                    )
                    raise ValueError(msg)  # noqa: TRY004  (a missing value)
                lo, hi = free.bounds
                if not lo <= value <= hi:
                    msg = (
                        f"{path} = {value} of experiment {candidate.name!r} is outside "
                        f"the template's bounds {free.bounds}"
                    )
                    raise ValueError(msg)
                values.append(float(value))
            case _:  # pragma: no cover
                msg = f"Unsupported free field {path}"
                raise ValueError(msg)
    times = _times(candidate)
    observables = list(template.observables)
    index = data.index.to_numpy(dtype=float)
    if len(index) != len(times) or not np.allclose(
        index, times, rtol=_TIME_RTOL, atol=0.0
    ):
        msg = (
            f"The outcome of {candidate.name!r} has to be indexed by its times "
            f"{times.tolist()}, got {index.tolist()}"
        )
        raise ValueError(msg)
    if missing := [o for o in observables if o not in data.columns]:
        msg = f"The outcome of {candidate.name!r} misses the observables {missing}"
        raise ValueError(msg)
    frame = data.loc[:, observables]
    y = frame.to_numpy(dtype=float)
    if not np.isfinite(y).all():
        msg = f"The outcome of {candidate.name!r} has NaN or infinite values"
        raise ValueError(msg)
    # training saw outcomes censored at the detection limits
    noise = as_noise(1.0 if template.noise is None else template.noise)
    lower, upper = _cell_limits(noise, frame)
    return _unit(_blocks(template), np.asarray(values)), np.clip(
        y.ravel(), lower, upper
    )


def _protocol_value(
    template: Candidate, candidate: Candidate, path: str, free: Free
) -> float:
    """A past experiment's value of a free protocol cell / step duration."""
    _require_fixed(candidate)
    expected = cast("pd.DataFrame", template.protocol)
    protocol = candidate.protocol
    if (
        protocol is None
        or len(protocol) != len(expected)
        or list(protocol.columns) != list(expected.columns)
    ):
        msg = (
            f"Experiment {candidate.name!r} needs a protocol with the template's steps "
            f"and columns, as the template frees {path}"
        )
        raise ValueError(msg)
    name = path if _DURATION.fullmatch(path) else path.split(".", 1)[1]
    [value] = _stand_in_values(protocol, [name]).values()
    lo, hi = free.bounds
    # step ends are rounded to nanoseconds
    tol = _DURATION_TOL if name == path else 0.0
    if not lo - tol <= value <= hi + tol:
        msg = (
            f"{path} = {value} of experiment {candidate.name!r} is outside "
            f"the template's bounds {free.bounds}"
        )
        raise ValueError(msg)
    return min(max(value, lo), hi)


def _encode(history: Sequence[tuple[Array, Array]], *, horizon: int) -> Array:
    """Network input per round: [u, flat outcomes, round fraction k / horizon] (rows)."""
    if not history:
        return np.zeros((0, 0))
    return np.vstack(
        [np.concatenate([u, y, [k / horizon]]) for k, (u, y) in enumerate(history)]
    )


@dataclass(frozen=True)
class _Forward:
    """Activations of one forward pass (for `_backward`)."""

    x: Array
    a1: Array
    a2: Array
    q: Array
    b1: Array
    b2: Array
    u: Array


def _forward(weights: list[Array], x: Array, *, horizon: int) -> tuple[Array, _Forward]:
    """Forward pass: u of the next round and the activations.

    Encoder per round 2 x 32 tanh → 16 (linear), summed over the rounds
    (none: zeros); head [sum, (rounds + 1)/horizon] → 2 x 32 tanh → sigmoid.
    """
    e1, c1, e2, c2, e3, c3, h1, d1, h2, d2, h3, d3 = weights
    if len(x):
        a1 = np.tanh(x @ e1.T + c1)
        a2 = np.tanh(a1 @ e2.T + c2)
        s = (a2 @ e3.T + c3).sum(axis=0)
    else:
        a1 = np.zeros((0, len(c1)))
        a2 = np.zeros((0, len(c2)))
        s = np.zeros(len(c3))
    q = np.concatenate([s, [(len(x) + 1) / horizon]])
    b1 = np.tanh(h1 @ q + d1)
    b2 = np.tanh(h2 @ b1 + d2)
    u = expit(h3 @ b2 + d3)
    return u, _Forward(x=x, a1=a1, a2=a2, q=q, b1=b1, b2=b2, u=u)


def _backward(
    weights: list[Array], cache: _Forward, g_u: Array
) -> tuple[list[Array], Array]:
    """Gradients w.r.t. the weights and the input rows of `g_u · du`."""
    e1, _, e2, _, e3, _, h1, _, h2, _, h3, _ = weights
    g_z = g_u * cache.u * (1 - cache.u)
    g_h3, g_d3 = np.outer(g_z, cache.b2), g_z
    g_p2 = (h3.T @ g_z) * (1 - cache.b2**2)
    g_h2, g_d2 = np.outer(g_p2, cache.b1), g_p2
    g_p1 = (h2.T @ g_p2) * (1 - cache.b1**2)
    g_h1, g_d1 = np.outer(g_p1, cache.q), g_p1
    g_s = (h1.T @ g_p1)[: e3.shape[0]]
    k = len(cache.x)
    if not k:
        zeros = [np.zeros_like(w) for w in weights[:6]]
        return [*zeros, g_h1, g_d1, g_h2, g_d2, g_h3, g_d3], np.zeros((0, 0))
    g_e3 = np.outer(g_s, cache.a2.sum(axis=0))
    g_c3 = k * g_s
    g_q2 = (g_s @ e3)[None, :] * (1 - cache.a2**2)
    g_e2, g_c2 = g_q2.T @ cache.a1, g_q2.sum(axis=0)
    g_q1 = (g_q2 @ e2) * (1 - cache.a1**2)
    g_e1, g_c1 = g_q1.T @ cache.x, g_q1.sum(axis=0)
    g_x = g_q1 @ e1
    return [g_e1, g_c1, g_e2, g_c2, g_e3, g_c3, g_h1, g_d1, g_h2, g_d2, g_h3, g_d3], g_x


def _mlp(weights: list[Array], x: Array, *, horizon: int) -> Array:
    """Forward pass of the policy network: u ∈ [0, 1]^d of the next round."""
    return _forward(weights, x, horizon=horizon)[0]


def _init_mlp(
    candidate: Candidate, rng: np.random.Generator, *, mean: Array, sd: Array
) -> list[Array]:
    """Initial weights sized by the candidate's free variables and outcomes.

    Xavier-uniform weights and zero biases, except the output layer: zero
    weights and the logit of the template's scaled start values (clipped to
    [1e-6, 1 - 1e-6]) as bias, so the untrained policy proposes exactly the
    start values whatever the history (its weights get gradients at once,
    the earlier layers from the second step on); and
    the outcome columns of the first layer standardise by the prior
    predictive `mean` / `sd` (sd 0 → 1).
    """
    blocks = _blocks(candidate)
    n_values = sum(b.size for b in blocks)
    n_y = len(mean)
    n_in = n_values + n_y + 1

    def xavier(n_out: int, n_in: int) -> Array:
        limit = math.sqrt(6 / (n_in + n_out))
        return rng.uniform(-limit, limit, (n_out, n_in))

    e1 = xavier(_HIDDEN, n_in)
    c1 = np.zeros(_HIDDEN)
    scale = np.where(sd > 0, sd, 1.0)
    cols = slice(n_values, n_values + n_y)
    e1[:, cols] /= scale
    c1 -= e1[:, cols] @ mean
    start = np.clip(_unit(blocks, _start_values(candidate)), _U_CLIP, 1 - _U_CLIP)
    return [
        e1,
        c1,
        xavier(_HIDDEN, _HIDDEN),
        np.zeros(_HIDDEN),
        xavier(_EMBEDDING, _HIDDEN),
        np.zeros(_EMBEDDING),
        xavier(_HIDDEN, _EMBEDDING + 1),
        np.zeros(_HIDDEN),
        xavier(_HIDDEN, _HIDDEN),
        np.zeros(_HIDDEN),
        np.zeros((n_values, _HIDDEN)),
        np.log(start / (1 - start)),
    ]


def _outcome_scale(setup: _Setup, rng: np.random.Generator) -> tuple[Array, Array]:
    """Prior predictive mean and sd of the outcomes at the template's start values."""
    values = _start_values(setup.candidate)
    ys = []
    for theta in _draw_prior(setup, _N_STANDARDISE, rng):
        sim = _simulate(setup, theta, values, gradient=False)
        if sim is not None:
            ys.append(_outcome(sim, rng.standard_normal(sim.pred.size)))
    if len(ys) < 2:  # noqa: PLR2004
        msg = "The prior predictive at the start values failed to simulate"
        raise ValueError(msg)
    stack = np.vstack(ys)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1)


@dataclass(kw_only=True)
class _AdamState:
    """First / second moment estimates of Adam."""

    m: list[Array]
    v: list[Array]
    step: int = 0

    @classmethod
    def start(cls, weights: list[Array]) -> _AdamState:
        """Zero moments for `weights`."""
        return cls(
            m=[np.zeros_like(w) for w in weights], v=[np.zeros_like(w) for w in weights]
        )


def _adam(
    weights: list[Array], grad: list[Array], state: _AdamState, *, lr: float = _LR
) -> tuple[list[Array], _AdamState]:
    """One Adam step descending `grad` (bias-corrected, betas 0.9 / 0.999, eps 1e-8)."""
    b1, b2 = _BETAS
    step = state.step + 1
    m: list[Array] = [
        b1 * mi + (1 - b1) * g for mi, g in zip(state.m, grad, strict=True)
    ]
    v: list[Array] = [
        b2 * vi + (1 - b2) * g * g for vi, g in zip(state.v, grad, strict=True)
    ]
    c1, c2 = 1 - b1**step, 1 - b2**step
    new: list[Array] = [
        w - lr * (mi / c1) / (np.sqrt(vi / c2) + _EPS)
        for w, mi, vi in zip(weights, m, v, strict=True)
    ]
    return new, _AdamState(m=m, v=v, step=step)
