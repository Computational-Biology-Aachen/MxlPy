# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Continuous designs: sampling times, input-function parameters and initial values (#270).

#270 also widens the `Candidate` fields by `design.Free` (`times`, `y0` and
`parameters` values, protocol cells) and makes `information` / `batch` raise
on candidates that still contain one (`_require_fixed`).

The optimiser works in a scaled box u ∈ [0, 1]^d. Values of `y0` /
`parameters` / protocol cells map linearly onto their bounds, or in log10
when the lower bound is positive and the bounds span at least two decades.
The n free times of a candidate use stick-breaking,

    s_n = u_n,  s_i = s_{i+1} u_i,  t_i = lo + (i - 1) m + (hi - lo - (n - 1) m) s_i,

so every u in the box gives strictly increasing times at least
m = `min_spacing` (else 1e-6 of the window) apart within the bounds.

References
----------
- Latin hypercube starts: McKay, Beckman & Conover (1979). A comparison of three methods
  for selecting values of input variables in the analysis of output from a computer
  code. Technometrics 21(2). https://doi.org/10.1080/00401706.1979.10489755
- L-BFGS-B: Byrd, Lu, Nocedal & Zhu (1995). A limited memory algorithm for bound
  constrained optimization. SIAM J. Sci. Comput. 16(5). https://doi.org/10.1137/0916069
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, minimize

from mxlpy.design._candidate import Candidate, _require_fixed, _spacing, _times
from mxlpy.design._criteria import AOptimal, DOptimal
from mxlpy.design._discrimination import DiscriminationCriterion
from mxlpy.design._free import Free, _free_locations, _free_paths
from mxlpy.design._information import (
    Allocation,
    CandidateInformation,
    _aligned,
    _SimulationFailedError,
    _unique,
    information,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from mxlpy import fit
    from mxlpy.design._criteria import DesignCriterion
    from mxlpy.design._select import Design, PriorInformation
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.types import Array, DynamicModel

__all__ = ["optimise"]

type _Parameters = Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior

# scipy.optimize.minimize methods by `optimiser` name
_OPTIMISERS = {"lbfgsb": "L-BFGS-B", "slsqp": "SLSQP", "tnc": "TNC"}
# A positive variable spanning this ratio of its bounds is scaled in log10
_LOG_RATIO = 100.0
# Finite-difference step in the scaled box
_FD_STEP = 1e-3
# Time shift of the time gradient: h(t) = _TIME_STEP t + _TIME_FLOOR (hi - lo)
_TIME_STEP = 1e-3
_TIME_FLOOR = 1e-6
# Local optima closer than this (max |Δu|) are the same optimum
_MERGE = 1e-2
# Resamples of a random start whose criterion can't be evaluated
_RESAMPLES = 10


def optimise(
    model: DynamicModel,
    parameters: _Parameters,
    candidates: Candidate | Sequence[Candidate],
    *,
    criterion: DesignCriterion,
    n_starts: int = 8,
    seed: int | None = None,
    optimiser: str = "lbfgsb",
    n_steps: int | None = None,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    variance_term: bool = True,
    transform: Transform | None = "log",
    prior_information: PriorInformation | None = None,
    ridge: float = 0.0,
    joint: bool = False,
) -> Design:
    """Multistart local optimisation of the design variables (`design.Free` fields).

    Every template (a candidate with `design.Free` fields) is optimised on
    its own, with the samples of all its (time, observable) cells once, so
    the cost is fixed by the `Free` sizes and the criterion alone is
    maximised. With `joint=True` the templates are one design instead: all
    their variables are optimised together for the criterion of their
    combined samples (e.g. complementary sampling times of two
    experiments). Start 0 is the template's `Free` values, the others a Latin
    hypercube over the bounds (in log10 for log-scaled values, see the module
    docstring; free times are sorted). A random start whose criterion fails
    is redrawn up to 10 times; a step into a failing region (simulation
    failure, -inf criterion) gets a penalty worse than every point so far,
    and a run keeps the best point it evaluated.

    Gradients: for `DOptimal` / `AOptimal` without `target`, the derivative
    w.r.t. the sampling times is dΦ/dt_k = Σ_o 2 r_ko j_koᵀ G dj_ko/dt_k
    (G = dΦ/dF, j the noise-weighted information rows) with dj/dt by central
    differences of the rows on two copies of the time grid shifted by
    ±(1e-3 t + 1e-6 of the time window) (two extra simulations, whatever the
    number of times). Every other derivative is a central finite difference of the
    criterion in the scaled box (step 1e-3, one-sided at the bounds).
    `Pce` has an analytic gradient w.r.t. every free variable (through every
    sample's predictions: a finer time grid for free times, and one
    `adjoint_sensitivities` pullback per sample for initial values,
    parameters, protocol cells and step durations), also in protocols,
    scenarios and with condition-specific parameters. Stochastic criteria (`Eig`, `Pce`,
    `Expected` with samples, ...) keep their draws while the free times
    move (keyed by the time's index), so the optimiser sees a smooth
    function of the design (sample-average approximation). The optimum of
    fixed draws is biased upwards, so criteria with a `seed` (`Eig`, `Pce`,
    ...) re-score the distinct optima with a fresh seed (drawn from `seed`)
    and rank them by that out-of-sample score (one more evaluation per
    optimum, e.g. refits and profiles for `ExpectedShrinkage`).

    Prior information P (+ `ridge` τI) enters every evaluation as in
    `design.batch` with one model: `DOptimal` then reports
    ½[log det(F + P) - log det P], the other information criteria use F + P.
    Criteria on parameter samples (`Eig`, `Pce`, `Expected`, ...) have their
    prior in the samples and ignore it. Given prior information that is
    singular (with `ridge=0`) gets batch's vague ridge (1e-6 times the
    weighted median largest eigenvalue of the information of the prior and
    all start designs, one τ for every template; warns), reported in
    `Design.ridge`. Without prior information and ridge nothing is added.

    Joint designs differentiate the criterion of all templates together:
    the analytic time gradient of D / A-optimality uses dΦ/dF at the total
    information, every other derivative (also `Pce`'s) is a finite
    difference, each simulating every template (2 evaluations per
    variable).

    Parameters
    ----------
    model
        The model (one model: criteria comparing several models, e.g.
        `ModelEig`, `PredictiveDivergence` or the discrimination criteria,
        raise)
    parameters
        Parameter values / a fit (local designs), or samples (a DataFrame or
        a `fit.Posterior`, for `Expected` / `Eig`)
    candidates
        Candidate(s) with `design.Free` fields; each is optimised
        independently (`joint=False`) or all together (`joint=True`)
    criterion
        Design criterion (larger is better)
    n_starts
        Starts per template (the first one is the template's `Free` values)
    seed
        Seed of the Latin hypercube starts
    optimiser
        Local optimiser: `"lbfgsb"` (default), `"slsqp"` or `"tnc"`
    n_steps
        Maximum iterations per start (`"tnc"`: function evaluations)
    wrt, noise, variance_term, transform
        As in `design.information`
    prior_information
        Prior information about `wrt`, as in `design.batch` (a
        `FisherInformation`, a labelled matrix in the design's units, or
        priors per name)
    ridge
        Ridge τ added to the prior information (τI)
    joint
        Optimise all templates as one design (default: each on its own)

    Returns
    -------
        `Design.candidates`: the distinct local optima of all templates as
        fixed candidates, ranked by criterion (the best optimum of a
        template keeps its name, further ones are named `"<name>#<k>"`);
        `best` the first and `allocation` all its samples. `table` has one
        row per optimum: score, cost, template, start, iterations,
        converged, failed_starts (of its template) and one column per
        free variable (`y0.S`, `parameters.k`, `protocol.<column>[<row>]`,
        `times[i]`); seeded criteria add `se`, `in_sample` (the
        optimised value, `score` being the out-of-sample one; `criterion`
        and `history` are the optimised, in-sample ones), `tied` (the
        score within 2 standard errors of the best one's, paired over the
        common parameter draws) and, for `Eig` / `Pce`, `saturated` (warns).
        `history` holds the criterion per (template, start, iteration).

        With `joint=True` every distinct optimum k lists one candidate per
        template (k = 0 with the template names, then `"<name>#<k>"`),
        ranked by the joint criterion: `best` is the first template's
        candidate of the best optimum and `allocation` that whole optimum.
        Table rows (one per candidate) share their optimum's score (and
        `se`, `tied`, ...), have their own cost and free variables, and an
        `optimum` column (k); `history`'s template is `"<a>+<b>"`.
        Templates that differ only by name have mirror optima (their values
        swapped), which are listed separately.

    Examples
    --------
        >>> template = design.Candidate(
        ...     name="pulse",
        ...     observables=["x"],
        ...     times=design.Free([1.0, 5.0, 10.0], bounds=(0.0, 60.0)),
        ...     y0={"S": design.Free(1.0, bounds=(0.1, 10.0))},
        ...     min_spacing=1.0,
        ... )
        >>> d = design.optimise(model, fitted, template, criterion=design.DOptimal())
        >>> d.best  # a fixed Candidate, e.g. for design.batch

    """
    from mxlpy.design._select import (  # noqa: PLC0415
        Design,
        _as_flags,
        _mark_ties,
        _warn_saturated,
    )

    if optimiser not in _OPTIMISERS:
        msg = f"Unknown optimiser {optimiser!r}, use one of {sorted(_OPTIMISERS)}"
        raise ValueError(msg)
    if n_starts < 1:
        msg = f"n_starts must be at least 1, not {n_starts}"
        raise ValueError(msg)
    if n_steps is not None and n_steps < 1:
        msg = f"n_steps must be at least 1, not {n_steps}"
        raise ValueError(msg)
    if isinstance(criterion, DiscriminationCriterion):
        msg = (
            f"{type(criterion).__name__} compares several models; design.optimise "
            "optimises the design of one model"
        )
        raise ValueError(msg)  # noqa: TRY004  (a value the function can't use)
    evaluation = _Evaluation(
        wrt=wrt, noise=noise, variance_term=variance_term, transform=transform
    )
    templates = _unique(
        [candidates] if isinstance(candidates, Candidate) else candidates
    )
    for template in templates:
        if not _free_variables(template):
            msg = f"Candidate {template.name!r} has no design.Free variables"
            raise ValueError(msg)
        _check_free_parameters(model, parameters, template, evaluation)
    used_ridge = 0.0
    if prior_information is not None or ridge != 0:
        evaluation, used_ridge = _with_prior(
            model,
            parameters,
            templates,
            criterion,
            evaluation,
            prior_information=prior_information,
            ridge=ridge,
        )
    rng = np.random.default_rng(seed)
    optima: list[_Optimum] = []
    histories: list[pd.DataFrame] = []
    for group in [templates] if joint else [[t] for t in templates]:
        layout = [(t, _blocks(t)) for t in group]
        label = "+".join(t.name for t in group)
        start = np.concatenate([_unit(b, _start_values(t)) for t, b in layout])
        variables = [_free_variables(t) for t in group]
        starts = [start, *_multistart(variables, n_starts - 1, rng)]
        runs = [
            _local_optimum(
                model,
                parameters,
                group,
                x0,
                criterion=criterion,
                optimiser=optimiser,
                n_steps=n_steps,
                evaluation=evaluation,
                rng=None if k == 0 else rng,
            )
            for k, x0 in enumerate(starts)
        ]
        histories.extend(
            r.history.assign(template=label, start=k) for k, r in enumerate(runs)
        )
        n_failed = sum(r.failed for r in runs)
        if n_failed == len(runs):
            kind = "candidates" if len(group) > 1 else "candidate"
            msg = f"No start of {kind} {label!r} could be evaluated: {runs[0].error}"
            raise ValueError(msg)
        optima.extend(_distinct_optima(layout, runs, n_failed))
    terms: dict[str, Any] | None = None
    if (fresh := _reseeded(criterion, rng)) is not None:
        optima, terms = _rescored(
            model, parameters, optima, fresh, evaluation=evaluation, templates=templates
        )
    optima.sort(key=lambda o: -o.score)
    if terms is not None:
        # one tie per optimum (keyed by its first candidate), shared by its rows
        heads = {o.candidates[0].name: o.rows[0] for o in optima}
        _mark_ties(heads, terms, optima[0].candidates[0].name)
        for o in optima:
            for row in o.rows[1:]:
                row["tied"] = o.rows[0].get("tied", False)
    rows: dict[str, dict[str, Any]] = {}
    for k, o in enumerate(optima):
        for c, row in zip(o.candidates, o.rows, strict=True):
            rows[c.name] = row | {"optimum": k} if joint else row
    candidates = [c for o in optima for c in o.candidates]
    table = pd.DataFrame.from_dict(rows, orient="index")
    if terms is not None:
        _warn_saturated(table, criterion)
        _as_flags(table, ("saturated", "tied"))
    history = pd.concat(histories, ignore_index=True).loc[
        :, ["template", "start", "iteration", "criterion"]
    ]
    return Design(
        criterion=criterion,
        best=candidates[0],
        candidates=candidates,
        allocation=Allocation.whole(optima[0].candidates),
        table=table,
        history=history,
        ridge=used_ridge,
    )


def _with_prior(
    model: DynamicModel,
    parameters: _Parameters,
    templates: Sequence[Candidate],
    criterion: DesignCriterion,
    evaluation: _Evaluation,
    *,
    prior_information: PriorInformation | None,
    ridge: float,
) -> tuple[_Evaluation, float]:
    """The evaluation with the prior information (+ ridge) and the ridge used.

    The prior is about `wrt` at the nominal values, so the information of
    the start designs gives it; given singular prior information with
    `ridge=0` gets `batch`'s vague ridge from them (warns).
    """
    from mxlpy.design._criteria import _prior_matrix  # noqa: PLC0415
    from mxlpy.design._select import (  # noqa: PLC0415
        _automatic_ridge,
        _nominal_values,
    )

    starts = [_with_values(t, _start_values(t)) for t in templates]
    info = evaluation.information(model, parameters, starts)
    info.prior = _prior_matrix(
        prior_information,
        info.wrt,
        _nominal_values(info),
        ridge=ridge,
        log=info.log_parameters,
    )
    used = ridge
    if (
        prior_information is not None
        and ridge == 0
        and "jacobian" in criterion.requires
    ):
        info.prefetch(frozenset({"jacobian"}))
        if not (pool := [c for c in starts if c.name not in info.failed]):
            msg = f"No start design could be evaluated: {info.failed}"
            raise ValueError(msg)
        used = _automatic_ridge(
            info, Allocation(samples={}, cost=0.0), pool, [criterion]
        )
    return replace(evaluation, prior=info.prior), used


def _free_variables(candidate: Candidate) -> list[tuple[str, Free]]:
    """(field path, free variable) of a candidate, e.g. `("y0.S", Free(...))`."""
    return _free_paths(candidate)


def _with_values(candidate: Candidate, values: Array) -> Candidate:
    """The candidate with its free variables set to `values` (a fixed candidate).

    `values` are in natural units, in the order of `_free_variables` (all
    times of a `times` Free in a row). The candidate is rebuilt, so all its
    checks run again; free times keep the template's start times as the key
    of their common random numbers.
    """
    values = np.asarray(values, dtype=float).ravel()
    locations = _free_locations(candidate)
    if (n := sum(free.size for _, _, free in locations)) != len(values):
        msg = f"Candidate {candidate.name!r} has {n} free values, {len(values)} were given"
        raise ValueError(msg)
    y0 = None if candidate.y0 is None else dict(candidate.y0)
    parameters = None if candidate.parameters is None else dict(candidate.parameters)
    protocol = None if candidate.protocol is None else candidate.protocol.copy()
    times: Any = candidate.times
    crn = candidate._crn_times  # noqa: SLF001
    columns: set[int] = set()
    durations: dict[int, float] = {}
    i = 0
    for _, location, free in locations:
        v = values[i : i + free.size]
        i += free.size
        match location:
            case ("times",):
                times = v.copy()
                value = free.value
                crn = tuple(value) if isinstance(value, list) else (value,)
            case ("y0", key):
                cast("dict[str, Any]", y0)[key] = float(v[0])
            case ("parameters", key):
                cast("dict[str, Any]", parameters)[key] = float(v[0])
            case ("protocol", row, col):
                cast("pd.DataFrame", protocol).iloc[row, col] = float(v[0])
                columns.add(col)
            case ("durations", row):
                durations[row] = float(v[0])
    if protocol is not None:
        for col in columns:
            protocol.isetitem(col, protocol.iloc[:, col].astype(float))
        if durations:
            protocol.index = _step_ends(protocol.index, durations)
    return replace(
        candidate,
        times=times,
        y0=y0,
        parameters=parameters,
        protocol=protocol,
        _crn_times=crn,
    )


def _step_ends(index: pd.Index, free: Mapping[int, float]) -> pd.Index:
    """Step ends of an index of durations (`Free` ones given by `free`)."""
    seconds = [
        free[i]
        if i in free
        else pd.Timedelta(d).total_seconds()
        if isinstance(d, pd.Timedelta)
        else float(d)
        for i, d in enumerate(index)
    ]
    return pd.Index(pd.to_timedelta(np.cumsum(seconds), unit="s"), name=index.name)


def _multistart(
    variables: list[list[tuple[str, Free]]], n_starts: int, rng: np.random.Generator
) -> list[Array]:
    """Latin-hypercube starts in the scaled box (see the module docstring).

    One stratum per start and scalar variable. A free time block is sampled
    like n independent times and sorted (its stick-breaking coordinates), so
    `min_spacing` holds for every start.
    """
    if n_starts < 1:
        return []
    sizes = [free.size for group in variables for _, free in group]
    dims = sum(sizes)
    strata = np.argsort(rng.random((dims, n_starts)), axis=1).T
    lhs = (strata + rng.random((n_starts, dims))) / n_starts
    starts = []
    for row in lhs:
        u: list[float] = []
        i = 0
        for group in variables:
            for path, free in group:
                segment = row[i : i + free.size]
                i += free.size
                u.extend(_stick_unit(np.sort(segment)) if path == "times" else segment)
        starts.append(np.asarray(u, dtype=float))
    return starts


def _objective(
    model: DynamicModel,
    parameters: _Parameters,
    candidates: list[Candidate],
    x: Array,
    *,
    criterion: DesignCriterion,
    evaluation: _Evaluation | None = None,
) -> tuple[float, Array]:
    """Criterion and its gradient w.r.t. the scaled design variables `x`.

    Raises `_SimulationFailedError` if the criterion can't be evaluated at
    `x`; a non-finite criterion has a zero gradient.
    """
    evaluation = evaluation or _Evaluation()
    layout = [(c, _blocks(c)) for c in candidates]
    fixed = _fixed(layout, x)
    info = evaluation.information(model, parameters, fixed)
    value = float(criterion.score(info, Allocation.whole(fixed)))
    grad = np.zeros(len(x))
    if not math.isfinite(value):
        return value, grad
    total = Allocation.whole(fixed)
    fd: list[int] = []
    offset = 0
    for (_, blocks), c in zip(layout, fixed, strict=True):
        size = sum(b.size for b in blocks)
        span = slice(offset, offset + size)
        # Pce of several experiments isn't a sum over them: its analytic
        # gradient is that of one candidate
        if (
            len(fixed) == 1
            and (g := _analytic_gradient(info, c, criterion, blocks, x[span]))
            is not None
        ):
            grad[span] = g
            offset += size
            continue
        for block in blocks:
            span = slice(offset, offset + block.size)
            offset += block.size
            dt = None
            if block.kind == "times" and _analytic_times(criterion):
                floor = _TIME_FLOOR * (block.free.bounds[1] - block.free.bounds[0])
                dt = _time_gradient(info, c, criterion, floor=floor, total=total)
            if dt is None:
                fd.extend(range(span.start, span.stop))
            else:
                grad[span] = block.jacobian(x[span]).T @ dt
    if fd:
        grad[fd] = _fd_gradient(
            model,
            parameters,
            candidates,
            x,
            criterion=criterion,
            evaluation=evaluation,
            indices=fd,
            value=value,
        )
    return value, grad


def _time_steps(times: Array, floor: float) -> tuple[Array, NDArray[np.bool_]]:
    """Steps h = 1e-3 t + `floor` of the time differences, and where t - h >= 0.

    Shared by every time derivative of the designs: central differences
    (t ± h) where t - h >= 0, second-order one-sided (t, t + h, t + 2h)
    elsewhere.
    """
    h = _TIME_STEP * times + floor
    return h, times - h >= 0


def _analytic_gradient(
    info: CandidateInformation,
    candidate: Candidate,
    criterion: DesignCriterion,
    blocks: list[_Block],
    u: Array,
) -> Array | None:
    """Gradient of `Pce` w.r.t. all scaled variables of a candidate (None: not available)."""
    from mxlpy.design._gradient_eig import Pce, _pce_gradient  # noqa: PLC0415

    if not isinstance(criterion, Pce):
        return None
    g = _pce_gradient(info, candidate, criterion, blocks)
    if g is None:
        return None
    out, i = np.zeros(len(u)), 0
    for b in blocks:
        span = slice(i, i + b.size)
        out[span] = b.jacobian(u[span]).T @ g[span]
        i += b.size
    return out


def _time_gradient(
    info: CandidateInformation,
    candidate: Candidate,
    criterion: DesignCriterion,
    *,
    floor: float,
    total: Allocation | None = None,
) -> Array | None:
    """dΦ/dt of a fixed candidate's times for D / A-optimality (None: not available).

    dΦ/dt_k = Σ_o 2 r_ko j_koᵀ G dj_ko/dt_k with G = dΦ/dF at the information
    of `total` (default: the candidate alone; a joint design's other
    candidates add to F), r the replicates
    of `Allocation.whole` and j the noise-weighted rows (incl. the
    prediction-dependent weights). dj/dt is a central difference of the rows
    on two shifted copies of the grid, t ± h with h = 1e-3 t + `floor` (an
    affine shift keeps the order; a step relative to t stays accurate for
    optima close to 0, where a step relative to the window is a large part
    of t), second-order one-sided (t, t + h, t + 2h) for times with t - h < 0.
    Two or three extra simulations, whatever the number of times. None if a
    shifted grid isn't a valid candidate (e.g. outside a scenario's output
    window) or fails to simulate; the caller then differentiates the
    criterion.
    """
    name = info.models[0]
    cname = candidate.name
    times = _times(candidate)
    n_obs = len(candidate.observables)
    alloc = Allocation.whole([candidate])
    j0 = info._jacobian_array(name, 0, cname)  # noqa: SLF001
    fim = info._fisher(alloc if total is None else total)  # noqa: SLF001
    prior = None if info.prior is None else info.prior.to_numpy()
    g = cast("DOptimal | AOptimal", criterion)._gradient(fim, prior)  # noqa: SLF001
    h, central = _time_steps(times, floor)
    shifts: dict[str, Array] = {"+": times + h}
    if central.any():
        shifts["-"] = (times - h)[central]
    if not central.all():
        shifts["++"] = times + 2 * h
    try:
        shifted = {
            # Shifted copies only differentiate: no floor of the selection
            k: replace(
                candidate,
                name=f"{cname}\0{k}",
                times=t,
                min_samples=1,
                _crn_times=None,
            )
            for k, t in shifts.items()
        }
    except ValueError:
        return None
    ext = replace(info, candidates=[*info.candidates, *shifted.values()])
    p = j0.shape[1]
    try:
        rows = {
            k: ext._jacobian_array(name, 0, c.name).reshape(-1, n_obs, p)  # noqa: SLF001
            for k, c in shifted.items()
        }
    except _SimulationFailedError:
        return None
    j = j0.reshape(len(times), n_obs, p)
    dj = np.empty_like(j)
    if "-" in rows:
        dj[central] = (rows["+"][central] - rows["-"]) / (2 * h[central, None, None])
    if "++" in rows:
        one = ~central
        dj[one] = (-3 * j[one] + 4 * rows["+"][one] - rows["++"][one]) / (
            2 * h[one, None, None]
        )
    r = _aligned(alloc.samples[cname], candidate).reshape(len(times), n_obs)
    return 2 * np.einsum("to,top,pq,toq->t", r, j, g, dj)


def _fd_gradient(
    model: DynamicModel,
    parameters: _Parameters,
    candidates: list[Candidate],
    x: Array,
    *,
    criterion: DesignCriterion,
    evaluation: _Evaluation | None = None,
    indices: Sequence[int] | None = None,
    value: float | None = None,
) -> Array:
    """Finite differences of the criterion w.r.t. the scaled variables `indices`.

    Central with step `_FD_STEP`, one-sided where a step leaves the box or
    its criterion fails (`value` is the criterion at `x`); 0 if both fail.
    """
    evaluation = evaluation or _Evaluation()
    layout = [(c, _blocks(c)) for c in candidates]
    indices = range(len(x)) if indices is None else indices

    def at(u: Array) -> float:
        fixed = _fixed(layout, u)
        try:
            out = criterion.score(
                evaluation.information(model, parameters, fixed),
                Allocation.whole(fixed),
            )
        except _SimulationFailedError:
            return -math.inf
        return float(out) if math.isfinite(out) else -math.inf

    centre = at(x) if value is None else value
    h = _FD_STEP
    out = np.zeros(len(indices))
    for n, i in enumerate(indices):
        up = x.copy()
        up[i] += h
        down = x.copy()
        down[i] -= h
        f_up = at(up) if up[i] <= 1.0 else -math.inf
        f_down = at(down) if down[i] >= 0.0 else -math.inf
        if math.isfinite(f_up) and math.isfinite(f_down):
            out[n] = (f_up - f_down) / (2 * h)
        elif math.isfinite(f_up):
            out[n] = (f_up - centre) / h
        elif math.isfinite(f_down):
            out[n] = (centre - f_down) / h
    return out


def _local_optimum(
    model: DynamicModel,
    parameters: _Parameters,
    candidates: list[Candidate],
    x0: Array,
    *,
    criterion: DesignCriterion,
    optimiser: str,
    n_steps: int | None,
    evaluation: _Evaluation | None = None,
    rng: np.random.Generator | None = None,
) -> _Run:
    """One local optimisation in the scaled box: best point, criterion and history.

    A start whose criterion fails is redrawn from `rng` up to `_RESAMPLES`
    times (None: not at all, the run is failed). A point whose criterion
    fails (or is -inf, e.g. singular information) gets a finite penalty
    worse than every point of the run so far, with a zero gradient: scipy's
    line searches backtrack from it, while +inf ends L-BFGS-B at once with
    a "converged" status. The best finite point evaluated is the result.
    """
    evaluation = evaluation or _Evaluation()
    # Minimised value (-criterion, +inf where it fails) and gradient per point
    cache: dict[bytes, tuple[float, Array]] = {}
    best: list[Any] = [math.inf, None]
    worst = [-math.inf]
    errors: list[str] = []

    def raw(u: Array) -> tuple[float, Array]:
        u = np.asarray(u, dtype=float)
        if not np.isfinite(u).all():
            return math.inf, np.zeros(len(u))
        u = np.clip(u, 0.0, 1.0)
        key = u.tobytes()
        if key not in cache:
            try:
                value, grad = _objective(
                    model,
                    parameters,
                    candidates,
                    u,
                    criterion=criterion,
                    evaluation=evaluation,
                )
            except _SimulationFailedError as e:
                errors.append(str(e))
                value, grad = -math.inf, np.zeros(len(u))
            if math.isfinite(value):
                cache[key] = (-value, -grad)
                worst[0] = max(worst[0], -value)
            else:
                if not errors:
                    errors.append(f"the criterion is {value} (singular information?)")
                cache[key] = (math.inf, np.zeros(len(u)))
            if cache[key][0] < best[0]:
                best[0], best[1] = cache[key][0], u.copy()
        return cache[key]

    def fun(u: Array) -> tuple[float, Array]:
        f, g = raw(u)
        if math.isfinite(f):
            return f, g
        return worst[0] + max(1.0, abs(worst[0])), g

    x = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
    variables = [_free_variables(c) for c in candidates]
    for attempt in range(_RESAMPLES + 1):
        if math.isfinite(raw(x)[0]):
            break
        if rng is None or attempt == _RESAMPLES:
            return _Run(x=x, value=-math.inf, failed=True, error=errors[0])
        x = _multistart(variables, 1, rng)[0]
    history = [(0, -raw(x)[0])]

    def callback(xk: Array) -> None:
        history.append((len(history), -raw(xk)[0]))

    method = _OPTIMISERS[optimiser]
    options: dict[str, Any] = {}
    if n_steps is not None:
        options["maxfun" if method == "TNC" else "maxiter"] = n_steps
    result = minimize(
        fun,
        x,
        jac=True,
        method=method,
        bounds=Bounds(cast("Any", np.zeros(len(x))), cast("Any", np.ones(len(x)))),
        callback=callback,
        options=options,
    )
    return _Run(
        x=cast("Array", best[1]),
        value=-float(best[0]),
        start=x,
        iterations=int(getattr(result, "nit", len(history) - 1)),
        converged=bool(result.success) and math.isfinite(raw(result.x)[0]),
        history=pd.DataFrame(history, columns=["iteration", "criterion"]),
    )


###############################################################################
# Helpers
###############################################################################


@dataclass(frozen=True, kw_only=True)
class _Evaluation:
    """The evaluation arguments of `information` used by `optimise`."""

    wrt: list[str] | None = None
    noise: NoiseLike | None = None
    variance_term: bool = True
    transform: Transform | None = "log"
    # Prior information (+ ridge) of every evaluation: one object, so caches
    # keyed by its identity stay valid
    prior: pd.DataFrame | None = field(default=None, compare=False)
    # Correction outputs in the region of `CorrectionDetection`: they don't
    # depend on the free design variables, so all evaluations share them
    outputs: dict[Any, Any] = field(default_factory=dict, compare=False, repr=False)

    def information(
        self,
        model: DynamicModel,
        parameters: _Parameters,
        candidates: Sequence[Candidate],
    ) -> CandidateInformation:
        info = information(
            model,
            parameters,
            candidates,
            wrt=self.wrt,
            noise=self.noise,
            variance_term=self.variance_term,
            transform=self.transform,
        )
        info.prior = self.prior
        info._outputs = self.outputs  # noqa: SLF001
        return info


@dataclass(kw_only=True)
class _Optimum:
    """A distinct local optimum: its score, fixed candidates and their table rows."""

    score: float
    candidates: list[Candidate]
    rows: list[dict[str, Any]]


@dataclass(kw_only=True)
class _Run:
    """Result of one local optimisation (in the scaled box)."""

    x: Array
    value: float
    start: Array | None = None
    iterations: int = 0
    converged: bool = False
    failed: bool = False
    error: str = ""
    history: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["iteration", "criterion"])
    )


@dataclass(frozen=True)
class _Block:
    """One free variable of a candidate and its map to the scaled box."""

    path: str
    free: Free
    kind: Literal["times", "linear", "log"]
    spacing: float = 0.0

    @property
    def size(self) -> int:
        return self.free.size

    def values(self, u: Array) -> Array:
        """Natural values of the scaled coordinates `u`."""
        lo, hi = self.free.bounds
        if self.kind == "linear":
            return lo + (hi - lo) * u
        if self.kind == "log":
            return 10 ** (math.log10(lo) + math.log10(hi / lo) * u)
        n = self.size
        s = np.cumprod(u[::-1])[::-1]
        t = lo + np.arange(n) * self.spacing + self._width * s
        # gaps at the spacing bound (u_i = 1) round to just below m: lift them,
        # so a fixed candidate keeps `min_spacing` exactly (batch drops closer
        # times)
        for i in range(1, n):
            while t[i] - t[i - 1] < self.spacing:
                t[i] = np.nextafter(max(t[i], t[i - 1] + self.spacing), math.inf)
        return t

    def unit(self, values: Array) -> Array:
        """Scaled coordinates of natural `values` (raises outside the box)."""
        lo, hi = self.free.bounds
        if self.kind == "linear":
            return np.clip((values - lo) / (hi - lo), 0.0, 1.0)
        if self.kind == "log":
            return np.clip(np.log10(values / lo) / math.log10(hi / lo), 0.0, 1.0)
        n = self.size
        if self._width <= 0:
            return np.zeros(n)
        s = (values - lo - np.arange(n) * self.spacing) / self._width
        tol = 1e-9
        if (s < -tol).any() or (s > 1 + tol).any() or (np.diff(s) < -tol).any():
            msg = (
                f"The free times {values.tolist()} violate the min_spacing "
                f"{self.spacing:g} within {self.free.bounds}"
            )
            raise ValueError(msg)
        return _stick_unit(np.maximum.accumulate(np.clip(s, 0.0, 1.0)))

    def jacobian(self, u: Array) -> Array:
        """Derivative of the block's values w.r.t. its u (n x n; times: upper triangular)."""
        lo, hi = self.free.bounds
        if self.kind == "linear":
            return np.array([[hi - lo]])
        if self.kind == "log":
            return np.array([[float(self.values(u)[0]) * math.log(hi / lo)]])
        n = self.size
        out = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                others = np.delete(u[i:], j - i)
                out[i, j] = self._width * float(np.prod(others))
        return out

    @property
    def _width(self) -> float:
        lo, hi = self.free.bounds
        return hi - lo - (self.size - 1) * self.spacing


def _blocks(candidate: Candidate) -> list[_Block]:
    """The scaled-box map of each free variable of a candidate."""
    out = []
    for path, free in _free_variables(candidate):
        lo, hi = free.bounds
        if path == "times":
            out.append(_Block(path, free, "times", _spacing(candidate, free)))
        elif lo > 0 and hi / lo >= _LOG_RATIO:
            out.append(_Block(path, free, "log"))
        else:
            out.append(_Block(path, free, "linear"))
    return out


def _stick_unit(s: Array) -> Array:
    """Stick-breaking coordinates u of non-decreasing s in [0, 1] (inverse of cumprod)."""
    u = np.empty(len(s))
    u[-1] = s[-1]
    for i in range(len(s) - 1):
        u[i] = s[i] / s[i + 1] if s[i + 1] > 0 else 0.0
    return np.clip(u, 0.0, 1.0)


def _values(blocks: list[_Block], u: Array) -> Array:
    """Natural values of the scaled coordinates of a candidate's blocks."""
    out, i = [], 0
    for b in blocks:
        out.append(b.values(u[i : i + b.size]))
        i += b.size
    return np.concatenate(out) if out else np.zeros(0)


def _unit(blocks: list[_Block], values: Array) -> Array:
    """Scaled coordinates of natural values of a candidate's blocks."""
    out, i = [], 0
    for b in blocks:
        out.append(b.unit(values[i : i + b.size]))
        i += b.size
    return np.concatenate(out) if out else np.zeros(0)


def _fixed(layout: list[tuple[Candidate, list[_Block]]], u: Array) -> list[Candidate]:
    """The fixed candidates of the scaled coordinates `u` (candidates in a row)."""
    out, i = [], 0
    for candidate, blocks in layout:
        size = sum(b.size for b in blocks)
        out.append(_with_values(candidate, _values(blocks, u[i : i + size])))
        i += size
    return out


def _start_values(candidate: Candidate) -> Array:
    """The `Free` start values of a candidate, in the order of `_free_variables`."""
    out: list[float] = []
    for _, free in _free_variables(candidate):
        value = free.value
        out.extend(value if isinstance(value, list) else [value])
    return np.asarray(out, dtype=float)


def _analytic_times(criterion: DesignCriterion) -> bool:
    """Whether the time gradient is the analytic one (D / A-optimality, no target)."""
    return type(criterion) in (DOptimal, AOptimal) and (
        cast("DOptimal | AOptimal", criterion).target is None
    )


def _check_free_parameters(
    model: DynamicModel,
    parameters: _Parameters,
    template: Candidate,
    evaluation: _Evaluation,
) -> None:
    """Raise if a free parameter is one the information is about (`wrt`)."""
    # the scaled box checks the start values first (e.g. min_spacing)
    start = _values(blocks := _blocks(template), _unit(blocks, _start_values(template)))
    fixed = _with_values(template, start)
    _require_fixed(fixed)
    wrt = set(evaluation.information(model, parameters, [fixed]).wrt)
    prefix = "parameters."
    if bad := sorted(
        p[len(prefix) :]
        for p, _ in _free_variables(template)
        if p.startswith(prefix) and p[len(prefix) :] in wrt
    ):
        msg = (
            f"Candidate {template.name!r} frees the estimated parameters {bad}: a "
            "design variable can't be a parameter the design is about"
        )
        raise ValueError(msg)


def _reseeded(
    criterion: DesignCriterion, rng: np.random.Generator
) -> DesignCriterion | None:
    """A copy of a seeded stochastic criterion with a fresh seed (None if not seeded)."""
    if not (
        callable(getattr(criterion, "score_se", None))
        and is_dataclass(criterion)
        and "seed" in {f.name for f in fields(criterion) if f.init}
    ):
        return None
    seed = int(rng.integers(2**63))
    return cast("DesignCriterion", replace(cast("Any", criterion), seed=seed))


def _rescored(
    model: DynamicModel,
    parameters: _Parameters,
    optima: list[_Optimum],
    criterion: DesignCriterion,
    *,
    evaluation: _Evaluation,
    templates: Sequence[Candidate],
) -> tuple[list[_Optimum], dict[str, Any]]:
    """The optima scored out of sample (by `criterion`, freshly seeded), renamed per template.

    The optimised value of a fixed draw is biased upwards; the score with
    independent draws ranks the optima instead (`score`, `se`), the
    optimised value stays in `in_sample`; `saturated` where the criterion
    flags it. An optimum is scored as a whole (a joint one: its combined
    samples). Candidates of one template keep its start times as the key of
    their common random numbers, so the new scores are paired. Within the
    optima of the same templates, the best by the new score keeps the
    template names. Also returns the per-outer-draw terms by the new name
    of each optimum's first candidate (for `tied`): every optimum shares
    the outer parameter draws, the outcome noise only within a template.
    """
    outer_terms = getattr(criterion, "_outer_terms", None)
    saturated = getattr(criterion, "_saturated", None)
    crn = {
        t.name: tuple(v if isinstance(v, list) else [v])
        for t in templates
        if isinstance(t.times, Free) and (v := t.times.value) is not None
    }
    scored: list[_Optimum] = []
    terms: dict[int, Any] = {}
    for i, optimum in enumerate(optima):
        fixed = [
            replace(c, _crn_times=crn.get(row["template"]))
            for c, row in zip(optimum.candidates, optimum.rows, strict=True)
        ]
        extra: dict[str, Any] = {}
        try:
            info = evaluation.information(model, parameters, fixed)
            allocation = Allocation.whole(fixed)
            new, se = cast("Any", criterion).score_se(info, allocation)
            if callable(outer_terms):
                terms[i] = outer_terms(info, allocation)
            if callable(saturated):
                extra["saturated"] = bool(saturated(info, allocation))
        except _SimulationFailedError:
            new, se = -math.inf, math.nan
        new = float(new) if math.isfinite(new) else -math.inf
        rows = [
            row | {"score": new, "se": se, "in_sample": optimum.score} | extra
            for row in optimum.rows
        ]
        scored.append(_Optimum(score=new, candidates=optimum.candidates, rows=rows))
    out: list[_Optimum] = []
    named: dict[str, Any] = {}
    groups = [tuple(row["template"] for row in o.rows) for o in scored]
    for group in dict.fromkeys(groups):
        ranked = sorted(
            (i for i, g in enumerate(groups) if g == group),
            key=lambda i: -scored[i].score,
        )
        for rank, i in enumerate(ranked):
            renamed = [
                replace(c, name=name if not rank else f"{name}#{rank}")
                for c, name in zip(scored[i].candidates, group, strict=True)
            ]
            if i in terms:
                named[renamed[0].name] = terms[i]
            out.append(replace(scored[i], candidates=renamed))
    return out, named


def _distinct_optima(
    layout: list[tuple[Candidate, list[_Block]]], runs: list[_Run], n_failed: int
) -> list[_Optimum]:
    """The distinct optima of the runs of a template (or a joint group), ranked."""
    order = sorted(
        (k for k, r in enumerate(runs) if not r.failed), key=lambda k: -runs[k].value
    )
    kept: list[int] = []
    for k in order:
        if all(np.max(np.abs(runs[k].x - runs[o].x)) >= _MERGE for o in kept):
            kept.append(k)
    out = []
    for rank, k in enumerate(kept):
        run = runs[k]
        fixed: list[Candidate] = []
        rows: list[dict[str, Any]] = []
        offset = 0
        for template, blocks in layout:
            size = sum(b.size for b in blocks)
            values = _values(blocks, run.x[offset : offset + size])
            offset += size
            candidate = _with_values(template, values)
            if rank:
                candidate = replace(candidate, name=f"{template.name}#{rank}")
            # the CRN keys of the free times only matter while optimising
            candidate = replace(candidate, _crn_times=None)
            row: dict[str, Any] = {
                "score": run.value,
                "cost": Allocation.whole([candidate]).cost,
                "template": template.name,
                "start": k,
                "iterations": run.iterations,
                "converged": run.converged,
                "failed_starts": n_failed,
            }
            i = 0
            for b in blocks:
                if b.path == "times":
                    row |= {f"times[{n}]": float(values[i + n]) for n in range(b.size)}
                else:
                    row[b.path] = float(values[i])
                i += b.size
            fixed.append(candidate)
            rows.append(row)
        out.append(_Optimum(score=run.value, candidates=fixed, rows=rows))
    return out
