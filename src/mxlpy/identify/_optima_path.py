# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Path of lowest objective between two optima of a fit.

References
----------
- String method: E, Ren & Vanden-Eijnden (2007). Simplified and improved string method
  for computing the minimum energy paths in barrier-crossing events. J. Chem. Phys.
  126(16). https://doi.org/10.1063/1.2720838
- Upwind tangents: Henkelman & Jónsson (2000). Improved tangent estimate in the nudged
  elastic band method for finding minimum energy paths and saddle points. J. Chem. Phys.
  113(22). https://doi.org/10.1063/1.1323224
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from mxlpy.fit._gradient import _log_names
from mxlpy.fit._problem import (
    BETTER_OPTIMUM,
    _Problem,
    check_threshold,
    condition_losses,
    likelihood_threshold,
    refit,
    setup_problem,
    start_values,
)
from mxlpy.identify._pulling import _bound_arrays, _Coordinates
from mxlpy.parallel import _pool_scope, parallelise

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy import fit
    from mxlpy.distributions import Prior
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit._problem import _Model
    from mxlpy.fit.abstract import Data, PostprocessFn
    from mxlpy.fit.callbacks import Callback
    from mxlpy.fit.penalties import Penalty
    from mxlpy.minimizers.abstract import Bounds, LossFn, MinimizerProtocol
    from mxlpy.types import Array

__all__ = [
    "OptimaPath",
    "PathStatus",
    "optima_path",
]

type PathStatus = Literal[
    "connected", "no_path_found", "max_rounds", "same_optimum", "failed"
]

# Refitted ends closer than this in the path's coordinates are the same optimum
_SAME = 1e-3
# Interior points evaluated per segment, in the rounds and in the final check
_CHECKS = 3
_FINAL_CHECKS = 20
# Segments rising above both ends by this fraction of the threshold are bisected
_RIDGE = 0.05
_MAX_DEPTH = 6
# Smaller differences between neighbours (relative to the threshold) are noise
# and don't tell which way is uphill
_LEVEL = 0.01
# A round has to lower the path by this fraction to count as progress
_PROGRESS = 0.05
_PATIENCE = 3
# Weights of the plane penalty: of the cheap first pass in the plane, along the
# tangent, and the least ratio of the tangent's to the plane's
_WEIGHT_CHORD = 0.1
_WEIGHT_TANGENT = 100.0
_TANGENT_RATIO = 10.0
# Points evaluated per parallel task
_CHUNK = 10


###############################################################################
# Result
###############################################################################


@dataclass(kw_only=True)
class OptimaPath:
    """Result of `optima_path`.

    Attributes
    ----------
    images
        Parameter values along the path, one row per image including both
        ends, indexed by the normalised arc length (0 to 1) in the path's
        coordinates. Has more than `n_images` rows where the path was refined
    delta
        Objective of the images minus the one of the better end
    barrier
        Highest objective along the path minus the one of the better end,
        including the points checked between the images. An upper bound of the
        lowest barrier, in particular of connected paths, which aren't
        improved further
    hump
        Highest objective along the path minus the one of the worse end. Close
        to 0 with a large `barrier`, the worse end is just a worse fit, with
        no ridge between the two
    threshold
        Barrier up to which the optima count as connected
    alpha
        Confidence level of the threshold, None if it was given
    status
        `connected`: the path stays within the threshold of the better end,
        at all points checked. `no_path_found`: the path stopped improving
        above the threshold, which doesn't prove that there is none.
        `max_rounds`: it was still improving after `max_rounds`.
        `same_optimum`: both ends were refitted to the same point. `failed`:
        the model fails along the best path (or its objective is infinite
        there, e.g. outside the support of a prior), which says nothing about
        the optima
    start, end
        The ends of the path, refitted from the given ones
    objective_start, objective_end
        Objective (loss + penalties) of the ends
    log_parameters
        Parameters whose distances are measured in log10 units, the others
        relative to the larger absolute value of both ends
    n_rounds
        Number of rounds of refits, 0 if the initial path connects the optima
    n_failed
        Number of failed refits and evaluations
    better_optimum
        Best parameters found on the way, if they improve on both ends. Then
        these are local optima: refit from here

    """

    images: pd.DataFrame
    delta: pd.Series
    barrier: float
    hump: float
    threshold: float
    alpha: float | None
    status: PathStatus
    start: dict[str, float]
    end: dict[str, float]
    objective_start: float
    objective_end: float
    log_parameters: list[str]
    n_rounds: int
    n_failed: int
    better_optimum: dict[str, float] | None = None

    @property
    def connected(self) -> bool:
        """Whether a path within the threshold of the better end was found."""
        return self.status in ("connected", "same_optimum")


###############################################################################
# Plane penalty
###############################################################################


@dataclass(frozen=True)
class _PlanePenalty(_Coordinates):
    """Keeps a refit near the plane through `center` normal to `tangent`.

    `weight_tangent · (t·(u - c))² + weight · ‖u - c‖²` in the coordinates u.
    """

    center: Array
    tangent: Array
    weight_tangent: float
    weight: float

    def _rows(self) -> Array:
        return np.vstack(
            [
                math.sqrt(2 * self.weight_tangent) * self.tangent,
                math.sqrt(2 * self.weight) * np.eye(len(self.center)),
            ]
        )

    def __call__(self, values: Array) -> float:
        return float(np.sum(self.residuals(values) ** 2) / 2)

    def residuals(self, values: Array) -> Array:
        return self._rows() @ (self.coordinates(values) - self.center)

    def jacobian(self, values: Array) -> Array:
        return self._rows() * self.derivative(values)


###############################################################################
# Paths
###############################################################################


@dataclass
class _Path:
    """Images joined by straight segments.

    `high` is the highest objective found inside each segment.
    """

    u: Array
    objective: Array
    high: Array
    final: bool = False

    @property
    def height(self) -> float:
        return float(max(self.objective.max(), self.high.max()))


def _arc_length(u: Array) -> Array:
    """Normalised arc length of the images."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(u, axis=0), axis=1))])
    return s / s[-1]


def _resample(u: Array, n: int) -> Array:
    """`n` images with equal distances along the path."""
    s = _arc_length(u)
    x = np.linspace(0, 1, n)
    out = np.column_stack([np.interp(x, s, col) for col in u.T])
    out[0], out[-1] = u[0], u[-1]
    return out


def _interior(u: Array, n: int) -> Array:
    """`n` points inside every segment, (n_segments, n, n_parameters)."""
    x = (np.arange(1, n + 1) / (n + 1))[None, :, None]
    return u[:-1, None, :] * (1 - x) + u[1:, None, :] * x


def _tangents(u: Array, objective: Array, level: float) -> Array:
    """Unit tangents of the interior images, pointing uphill along the path.

    Upwind differences with the energy-weighted blend at extrema (Henkelman &
    Jonsson 2000), which keep the path from kinking where it is steep.
    Central ones where the objective is level or unknown.
    """
    out = []
    for i in range(1, len(u) - 1):
        ahead, behind = u[i + 1] - u[i], u[i] - u[i - 1]
        tangent = u[i + 1] - u[i - 1]
        if np.isfinite(objective[i - 1 : i + 2]).all():
            up = objective[i + 1] - objective[i]
            down = objective[i - 1] - objective[i]
            large, small = max(abs(up), abs(down)), min(abs(up), abs(down))
            if large >= level:
                if up > 0 > down:
                    tangent = ahead
                elif up < 0 < down:
                    tangent = behind
                elif up > down:
                    tangent = large * ahead + small * behind
                else:
                    tangent = small * ahead + large * behind
        if (norm := float(np.linalg.norm(tangent))) == 0:
            tangent = u[-1] - u[0]
            norm = float(np.linalg.norm(tangent))
        out.append(tangent / norm)
    return np.array(out)


def _steepest(u: Array, objective: Array) -> float:
    """Steepest slope between neighbouring images, of the finite ones."""
    dist = np.linalg.norm(np.diff(u, axis=0), axis=1)
    ok = np.isfinite(objective[1:]) & np.isfinite(objective[:-1]) & (dist > 0)
    if not ok.any():
        return 0.0
    return float(np.max(np.abs(objective[1:][ok] - objective[:-1][ok]) / dist[ok]))


###############################################################################
# Tasks
###############################################################################


def _values(u: Array, problem: _Problem, coordinates: _Coordinates) -> dict[str, float]:
    """Parameters at u, within the bounds (which rounding can exceed)."""
    names = coordinates.names
    values = np.clip(coordinates.to_values(u), *_bound_arrays(names, problem.bounds))
    return dict(zip(names, values.tolist(), strict=True))


def _objective(u: Array, problem: _Problem, coordinates: _Coordinates) -> float:
    """Objective at u, infinite if the evaluation failed."""
    values = _values(u, problem, coordinates)
    res = problem.fit_result(deepcopy(problem.model), values, {})
    return math.inf if res is None or math.isnan(res.objective) else res.objective


def _objectives(
    points: Array, *, problem: _Problem, coordinates: _Coordinates
) -> list[float]:
    return [_objective(u, problem, coordinates) for u in points]


def _relax(
    task: tuple[_PlanePenalty, float], *, problem: _Problem
) -> tuple[Array, float, bool]:
    """Refit near the plane, moving by at most the given step.

    Returns the point, its objective and whether the refit failed, which
    leaves the point at the center.
    """
    penalty, max_step = task
    center = penalty.center
    res = problem.fit(
        deepcopy(problem.model), {}, _values(center, problem, penalty), extra=[penalty]
    )
    if res is None:
        return center, _objective(center, problem, penalty), True
    objective, pars = res
    step = penalty.coordinates(np.array([pars[k] for k in penalty.names])) - center
    if (length := float(np.linalg.norm(step))) > max_step:
        u = center + step * max_step / length
        return u, _objective(u, problem, penalty), False
    return center + step, objective, False


###############################################################################
# Search
###############################################################################


@dataclass
class _Search:
    """String method by refits constrained to planes normal to the path."""

    problem: _Problem
    coordinates: _Coordinates
    threshold: float
    # Objectives of both ends
    ends: tuple[float, float]
    parallel: bool
    max_workers: int | None
    n_failed: int = 0
    n_rounds: int = 0
    # Lowest point seen
    lowest: tuple[float, Array | None] = field(default=(math.inf, None))
    # Best densely checked path, which a path can only seem to improve on
    # while it is checked at fewer points
    checked: _Path | None = None

    @property
    def reference(self) -> float:
        """Objective of the better end."""
        return min(self.ends)

    def _record(self, u: Array, objective: Array) -> None:
        self.n_failed += int((~np.isfinite(objective)).sum())
        if len(objective) and objective.min() < self.lowest[0]:
            i = int(objective.argmin())
            self.lowest = (float(objective[i]), u[i])

    def connects(self, path: _Path) -> bool:
        return path.height - self.reference <= self.threshold

    def evaluate(self, points: Array) -> Array:
        chunks = [points[i : i + _CHUNK] for i in range(0, len(points), _CHUNK)]
        results = dict(
            parallelise(
                partial(
                    _objectives, problem=self.problem, coordinates=self.coordinates
                ),
                inputs=list(enumerate(chunks)),
                parallel=self.parallel,
                max_workers=self.max_workers,
                disable_tqdm=True,
            )
        )
        out = np.array([f for i in range(len(chunks)) for f in results[i]], dtype=float)
        self._record(points, out)
        return out

    def relax(
        self,
        centers: Array,
        tangents: Array,
        weights: Sequence[float],
        spacings: Sequence[float],
        max_steps: Sequence[float],
    ) -> tuple[Array, Array]:
        """Refitted centers and their objectives."""
        c = self.coordinates
        tasks = [
            (
                _PlanePenalty(
                    names=c.names,
                    log=c.log,
                    scale=c.scale,
                    center=u,
                    tangent=t,
                    weight_tangent=max(
                        _WEIGHT_TANGENT * self.threshold / h**2, _TANGENT_RATIO * w
                    ),
                    weight=w,
                ),
                cap,
            )
            for u, t, w, h, cap in zip(
                centers, tangents, weights, spacings, max_steps, strict=True
            )
        ]
        results = dict(
            parallelise(
                partial(_relax, problem=self.problem),
                inputs=list(enumerate(tasks)),
                parallel=self.parallel,
                max_workers=self.max_workers,
                tqdm_desc="optima path",
            )
        )
        u = np.array([results[i][0] for i in range(len(tasks))])
        objective = np.array([results[i][1] for i in range(len(tasks))], dtype=float)
        self.n_failed += sum(results[i][2] for i in range(len(tasks)))
        self._record(u, objective)
        return u, objective

    def paths(self, *images: tuple[Array, Array | None]) -> list[_Path]:
        """Paths through the images, evaluating the unknown objectives."""
        points = []
        for u, objective in images:
            if objective is None:
                points.append(u[1:-1])
            points.append(_interior(u, _CHECKS).reshape(-1, u.shape[1]))
        values = self.evaluate(np.concatenate(points))
        out, i = [], 0
        for u, objective in images:
            f = objective
            if f is None:
                n = len(u) - 2
                f = np.array([self.ends[0], *values[i : i + n], self.ends[1]])
                i += n
            n = (len(u) - 1) * _CHECKS
            high = values[i : i + n].reshape(-1, _CHECKS).max(axis=1)
            i += n
            out.append(_Path(u=u, objective=f, high=high))
        return out

    def round(self, path: _Path) -> tuple[_Path, _Path]:
        """The path with refitted images, and these redistributed evenly."""
        self.n_rounds += 1
        u, f, n = path.u, path.objective, len(path.u) - 2
        h = float(np.linalg.norm(np.diff(u, axis=0), axis=1).mean())
        if self.n_rounds == 1:
            tangents = _tangents(u, np.full(len(u), math.nan), 0.0)
            weight, max_step = _WEIGHT_CHORD * self.threshold / h**2, math.inf
        else:
            tangents = _tangents(u, f, _LEVEL * self.threshold)
            weight = max(self.threshold / h**2, _steepest(u, f) / h)
            max_step = h
        new_u, new_f = self.relax(
            u[1:-1], tangents, [weight] * n, [h] * n, [max_step] * n
        )
        relaxed_u = np.vstack([u[:1], new_u, u[-1:]])
        relaxed_f = np.array([f[0], *new_f, f[-1]])
        relaxed, even = self.paths(
            (relaxed_u, relaxed_f), (_resample(relaxed_u, n + 2), None)
        )
        return relaxed, even

    def refine(self, path: _Path) -> _Path:
        """Bisect segments crossing a ridge with refitted midpoints."""
        best = path
        for _ in range(_MAX_DEPTH):
            u, f = path.u, path.objective
            ridge = np.maximum(f[1:], f[:-1]) + _RIDGE * self.threshold
            idx = np.flatnonzero(path.high > ridge)
            lengths = np.linalg.norm(u[idx + 1] - u[idx], axis=1)
            idx, lengths = idx[lengths > 0], lengths[lengths > 0]
            if not len(idx):
                break
            mid_u, mid_f = self.relax(
                (u[idx] + u[idx + 1]) / 2,
                (u[idx + 1] - u[idx]) / lengths[:, None],
                (_WEIGHT_CHORD * self.threshold / (lengths / 2) ** 2).tolist(),
                (lengths / 2).tolist(),
                lengths.tolist(),
            )
            halves = np.stack([u[idx], mid_u, mid_u, u[idx + 1]], axis=1)
            points = np.concatenate(
                [_interior(half, _CHECKS) for half in halves.reshape(-1, 2, u.shape[1])]
            )
            high = self.evaluate(points.reshape(-1, u.shape[1]))
            high = high.reshape(-1, 2, _CHECKS).max(axis=2)
            new_high = path.high.copy()
            new_high[idx] = high[:, 0]
            path = _Path(
                u=np.insert(u, idx + 1, mid_u, axis=0),
                objective=np.insert(f, idx + 1, mid_f),
                high=np.insert(new_high, idx + 1, high[:, 1]),
            )
            if path.height < best.height:
                best = path
        return best

    def check(self, path: _Path) -> _Path:
        """The path checked densely between its images."""
        if path.final:
            return path
        points = _interior(path.u, _FINAL_CHECKS)
        high = self.evaluate(points.reshape(-1, path.u.shape[1]))
        high = high.reshape(-1, _FINAL_CHECKS).max(axis=1)
        return _Path(
            u=path.u,
            objective=path.objective,
            high=np.maximum(path.high, high),
            final=True,
        )

    def _keep(self, path: _Path) -> None:
        if self.checked is None or path.height < self.checked.height:
            self.checked = path

    def improve(self, path: _Path) -> _Path:
        """Refine and check a path that could connect the optima."""
        if path.objective.max() - self.reference > self.threshold:
            return path
        path = self.refine(path)
        if not self.connects(path):
            return path
        path = self.check(path)
        if not self.connects(path):
            # The dense check can find ridges the rounds' points missed
            path = min(path, self.check(self.refine(path)), key=_height)
        self._keep(path)
        return path

    def run(self, u: Array, max_rounds: int) -> tuple[_Path, PathStatus]:
        """Best path starting from the images `u`."""
        (initial,) = self.paths((u, None))
        best = self.improve(initial)
        path, reached, stalled = initial, best.height, 0
        status: PathStatus = "max_rounds"
        while not self.connects(best) and self.n_rounds < max_rounds:
            relaxed, even = self.round(path)
            best = min(best, self.improve(min(relaxed, even, key=_height)), key=_height)
            # The first pass can jump between valleys, then start over without it
            first = self.n_rounds == 1
            path = initial if first and even.height > initial.height else even
            margin = _PROGRESS * max(self.threshold, best.height - self.reference)
            if best.height < reached - margin:
                reached, stalled = best.height, 0
            else:
                stalled += 1
            if stalled >= _PATIENCE:
                status = "no_path_found"
                break
        if not best.final:
            self._keep(self.check(self.refine(best)))
        if self.checked is not None:
            best = self.checked
        if not math.isfinite(best.height):
            return best, "failed"
        return best, "connected" if self.connects(best) else status


def _height(path: _Path) -> float:
    return path.height


###############################################################################
# Entry point
###############################################################################


def _initial_images(
    initial_path: pd.DataFrame | None,
    *,
    ends: Array,
    problem: _Problem,
    coordinates: _Coordinates,
    n_images: int,
) -> Array:
    if initial_path is None:
        return _resample(ends, n_images)
    names = coordinates.names
    if sorted(map(str, initial_path.columns)) != sorted(names):
        msg = (
            f"initial_path needs the columns {names}, got {list(initial_path.columns)}"
        )
        raise ValueError(msg)
    values = initial_path.loc[:, names].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, coordinates.log] <= 0).any():
        msg = "initial_path has to be finite, and positive for log parameters"
        raise ValueError(msg)
    values = np.clip(values, *_bound_arrays(names, problem.bounds))
    # Ends in initial_path only add a short segment to the refitted ones
    return _resample(
        np.vstack([ends[:1], coordinates.coordinates(values), ends[1:]]), n_images
    )


def optima_path(
    model: _Model,
    data: Data,
    start: fit.Fit | Mapping[str, float],
    end: fit.Fit | Mapping[str, float],
    *,
    loss_fn: LossFn | None = None,
    n_images: int = 15,
    alpha: float = 0.95,
    threshold: float | None = None,
    max_rounds: int = 30,
    initial_path: pd.DataFrame | None = None,
    minimizer: MinimizerProtocol | None = None,
    y0: dict[str, float] | None = None,
    protocol: pd.DataFrame | None = None,
    runner: Any | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    transform: Transform | None = "log",
    postprocess_fn: PostprocessFn | None = None,
    standard_scale: bool = True,
    parallel: bool = True,
    max_workers: int | None = None,
    callback: Callback | None = None,
) -> OptimaPath:
    """Path of low objective between two optima, and the barrier along it.

    Multistart fits often return several optima with a similar objective. If a
    path between two of them stays within `threshold` of the better one, they
    belong to one flat valley and the parameters are non-identifiable. If
    none is found, they may be distinct solutions.

    Both ends are refitted first. The path is a chain of `n_images` parameter
    sets, straight at first. In each round, every image is refitted close to
    the plane through it that is normal to the path, and the images are
    redistributed evenly. The path's height is the highest objective of the
    images and of points between them. The search stops once a path stays
    within the threshold (checked at 20 points between neighbouring images),
    when the best path hasn't improved for 3 rounds, or after `max_rounds`.

    `connected` is constructive, up to the sampling of the path. The opposite
    isn't a proof: there may be a path the search didn't find. `barrier` is an
    upper bound of the lowest barrier, and not minimized further once the
    optima are connected.

    Distances are measured in log10 units for parameters with a `log`
    transform, and relative to the larger absolute value of both ends for the
    others.

    Parameters
    ----------
    model
        The model, which isn't modified
    data
        A Series fits a steady state, a DataFrame (indexed by time) a time
        course, or a protocol time course if `protocol` is given. Several
        data sets are fitted jointly: a mapping of names to data or
        `fit.Condition`s (with their own initial values, protocol,
        parameters and noise)
    start, end
        Fitted parameters (and initial values) of both optima, e.g. fit
        results, with the same names. They are refitted first, so they only
        need to be close to the optima
    loss_fn
        Loss of the fits, the same as for the optima
    n_images
        Number of parameter sets along the path, including both ends
    alpha
        Confidence level of the threshold `chi2.ppf(alpha, 1) / 2`, for
        likelihood losses (`fit.GaussianNll`). One degree of freedom is
        stricter than one per parameter, pass `threshold` for the latter
    threshold
        Barrier up to which the optima count as connected, required for losses
        that aren't likelihoods
    max_rounds
        Maximum number of rounds, each refitting all images
    initial_path
        Parameter sets to start from instead of the straight path, with the
        parameters as columns, with or without the ends. Resampled to
        `n_images`. E.g. to try a path around a barrier
    minimizer
        Local minimizer of the fits, `fit.LeastSquaresMinimizer()` by default.
        It needs a sum-of-squares loss (`fit.GaussianNll`, `mean_squared`),
        use `fit.LocalScipyMinimizer()` for others. Global and derivative-free
        minimizers are unsuited, as the refits are confined to thin slabs
    y0
        Initial conditions of the fits. Variables in `start` are fitted
        initial values, as in the fit functions
    protocol
        Protocol of a protocol time course
    runner
        How the model is simulated, see `mxlpy.runners`
    bounds
        Bounds of the fits per parameter, which the path stays in
    prior
        Priors of the parameters, as in the fit functions
    penalty
        Further penalties, as in the fit functions
    transform
        `log` (or per parameter) to fit these parameters and measure their
        distances in log10 space; parameters that can be non-positive need
        `"linear"`
    postprocess_fn
        Applied to the simulation before the loss, as in the fit functions
    standard_scale
        Whether to standard-scale data and prediction, as in the fit
        functions. Likelihood losses are never scaled
    parallel
        Whether to refit the images in parallel
    max_workers
        Maximum number of worker processes
    callback
        Called with a `FitEvent` after every evaluation of a refit and at the
        end of every refit, see `mxlpy.fit.callbacks`, but not for the points
        evaluated along the path. Has to be picklable with `parallel=True`

    Examples
    --------
        >>> path = identify.optima_path(model, data, fit_a, fit_b, loss_fn=nll)
        >>> path.status, path.barrier
        >>> plot.optima_path(path)

    """
    with _pool_scope(parallel=parallel, max_workers=max_workers):
        if n_images < 3:  # noqa: PLR2004
            msg = f"n_images has to be at least 3 (with both ends), got {n_images}"
            raise ValueError(msg)
        if max_rounds < 1:
            msg = f"max_rounds has to be positive, got {max_rounds}"
            raise ValueError(msg)
        p_start, p_end = start_values(start), start_values(end)
        if set(p_start) != set(p_end):
            msg = (
                "start and end need the same names, only one has "
                f"{sorted(set(p_start) ^ set(p_end))}"
            )
            raise ValueError(msg)
        p_end = {k: p_end[k] for k in p_start}
        if threshold is None:
            threshold = likelihood_threshold(
                condition_losses(data, loss_fn), alpha, "Thresholds from alpha"
            )
            used_alpha: float | None = alpha
        else:
            threshold = check_threshold(threshold)
            used_alpha = None
        problem = setup_problem(
            model,
            data,
            p_start,
            loss_fn=loss_fn,
            minimizer=minimizer,
            y0=y0,
            protocol=protocol,
            runner=runner,
            bounds=bounds,
            prior=prior,
            penalty=penalty,
            transform=transform,
            postprocess_fn=postprocess_fn,
            standard_scale=standard_scale,
            callback=callback,
        )
        log = _log_names(p_start, transform) | _log_names(p_end, transform)
        objective_start, p_start = refit(problem, p_start)
        objective_end, p_end = refit(problem, p_end)

        names = list(p_start)
        values = np.array([[p[k] for k in names] for p in (p_start, p_end)])
        is_log = np.array([k in log for k in names])
        scale = np.abs(values).max(axis=0)
        coordinates = _Coordinates(
            names=names,
            log=is_log,
            scale=np.where(is_log | (scale == 0), 1.0, scale),
        )
        ends = coordinates.coordinates(values)
        reference = min(objective_start, objective_end)
        search = _Search(
            problem=problem,
            coordinates=coordinates,
            threshold=threshold,
            ends=(objective_start, objective_end),
            parallel=parallel,
            max_workers=max_workers,
        )
        status: PathStatus = "same_optimum"
        if float(np.linalg.norm(ends[1] - ends[0])) < _SAME:
            u, objective = ends, np.array([objective_start, objective_end])
            index = np.array([0.0, 1.0])
            barrier = hump = 0.0
        else:
            path, status = search.run(
                _initial_images(
                    initial_path,
                    ends=ends,
                    problem=problem,
                    coordinates=coordinates,
                    n_images=n_images,
                ),
                max_rounds,
            )
            u, objective = path.u, path.objective
            index = _arc_length(u)
            barrier = path.height - reference
            hump = path.height - max(objective_start, objective_end)

        better = None
        lowest, at = search.lowest
        if at is not None and lowest < reference - BETTER_OPTIMUM * threshold:
            better = _values(at, problem, coordinates)
            warnings.warn(
                "The path found a better fit than both ends, which are local optima. "
                "Refit from OptimaPath.better_optimum and search again",
                stacklevel=2,
            )
        images = pd.DataFrame(
            [_values(i, problem, coordinates) for i in u],
            index=pd.Index(index, name="arc_length"),
            columns=names,
        )
        images.iloc[0], images.iloc[-1] = values[0], values[1]
        return OptimaPath(
            images=images,
            delta=pd.Series(objective - reference, index=images.index, name="delta"),
            barrier=barrier,
            hump=hump,
            threshold=threshold,
            alpha=used_alpha,
            status=status,
            start=p_start,
            end=p_end,
            objective_start=objective_start,
            objective_end=objective_end,
            log_parameters=sorted(log),
            n_rounds=search.n_rounds,
            n_failed=search.n_failed,
            better_optimum=better,
        )
