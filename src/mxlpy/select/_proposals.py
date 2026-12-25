# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""From a learned correction to readable candidate mechanisms (sparse regression) (#268).

`propose_mechanisms` turns a correction of `select.adequacy` into ordinary
MxlPy models with symbolic terms in place of the network:

1. Rows: every data set's corrected model is re-simulated at 200 points
   inside its data time range (at its data times if that fails; the fit's
   stored predictions hold only the observed columns). The species
   (variables and the "inputs", parameters whose value differs between the
   data sets), the reaction rates and the block's contribution Δ are read
   there.
2. Screen: the library is evaluated on the species divided by their RMS
   (pooled over all rows). An `"additive X"` correction regresses Δ on rate
   terms, a `"relative R"` correction on v_R·(g - 1) of inhibition /
   activation factors g. Features and target are normalised, every data set
   has the same weight. Subsets of at most `max_terms` terms are searched
   by least squares, exhaustively (pre-screened by STLSQ if there are too
   many); every normalised coefficient has to reach STLSQ's threshold 0.1
   and factors have to act in their own direction. Subsets are scored by
   AICc = n·log(MSE) + 2k + 2k(k + 1)/(n - k - 1), n the number of data
   points. Only the best grid variant per (template, species) is kept;
   every number of terms gets an equal share of the proposals (Δ is the
   network's estimate, whose shape error rewards extra terms, so the refit
   compares sizes), at most two per family (species, signs).
3. Refit: the base model with the proposed terms (in real units, Km / Ki /
   Ka back-scaled) is refitted with the base model in one `select.compare`,
   with the Gaussian NLL of the noise, the bounds and the priors of the
   adequacy check, and ranked by AICc.

A `hidden_states=k` correction is history-dependent, so instead of terms
every "missing intermediate" template is refitted: a reaction producing z
instead of one of its products y, plus z → y with rate k_z·z.

Proposals are hypotheses: the structure search used the same data as the
refit, so their criteria overstate the evidence. Designs
(`design.discriminate`) decide between them.

References
----------
- Sequentially thresholded least squares (STLSQ): Brunton, Proctor & Kutz (2016).
  Discovering governing equations from data by sparse identification of nonlinear
  dynamical systems. PNAS 113(15). https://doi.org/10.1073/pnas.1517384113
- AICc: Hurvich & Tsai (1989). Regression and time series model selection in small
  samples. Biometrika 76(2). https://doi.org/10.1093/biomet/76.2.297
"""

from __future__ import annotations

import inspect
import itertools
import math
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import sympy

from mxlpy import fit
from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy.analysis import _conditions
from mxlpy.distributions import LogUniform
from mxlpy.fit._augmented import _scenario_runner, _simulate, _with_root_edits
from mxlpy.fit.abstract import as_conditions
from mxlpy.fit.residuals import predicted
from mxlpy.select._adequacy import BLOCK
from mxlpy.select._select import compare
from mxlpy.simulation import _simulation_times

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mxlpy.distributions import Distribution
    from mxlpy.minimizers.abstract import Bounds
    from mxlpy.select._adequacy import Adequacy
    from mxlpy.select._select import Selection
    from mxlpy.types import DynamicModel

__all__ = ["Proposals", "RateLawLibrary", "propose_mechanisms"]

_N_ROWS = 200
_EXHAUSTIVE_MAX = 200_000
_STLSQ_THRESHOLD = 0.1
_STLSQ_ITERATIONS = 10
_SCREEN_THRESHOLDS = (0.1, 0.03, 0.01)
_SCREEN_CAP = 40
_MAX_CONDITION = 1e8
_PER_FAMILY = 2
_MAX_TEMPLATES = 30
_HILL_BOUNDS = (1.0, 6.0)
_LINEAR_REGIME = 10.0
_NOTHING = 1e-12
_DECADE = 10.0

_TEMPLATE_NAMES = {
    "constant": "constant",
    "mass_action": "mass action",
    "mass_action_2": "mass action",
    "mm": "MM",
    "hill": "Hill",
    "mm_inhibited": "inhibited MM",
}
_FACTOR_NAMES = {"inhibition": "inhibition", "activation": "activation"}


###############################################################################
# Library
###############################################################################


def _constant() -> float:
    return 1.0


def _mass_action(x: Any) -> Any:
    return x


def _mass_action_2(x: Any, y: Any) -> Any:
    return x * y


def _mm(x: Any, km: Any) -> Any:
    return x / (km + x)


def _hill(x: Any, km: Any, n: Any) -> Any:
    return x**n / (km**n + x**n)


def _mm_inhibited(x: Any, y: Any, km: Any, ki: Any) -> Any:
    return x / (km + x) / (1 + y / ki)


def _inhibition(y: Any, ki: Any, n: Any) -> Any:
    return 1 / (1 + (y / ki) ** n)


def _activation(y: Any, a: Any, ka: Any) -> Any:
    return 1 + a * y / (ka + y)


@dataclass(frozen=True)
class _Feature:
    """One library column: a template on species slots with grid values."""

    name: str
    template: str
    kind: Literal["rate", "factor"]
    species: tuple[str, ...]
    params: dict[str, float]


@dataclass(kw_only=True)
class RateLawLibrary:
    """Biochemical rate-law terms to regress a learned correction on.

    Each term is a function of species slots (its positional arguments that
    aren't grid parameters) and of the grid parameters, written with plain
    arithmetic so that it works on arrays and on sympy symbols. It is
    evaluated on every ordered tuple of species (variables and inputs),
    divided by their RMS, and on every combination of its grid values.

    A `"rate"` term f is a rate added to an `"additive X"` correction's
    target as ± k·f (k > 0). A `"factor"` term g multiplies the rate v_R of a
    `"relative R"` correction's target: the regression feature is
    v_R·(g - 1) and the proposed model uses g exactly (the product of the
    factors with several).

    Grid parameters are dimensionless (the species are scaled by their
    RMS). Those in `scaled_by` have the unit of a species slot and are
    back-scaled (times the slot's RMS) in the proposed model. Every grid
    parameter is refitted: `n` (Hill coefficients) within [1, 6] from its
    grid value, the others log-uniformly within one decade of it, `a` (the
    gain of a factor linear in it) from its grid value times the regression
    coefficient.

    Attributes
    ----------
    terms
        Term functions by name
    grids
        Grid values of each term's parameters
    kinds
        `"rate"` or `"factor"` per term
    scaled_by
        Species slot of each dimensional grid parameter, by term

    """

    terms: dict[str, Callable[..., Any]] = field(default_factory=dict)
    grids: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    kinds: dict[str, Literal["rate", "factor"]] = field(default_factory=dict)
    scaled_by: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that grids, kinds and scales refer to the terms."""
        for label, items in (
            ("grids", self.grids),
            ("kinds", self.kinds),
            ("scaled_by", self.scaled_by),
        ):
            if unknown := sorted(set(items) - set(self.terms)):
                msg = f"{label} of unknown terms {unknown}"
                raise ValueError(msg)
        if missing := sorted(set(self.terms) - set(self.kinds)):
            msg = f"Terms without a kind ('rate' or 'factor'): {missing}"
            raise ValueError(msg)
        if bad := sorted(
            k for k, v in self.kinds.items() if v not in ("rate", "factor")
        ):
            msg = f"Kinds have to be 'rate' or 'factor', check {bad}"
            raise ValueError(msg)
        for name, fn in self.terms.items():
            args = list(inspect.signature(fn).parameters)
            grid = self.grids.get(name, {})
            if unknown := sorted(set(grid) - set(args)):
                msg = f"Grid parameters {unknown} aren't arguments of term {name!r}"
                raise ValueError(msg)
            if empty := sorted(k for k, v in grid.items() if not v):
                msg = f"Empty grids {empty} of term {name!r}"
                raise ValueError(msg)
            slots = self._slots(name)
            for param, slot in self.scaled_by.get(name, {}).items():
                if param not in grid or slot not in slots:
                    msg = (
                        f"scaled_by of term {name!r}: {param!r} has to be a grid "
                        f"parameter and {slot!r} one of the species slots {slots}"
                    )
                    raise ValueError(msg)

    @classmethod
    def default(cls) -> RateLawLibrary:
        """Mass action, MM / Hill / inhibited MM rates and inhibition / activation factors.

        Rates: a constant, x, x·y, x/(km + x), x^n/(km^n + x^n) (n = 2, 4)
        and x/(km + x)/(1 + y/ki); km on {0.1, 0.3, 1, 3, 10} (ki, km of
        the inhibited MM on {0.1, 1, 10}). Factors: inhibition
        1/(1 + (y/ki)^n) with n = 1, 2, 4, and activation 1 + a·y/(ka + y);
        ki, ka on {0.1, 0.3, 1, 3, 10}.
        """
        k = [0.1, 0.3, 1.0, 3.0, 10.0]
        coarse = [0.1, 1.0, 10.0]
        return cls(
            terms={
                "constant": _constant,
                "mass_action": _mass_action,
                "mass_action_2": _mass_action_2,
                "mm": _mm,
                "hill": _hill,
                "mm_inhibited": _mm_inhibited,
                "inhibition": _inhibition,
                "activation": _activation,
            },
            grids={
                "mm": {"km": k},
                "hill": {"km": k, "n": [2.0, 4.0]},
                "mm_inhibited": {"km": coarse, "ki": coarse},
                "inhibition": {"ki": k, "n": [1.0, 2.0, 4.0]},
                "activation": {"a": [1.0], "ka": k},
            },
            kinds={
                "constant": "rate",
                "mass_action": "rate",
                "mass_action_2": "rate",
                "mm": "rate",
                "hill": "rate",
                "mm_inhibited": "rate",
                "inhibition": "factor",
                "activation": "factor",
            },
            scaled_by={
                "mm": {"km": "x"},
                "hill": {"km": "x"},
                "mm_inhibited": {"km": "x", "ki": "y"},
                "inhibition": {"ki": "y"},
                "activation": {"ka": "y"},
            },
        )

    def features(self, states: pd.DataFrame) -> pd.DataFrame:
        """Every term evaluated on the states (columns: term with its grid values).

        The states are divided by their RMS first. Rate terms give f, factors
        g - 1. Columns that aren't finite everywhere, are constant zero or
        repeat an earlier column (e.g. x·y and y·x) are dropped.
        """
        columns = self._features(states)
        return pd.DataFrame(
            {f.name: v for f, v in columns}, index=states.index, dtype=float
        )

    def _slots(self, name: str) -> list[str]:
        grid = self.grids.get(name, {})
        return [
            a for a in inspect.signature(self.terms[name]).parameters if a not in grid
        ]

    def _features(
        self, states: pd.DataFrame, kind: Literal["rate", "factor"] | None = None
    ) -> list[tuple[_Feature, np.ndarray]]:
        rms = np.sqrt(np.mean(np.square(states.to_numpy(dtype=float)), axis=0))
        species = [
            s
            for s, r in zip(states.columns, rms, strict=True)
            if math.isfinite(r) and r > 0
        ]
        scaled = {
            s: states[s].to_numpy(dtype=float) / r
            for s, r in zip(states.columns, rms, strict=True)
        }
        n = len(states)
        out: list[tuple[_Feature, np.ndarray]] = []
        for name, fn in self.terms.items():
            if kind is not None and self.kinds[name] != kind:
                continue
            grid = self.grids.get(name, {})
            for combo in itertools.product(species, repeat=len(self._slots(name))):
                for values in itertools.product(*grid.values()):
                    params = dict(zip(grid, values, strict=True))
                    with np.errstate(all="ignore"):
                        raw = fn(*(scaled[s] for s in combo), **params)
                        col = np.broadcast_to(np.asarray(raw, dtype=float), (n,)).copy()
                    if self.kinds[name] == "factor":
                        col -= 1.0
                    if not np.all(np.isfinite(col)) or not np.any(col):
                        continue
                    if any(np.array_equal(col, v) for _, v in out):
                        continue
                    out.append(
                        (
                            _Feature(
                                name=_column_name(name, combo, params),
                                template=name,
                                kind=self.kinds[name],
                                species=combo,
                                params=params,
                            ),
                            col,
                        )
                    )
        return out


def _column_name(
    template: str, species: tuple[str, ...], params: dict[str, float]
) -> str:
    inner = ", ".join(species)
    if params:
        inner += "; " + ", ".join(f"{k}={v:g}" for k, v in params.items())
    return f"{template}({inner})"


###############################################################################
# Result
###############################################################################


@dataclass(kw_only=True)
class Proposals:
    """Ranked mechanism proposals.

    Attributes
    ----------
    table
        One row per proposal plus `"base"` (index: the label, the key of
        `rivals()`), sorted by the refitted AICc: the library columns of the
        proposed `terms` (screen grid values), their `target` and
        `mechanism` (`"additive"`, `"relative"` or `"intermediate"`), the
        screen's AICc (`screen_aicc`) and R² of the normalised correction
        (`r2`), the number of refitted parameters (`n_params`), the NLL of
        the data (`nll`), `aicc` and `delta_aicc`; `conserves_mass` (False for
        additive sources / sinks) and `linear_regime` (a fitted Km / Ki above
        ten times its species' maximum: only the ratio k/Km is identifiable).
        A failed refit has NaN `nll` / `aicc`. There are no Akaike weights:
        the structure search used the same data, so they would overstate the
        evidence

    """

    table: pd.DataFrame
    _selection: Selection = field(repr=False)
    _base: tuple[DynamicModel, fit.Fit] = field(repr=False)
    _corrected: tuple[DynamicModel, fit.Fit] | None = field(repr=False)
    _correction: str = field(default="", repr=False)

    def rivals(
        self, *, include_base: bool = True, include_corrected: bool = False
    ) -> dict[str, tuple[DynamicModel, fit.Fit]]:
        """Refitted rivals (proposals, base, corrected), usable as `model=` of designs.

        Every proposal whose refit didn't fail by its label, with the fitted
        values set, then `"base"` (refitted alongside the proposals) and with
        `include_corrected` `"corrected: <correction>"`, the augmented model
        of the adequacy check (its parameters include the network weights,
        see `Adequacy.weights`).
        """
        out: dict[str, tuple[DynamicModel, fit.Fit]] = {}
        for label in self.table.index:
            if label == "base":
                continue
            if (pair := self._candidate(str(label))) is not None:
                out[str(label)] = pair
        if include_base:
            pair = self._candidate("base")
            if pair is None:
                model, base = self._base
                model = deepcopy(model)
                pair = (
                    model,
                    cast(
                        "fit.Fit",
                        fit.Fit(
                            model=model, best_pars=dict(base.best_pars), loss=base.loss
                        ),
                    ),
                )
            out["base"] = pair
        if include_corrected and self._corrected is not None:
            model, corrected = self._corrected
            model = deepcopy(model)
            out[f"corrected: {self._correction}"] = (
                model,
                cast(
                    "fit.Fit",
                    fit.Fit(
                        model=model,
                        best_pars=dict(corrected.best_pars),
                        loss=corrected.loss,
                    ),
                ),
            )
        return out

    def _candidate(self, label: str) -> tuple[DynamicModel, fit.Fit] | None:
        candidate = self._selection.candidates.get(label)
        if candidate is None or not math.isfinite(candidate.loss):
            return None
        model = cast("DynamicModel", deepcopy(candidate.model))
        return model, cast(
            "fit.Fit",
            fit.Fit(
                model=model, best_pars=dict(candidate.best_pars), loss=candidate.loss
            ),
        )


###############################################################################
# Proposals
###############################################################################


@dataclass(kw_only=True)
class _Rows:
    """Dense rows of all data sets: species, the correction and its targets' base values."""

    states: pd.DataFrame
    delta: pd.DataFrame
    base: pd.DataFrame
    weight: np.ndarray
    span: float


@dataclass(kw_only=True)
class _Candidate:
    """A screened term subset with its back-scaled coefficients."""

    features: list[_Feature]
    coefficients: list[float]
    screen_aicc: float
    r2: float

    @property
    def key(self) -> frozenset[tuple[str, tuple[str, ...]]]:
        return frozenset((f.template, f.species) for f in self.features)

    @property
    def family(self) -> tuple[frozenset[str], tuple[int, ...]]:
        species = frozenset(s for f in self.features for s in f.species)
        return species, tuple(sorted(int(np.sign(c)) for c in self.coefficients))


@dataclass(kw_only=True)
class _Proposal:
    """A proposed model with its starts, bounds and table entries."""

    label: str
    model: DynamicModel
    p0: dict[str, float | Distribution]
    bounds: Bounds
    terms: list[str]
    target: str
    mechanism: str
    screen_aicc: float = math.nan
    r2: float = math.nan
    conserves_mass: bool = True
    scaled: dict[str, str] = field(default_factory=dict)


def propose_mechanisms(
    adequacy: Adequacy,
    *,
    correction: str,
    library: RateLawLibrary | None = None,
    max_terms: int = 2,
    n_proposals: int = 5,
) -> Proposals:
    """STLSQ / best subset on the learned correction, then refit the full model and rank.

    A hidden-state correction is matched against "intermediate" structure
    templates (an extra species between a reaction and one of its
    products) instead, all of which are refitted. See the module docstring
    for the screen, the refit and the caveats: proposals are hypotheses,
    designs decide.

    Parameters
    ----------
    adequacy
        Result of `select.adequacy`
    correction
        Name of the correction to explain (a row of `Adequacy.table`); any
        fitted correction works, with a warning if it isn't `best`
    library
        Rate-law library (default `RateLawLibrary.default()`)
    max_terms
        Maximum number of terms per proposal
    n_proposals
        Number of proposals refitted and ranked

    """
    if max_terms < 1 or n_proposals < 1:
        msg = f"max_terms and n_proposals have to be at least 1, got {max_terms} and {n_proposals}"
        raise ValueError(msg)
    lib = RateLawLibrary.default() if library is None else library
    augmented = adequacy._fit(correction)  # noqa: SLF001
    if correction != adequacy.best:
        warnings.warn(
            f"Proposing mechanisms for {correction!r}, but the adequacy check selected {adequacy.best!r}",
            UserWarning,
            stacklevel=2,
        )
    block = augmented.model.get_raw_hidden_states(as_copy=False)[BLOCK]
    hidden = block.n_hidden > 0
    if not hidden and not lib.terms:
        msg = "The rate-law library is empty"
        raise ValueError(msg)
    rows = _states(adequacy, correction)
    scale = max(
        (abs(s) for s in augmented.scales.values() if math.isfinite(s)), default=1.0
    )
    delta = rows.delta.to_numpy(dtype=float)
    if not np.sqrt(np.mean(np.square(delta))) >= _NOTHING * scale:
        msg = (
            f"The correction {correction!r} is zero along the data: nothing to explain"
        )
        raise ValueError(msg)
    base, base_fit = adequacy.model("base")
    n_data = _n_data(adequacy._data)  # noqa: SLF001

    if hidden:
        proposals = list(_hidden_to_intermediate(adequacy, correction).values())
    else:
        target = block.targets[0]
        mechanism = cast(str, block.mechanism.name)
        kind: Literal["rate", "factor"] = (
            "rate" if mechanism == "additive" else "factor"
        )
        candidates = _best_subset(
            lib,
            rows,
            target,
            kind=kind,
            max_terms=max_terms,
            n=n_proposals,
            n_data=n_data,
        )
        proposals = [
            _build_model(base, c, lib, rows, target=target, mechanism=mechanism)
            for c in candidates
        ]
    if not proposals:
        warnings.warn(
            f"No proposals for {correction!r}: only the base model is refitted",
            UserWarning,
            stacklevel=2,
        )
    _unique_labels(proposals)

    p0: dict[str, float | Distribution] = {
        k: float(v) for k, v in base_fit.best_pars.items()
    }
    settings = adequacy._settings  # noqa: SLF001
    bounds: Bounds = dict(settings.bounds or {})
    for p in proposals:  # ranked: the higher-ranked proposal's start wins
        for k, v in p.p0.items():
            p0.setdefault(k, v)
        for k, b in p.bounds.items():
            bounds.setdefault(k, b)
    models = {p.label: p.model for p in proposals} | {"base": base}
    selection = compare(
        models,
        adequacy._data,  # noqa: SLF001
        p0,
        bounds=bounds,
        prior=settings.prior,
    )

    table = _table(proposals, selection, rows)
    if failed := [
        p.label for p in proposals if not math.isfinite(selection[p.label].loss)
    ]:
        warnings.warn(
            f"Refitting failed for {failed}: NaN in the table, not among the rivals",
            RuntimeWarning,
            stacklevel=2,
        )
    return Proposals(
        table=table,
        _selection=selection,
        _base=(base, base_fit),
        _corrected=adequacy.model(correction),
        _correction=correction,
    )


def _n_data(data: fit.Data) -> int:
    """Number of data points (finite entries) of all data sets, as `compare` counts them."""
    return sum(
        int(np.isfinite(cast(pd.DataFrame, c.data).to_numpy(dtype=float)).sum())
        for c in as_conditions(data).values()
    )


def _unique_labels(proposals: list[_Proposal]) -> None:
    seen: dict[str, int] = {}
    for p in proposals:
        n = seen[p.label] = seen.get(p.label, 0) + 1
        if n > 1:
            p.label = f"{p.label} ({n})"


def _table(
    proposals: list[_Proposal], selection: Selection, rows: _Rows
) -> pd.DataFrame:
    """One row per proposal plus "base", sorted by the refitted AICc."""
    maxima = dict(
        zip(
            rows.states.columns,
            np.abs(rows.states.to_numpy(dtype=float)).max(axis=0).tolist(),
            strict=True,
        )
    )
    records = []
    for p in [*proposals, None]:
        label = "base" if p is None else p.label
        candidate = selection[label]
        ok = math.isfinite(candidate.loss)
        linear = False
        if p is not None and ok:
            linear = any(
                candidate.best_pars.get(k, math.nan) > _LINEAR_REGIME * maxima[s]
                for k, s in p.scaled.items()
            )
        records.append(
            {
                "label": label,
                "terms": [] if p is None else list(p.terms),
                "target": "" if p is None else p.target,
                "mechanism": "" if p is None else p.mechanism,
                "screen_aicc": math.nan if p is None else p.screen_aicc,
                "r2": math.nan if p is None else p.r2,
                "n_params": candidate.n_parameters,
                "nll": candidate.loss if ok else math.nan,
                "aicc": candidate.aicc if ok else math.nan,
                "conserves_mass": True if p is None else p.conserves_mass,
                "linear_regime": linear,
            }
        )
    df = pd.DataFrame.from_records(records).set_index("label")
    df.insert(
        df.columns.get_loc("aicc") + 1,  # type: ignore[arg-type]
        "delta_aicc",
        df["aicc"] - df["aicc"].min(),
    )
    return df.sort_values("aicc", kind="stable", na_position="last")


def _stlsq(features: pd.DataFrame, target: pd.Series, *, threshold: float) -> pd.Series:
    """Sequentially thresholded least squares coefficients.

    Least squares, then coefficients with |c| < threshold are set to zero
    and the rest refitted, until nothing changes (at most 10 rounds).
    """
    a = features.to_numpy(dtype=float)
    b = target.to_numpy(dtype=float)
    active = np.ones(a.shape[1], dtype=bool)
    coef = np.zeros(a.shape[1])
    for _ in range(_STLSQ_ITERATIONS):
        coef = np.zeros(a.shape[1])
        if active.any():
            coef[active] = np.linalg.lstsq(a[:, active], b, rcond=None)[0]
        small = np.abs(coef) < threshold
        if not (active & small).any():
            break
        active &= ~small
    return pd.Series(coef, index=features.columns, dtype=float)


def _states(adequacy: Adequacy, correction: str) -> _Rows:
    """Species, correction and base values of its targets on dense rows of every data set.

    Each data set's corrected model is simulated at 200 points inside its
    data time range (at the data times if that fails). Species are the
    variables (hidden states excluded) and the inputs: parameters whose
    value differs between the data sets.
    """
    augmented = adequacy._fit(correction)  # noqa: SLF001
    block = augmented.model.get_raw_hidden_states(as_copy=False)[BLOCK]
    hidden = set(block.state_names(BLOCK))
    targets = list(block.targets)
    terms = [f"{BLOCK}_{t}" for t in targets]
    relative = block.mechanism.name == "relative"
    conditions = as_conditions(adequacy._data)  # noqa: SLF001
    variables = [v for v in augmented.model.get_variable_names() if v not in hidden]
    inputs = _inputs(augmented.models, set(block.weight_names(BLOCK)))

    states, deltas, bases, weights = [], [], [], []
    spans = []
    for name, cond in conditions.items():
        part = augmented.models[name]
        times = np.asarray(cond.data.index, dtype=float)
        spans.append(float(times.max() - times.min()))
        sim = None
        for grid, label in (
            (np.linspace(times.min(), times.max(), _N_ROWS), "dense"),
            (np.unique(times), "data"),
        ):
            try:
                sim = _simulate_at(part, cond, grid)
                break
            except Exception as e:  # noqa: BLE001
                warnings.warn(
                    f"Simulating data set {name!r} at the {label} times failed ({e})",
                    RuntimeWarning,
                    stacklevel=3,
                )
        if sim is None:
            continue
        frame = predicted(sim, [])
        inside = frame.index.to_numpy(dtype=float)
        frame = frame.loc[(inside >= times.min()) & (inside <= times.max())]
        index = pd.MultiIndex.from_product(
            [[name], frame.index.to_numpy(dtype=float)], names=["data", "time"]
        )
        s = frame.loc[:, variables].copy()
        values = part.get_parameter_values()
        for p in inputs:
            s[p] = values[p]
        s.index = index
        d = frame.loc[:, terms].copy()
        d.columns = targets
        d.index = index
        b = pd.DataFrame(np.nan, index=index, columns=targets)
        if relative:
            b = _target_values(part, sim, frame, d, targets)
            b.index = index
        states.append(s)
        deltas.append(d)
        bases.append(b)
        weights.append(np.full(len(s), 1.0 / len(s)))
    if not states:
        msg = f"No data set of {correction!r} could be simulated"
        raise ValueError(msg)
    return _Rows(
        states=pd.concat(states),
        delta=pd.concat(deltas),
        base=pd.concat(bases),
        weight=np.concatenate(weights),
        span=max(spans),
    )


def _simulate_at(
    model: DynamicModel, condition: fit.Condition, times: np.ndarray
) -> Any:
    """Simulation of a data set's model (scenario included) at `times`."""
    index = pd.Index(times)
    if (scenario := condition.scenario) is None:
        return _simulate(model, index, condition.protocol, None)
    return _conditions.simulate(
        _with_root_edits(deepcopy(model), scenario),
        scenario,
        _simulation_times(index),
        _scenario_runner(model, None, None),
    ).unwrap_or_err()


def _inputs(models: Mapping[str, DynamicModel], weights: set[str]) -> list[str]:
    """Parameters whose value differs between the data sets' models."""
    values = [m.get_parameter_values() for m in models.values()]
    if len(values) < 2:  # noqa: PLR2004
        return []
    names = [k for k in values[0] if k not in weights and all(k in v for v in values)]
    return [
        k
        for k in names
        if not np.allclose([v[k] for v in values], values[0][k], rtol=1e-12, atol=0)
    ]


def _target_values(
    model: DynamicModel,
    sim: Any,
    frame: pd.DataFrame,
    delta: pd.DataFrame,
    targets: list[str],
) -> pd.DataFrame:
    """Values the relative terms act on: reaction rates, or derivatives without the term."""
    reactions = (
        set(model.get_reaction_names())
        if isinstance(model, KineticModelBuilder)
        else set()
    )
    out = pd.DataFrame(index=frame.index)
    rhs = None
    for t in targets:
        if t in reactions:
            out[t] = frame[t].to_numpy(dtype=float)
            continue
        if rhs is None:
            rhs = sim.get_right_hand_side()
        out[t] = rhs[t].to_numpy(dtype=float) - delta[t].to_numpy(dtype=float)
    return out


def _best_subset(
    library: RateLawLibrary,
    rows: _Rows,
    target: str,
    *,
    kind: Literal["rate", "factor"],
    max_terms: int,
    n: int,
    n_data: int,
) -> list[_Candidate]:
    """The n best term subsets (≤ max_terms terms) by exhaustive search, STLSQ pre-screened.

    Regresses the learned correction of `target` on the library evaluated on
    the scaled species (rates), or on v_target·(g - 1) (factors).
    """
    columns = library._features(rows.states, kind)  # noqa: SLF001
    if not columns:
        return []
    feats = [f for f, _ in columns]
    x = np.column_stack([v for _, v in columns])
    if kind == "factor":
        x = x * rows.base[target].to_numpy(dtype=float)[:, None]
    y = rows.delta[target].to_numpy(dtype=float)
    sw = np.sqrt(rows.weight)
    a = x * sw[:, None]
    b = y * sw
    norms = np.linalg.norm(a, axis=0)
    ok = np.isfinite(norms) & (norms > 0)
    feats = [f for f, keep in zip(feats, ok, strict=True) if keep]
    a = a[:, ok] / norms[ok]
    norms = norms[ok]
    b_norm = float(np.linalg.norm(b))
    b = b / b_norm
    centred = (y - np.sum(rows.weight * y) / np.sum(rows.weight)) * sw / b_norm
    sst = float(centred @ centred)
    p = len(feats)
    if p == 0:
        return []

    pool = list(range(p))
    if sum(math.comb(p, k) for k in range(1, min(max_terms, p) + 1)) > _EXHAUSTIVE_MAX:
        frame = pd.DataFrame(a)
        target_series = pd.Series(b)
        size = np.zeros(p)
        for threshold in _SCREEN_THRESHOLDS:
            coef = _stlsq(frame, target_series, threshold=threshold).to_numpy()
            size = np.maximum(size, np.abs(coef))
        pool = [int(i) for i in np.argsort(-size)[:_SCREEN_CAP] if size[i] > 0]

    gram = a.T @ a
    rhs = a.T @ b
    best: dict[
        frozenset[tuple[str, tuple[str, ...]]], tuple[float, tuple[int, ...]]
    ] = {}
    for k in range(1, min(max_terms, len(pool)) + 1):
        for subset in itertools.combinations(pool, k):
            fs = [feats[i] for i in subset]
            key = frozenset((f.template, f.species) for f in fs)
            if len(key) < k:
                continue
            idx = list(subset)
            g = gram[np.ix_(idx, idx)]
            if not np.linalg.cond(g) <= _MAX_CONDITION**2:
                continue
            # cond(g) is itself rounded: near-duplicate columns can pass it
            # with an exactly zero pivot
            try:
                beta = np.linalg.solve(g, rhs[idx])
            except np.linalg.LinAlgError:
                continue
            # every term matters (STLSQ's threshold), factors act in their direction
            if np.any(np.abs(beta) < _STLSQ_THRESHOLD) or any(
                f.kind == "factor" and c <= 0 for f, c in zip(fs, beta, strict=True)
            ):
                continue
            ssr = max(1.0 - 2 * float(beta @ rhs[idx]) + float(beta @ g @ beta), 0.0)
            score = _screen_aicc(ssr, _n_params(library, fs), n_data)
            if key not in best or score < best[key][0]:
                best[key] = (score, subset)

    candidates = []
    for subset in (s for _, s in best.values()):
        idx = list(subset)
        beta = np.linalg.lstsq(a[:, idx], b, rcond=None)[0]
        resid = b - a[:, idx] @ beta
        ssr = float(resid @ resid)
        fs = [feats[i] for i in idx]
        candidates.append(
            _Candidate(
                features=fs,
                coefficients=[
                    float(c) * b_norm / float(norms[i])
                    for c, i in zip(beta, idx, strict=True)
                ],
                screen_aicc=_screen_aicc(ssr, _n_params(library, fs), n_data),
                r2=1.0 - ssr / sst if sst > 0 else math.nan,
            )
        )
    candidates.sort(key=lambda c: c.screen_aicc)
    return _choose(candidates, n=n, max_terms=max_terms)


def _choose(
    candidates: list[_Candidate], *, n: int, max_terms: int
) -> list[_Candidate]:
    """The proposals to refit: an equal share per number of terms, then the best left.

    Δ is the network's correction, not the true one: its shape error rewards
    extra terms in the screen's AICc, so the screen doesn't compare sizes,
    the refit does. Each size gets n // max_terms proposals (one more for
    the smaller sizes with a remainder), best screen AICc first, at most two
    per family (species, signs); slots a size can't fill go to the best
    remaining candidates. Sorted by screen AICc.
    """
    chosen: list[_Candidate] = []
    families: dict[tuple[frozenset[str], tuple[int, ...]], int] = {}

    def take(pool: list[_Candidate], quota: int) -> None:
        for c in pool:
            if quota == 0 or len(chosen) == n:
                return
            if any(c is x for x in chosen) or families.get(c.family, 0) >= _PER_FAMILY:
                continue
            families[c.family] = families.get(c.family, 0) + 1
            chosen.append(c)
            quota -= 1

    share, extra = divmod(n, max_terms)
    for size in range(1, max_terms + 1):
        take(
            [c for c in candidates if len(c.features) == size],
            share + (size <= extra),
        )
    take(candidates, n)
    chosen.sort(key=lambda c: c.screen_aicc)
    return chosen


def _n_params(library: RateLawLibrary, features: list[_Feature]) -> int:
    """Refitted parameters of the terms: rate coefficients and every grid parameter."""
    return sum(
        (f.kind == "rate") + len(library.grids.get(f.template, {})) for f in features
    )


def _screen_aicc(ssr: float, k: int, n_data: int) -> float:
    """AICc of a screened subset from its (normalised) residual sum of squares."""
    if n_data - k - 1 <= 0:
        return math.inf
    mse = max(ssr, np.finfo(float).tiny)
    return n_data * math.log(mse) + 2 * k + 2 * k * (k + 1) / (n_data - k - 1)


def _build_model(
    model: DynamicModel,
    candidate: _Candidate,
    library: RateLawLibrary,
    rows: _Rows,
    *,
    target: str,
    mechanism: str,
) -> _Proposal:
    """The base model (without correction) with the proposed rate-law terms added.

    Parameters are named `{param}_{template}_{species}_{target}`, start at
    the back-scaled regression / grid values and are bounded below by 0
    (Hill coefficients by [1, 6]).
    """
    out = deepcopy(model)
    rms = np.sqrt(np.mean(np.square(rows.states.to_numpy(dtype=float)), axis=0))
    scales = dict(zip(rows.states.columns, rms.tolist(), strict=True))
    p0: dict[str, float | Distribution] = {}
    bounds: Bounds = {}
    scaled: dict[str, str] = {}
    factors: list[sympy.Expr] = []
    descriptions = []

    def free(name: str, value: float, *, hill: bool = False) -> sympy.Symbol:
        name = _fresh(out, name)
        out.add_parameter(name, value)
        if hill:
            p0[name] = value
            bounds[name] = _HILL_BOUNDS
        elif value > 0:
            p0[name] = LogUniform(value / _DECADE, value * _DECADE)
            bounds[name] = (0.0, None)
        else:
            p0[name] = value
        return sympy.Symbol(name)

    for f, coef in zip(candidate.features, candidate.coefficients, strict=True):
        suffix = "_".join([f.template, *f.species, target])
        slots = library._slots(f.template)  # noqa: SLF001
        slot_species = dict(zip(slots, f.species, strict=True))
        args: dict[str, Any] = {}  # in units of the scaled species
        plain: dict[str, Any] = {}  # in model units
        for param, value in f.params.items():
            name = f"{param}_{suffix}"
            if (slot := library.scaled_by.get(f.template, {}).get(param)) is not None:
                species = slot_species[slot]
                s = scales[species]
                plain[param] = free(name, value * s)
                args[param] = plain[param] / sympy.Float(s)
                scaled[plain[param].name] = species
            elif param == "n":
                args[param] = plain[param] = free(name, value, hill=True)
            elif param == "a" and f.kind == "factor":
                args[param] = plain[param] = free(name, value * coef)
            else:
                args[param] = plain[param] = free(name, value)
        fn = library.terms[f.template]
        scaled_expr = sympy.sympify(
            fn(*(sympy.Symbol(s) / sympy.Float(scales[s]) for s in f.species), **args)
        )
        expr, ratio = _unscaled(
            scaled_expr,
            sympy.sympify(fn(*(sympy.Symbol(s) for s in f.species), **plain)),
        )
        if f.kind == "rate":
            sign = 1 if coef > 0 else -1
            k = free(f"k_{suffix}", abs(coef) * ratio)
            out.add_term(
                _fresh(out, f"term_{suffix}"),
                fn=sign * k * expr,
                target=target,
                mechanism="additive",
            )
            what = _TEMPLATE_NAMES.get(f.template, f.template)
            source = "source" if sign > 0 else "sink"
            descriptions.append(
                f"{what}({', '.join(f.species)}) {source}"
                if f.species
                else f"{what} {source}"
            )
        else:
            # a factor is used as it is (only a scale-free one in model units)
            factors.append(cast(sympy.Expr, expr if ratio == 1.0 else scaled_expr))
            what = _FACTOR_NAMES.get(f.template)
            descriptions.append(
                f"{what} by {', '.join(f.species)}"
                if what is not None
                else f"{f.template}({', '.join(f.species)})"
            )
    if factors:
        name = "_".join(
            [*(t for f in candidate.features for t in (f.template, *f.species)), target]
        )
        out.add_term(
            _fresh(out, f"term_{name}"),
            fn=cast(sympy.Expr, sympy.Mul(*factors) - 1),
            target=target,
            mechanism="relative",
        )
    return _Proposal(
        label=f"{target} · {' + '.join(descriptions)}",
        model=out,
        p0=p0,
        bounds=bounds,
        terms=[f.name for f in candidate.features],
        target=target,
        mechanism=mechanism,
        screen_aicc=candidate.screen_aicc,
        r2=candidate.r2,
        conserves_mass=mechanism != "additive",
        scaled=scaled,
    )


def _fresh(model: DynamicModel, name: str) -> str:
    """`name`, or with the first suffix `_2`, `_3`, ... that the model doesn't use yet."""
    used = set(model.ids)
    out, i = name, 1
    while out in used:
        i += 1
        out = f"{name}_{i}"
    return out


def _unscaled(scaled: sympy.Expr, plain: sympy.Expr) -> tuple[sympy.Expr, float]:
    """The term in model units and the factor it differs from the scaled one by.

    A template homogeneous in its species (mass action x~ = x / s, MM with
    back-scaled Km, ...) is `ratio · plain`, so the proposal reads `k·x`
    with k in model units. Otherwise it keeps the scaled form (ratio 1).
    """
    positive = {
        x: sympy.Symbol(x.name, positive=True)
        for x in plain.free_symbols | scaled.free_symbols
        if isinstance(x, sympy.Symbol)
    }
    try:
        ratio = sympy.simplify((scaled / plain).xreplace(positive))
    except (TypeError, ValueError, ZeroDivisionError):
        return scaled, 1.0
    if ratio.free_symbols or not ratio.is_number or not ratio.is_positive:
        return scaled, 1.0
    return plain, float(cast(Any, ratio))


def _hidden_to_intermediate(
    adequacy: Adequacy, correction: str
) -> dict[str, _Proposal]:
    """Templates of a missing intermediate for a hidden-state correction.

    For every reaction R and product y (constant stoichiometry > 0): R
    produces z instead of y, and z → y with rate k_z·z; z(0) = 0, k_z starts
    at 3/T (log-uniform on [1/T, 30/T], T the longest data set's span).
    Empty for corrections without hidden states and models without
    reactions.
    """
    augmented = adequacy._fit(correction)  # noqa: SLF001
    block = augmented.model.get_raw_hidden_states(as_copy=False)[BLOCK]
    if block.n_hidden == 0:
        return {}
    base, _ = adequacy.model("base")
    if not isinstance(base, KineticModelBuilder):
        return {}
    conditions = as_conditions(adequacy._data)  # noqa: SLF001
    span = max(
        float(np.ptp(np.asarray(c.data.index, dtype=float)))
        for c in conditions.values()
    )
    if not span > 0:
        return {}
    pairs = [
        (r, y, float(s))
        for r, reaction in base.get_raw_reactions().items()
        for y, s in reaction.stoichiometry.items()
        if isinstance(s, int | float) and s > 0
    ]
    if len(pairs) > _MAX_TEMPLATES:
        warnings.warn(
            f"Refitting all {len(pairs)} intermediate templates",
            UserWarning,
            stacklevel=3,
        )
    out: dict[str, _Proposal] = {}
    for r, y, _ in pairs:
        model = deepcopy(base)
        z = _fresh(model, f"z_{r}_{y}")
        kz = _fresh(model, f"kz_{r}_{y}")
        flux = _fresh(model, f"{r}_z_{y}")
        stoichiometry = dict(model.get_raw_reactions()[r].stoichiometry)
        stoichiometry[z] = stoichiometry.pop(y)
        model.add_variable(z, 0.0)
        model.add_parameter(kz, 3.0 / span)
        model.update_reaction(r, stoichiometry=stoichiometry)
        model.add_reaction(
            flux, fn=sympy.Symbol(kz) * sympy.Symbol(z), stoichiometry={z: -1, y: 1}
        )
        label = f"intermediate {r}→z→{y}"
        out[label] = _Proposal(
            label=label,
            model=model,
            p0={kz: LogUniform(1.0 / span, 30.0 / span)},
            bounds={kz: (0.0, None)},
            terms=[f"{r}→{z}", f"{flux}: {z}→{y}"],
            target=r,
            mechanism="intermediate",
        )
    return out
