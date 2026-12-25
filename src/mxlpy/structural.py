# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Structural analysis of a model's stoichiometry.

Elementary flux modes (EFMs) and mass-conservation relations depend only on
the stoichiometric matrix `N` (and on which reactions are reversible), not on
the rate laws.

Main Functions:
    elementary_flux_modes: Enumerate the EFMs (exact double description)
    conservation_laws: Integer basis of the mass-conservation relations

Mathematical Background:
    An EFM is a steady-state flux vector (`N · v = 0`, `v_i ≥ 0` for every
    irreversible reaction) whose support is minimal: no other such vector
    uses a strict subset of its reactions. Every steady-state flux
    distribution is a non-negative combination of EFMs, so the EFMs list
    every minimal pathway and futile cycle of the network, and the maximal
    yield of a product over the flux cone is attained at an EFM.

    A conservation relation is a row vector `g` with `g · N = 0`: the
    weighted sum `g · x` of the variables is constant in time.

References
----------
- Elementary flux modes: Schuster & Hilgetag (1994). On elementary flux modes in
  biochemical reaction systems at steady state. J. Biol. Syst. 2(2).
  https://doi.org/10.1142/S0218339094000131
- Nullspace algorithm: Wagner (2004). Nullspace approach to determine the elementary
  modes of chemical reaction systems. J. Phys. Chem. B 108(7).
  https://doi.org/10.1021/jp034523f
- Nullspace algorithm, binary supports: Gagneur & Klamt (2004). Computation of
  elementary modes: a unifying framework and the new binary approach. BMC Bioinformatics
  5, 175. https://doi.org/10.1186/1471-2105-5-175

Examples
--------
    >>> from mxlpy import structural
    >>> efms = structural.elementary_flux_modes(model, reversible=["v_pgi"])
    >>> efms.involving("v_uptake").max_yield("v_export", "v_uptake")
    >>> structural.conservation_laws(model)
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, overload

import numpy as np
import pandas as pd
import sympy

from mxlpy.symbolic._steady_state import _conservation_basis

if TYPE_CHECKING:
    from mxlpy._kinetic_builder import KineticModelBuilder

__all__ = [
    "EFMResult",
    "conservation_laws",
    "elementary_flux_modes",
]

_MAX_EXACT_FLOAT = 2**53
_CYCLE_SIZE = 2  # a 2-cycle has two reactions
_PAIR = 2  # the adjacency test always finds the pair itself
_PAIRS_PER_TIMEOUT_CHECK = 10_000
_CHUNK_ELEMENTS = 4_000_000  # bound of the (pairs x modes) adjacency array
_HINT = (
    "pass `exclude=` (knock reactions out), `external=` (drop boundary "
    "variables) or declare fewer reactions `reversible`"
)


@dataclass(frozen=True, eq=False)
class EFMResult(Sequence[pd.Series]):
    """Elementary flux modes of a model: a sequence of flux vectors.

    Each EFM is a `pd.Series` (reaction → flux) of primitive integers
    (stored as float64). EFMs made only of reversible reactions are stored
    with one sign only (first non-zero entry positive); `reversible` flags
    them, `-efm` is the same mode run backwards.

    Attributes
    ----------
    modes
        EFMs x reactions, integer index 0…n-1
    reversible
        Whether each EFM consists of reversible reactions only

    """

    modes: pd.DataFrame
    reversible: pd.Series

    def __repr__(self) -> str:
        """Short summary instead of the full table."""
        return f"EFMResult({len(self)} modes over {len(self.modes.columns)} reactions)"

    def __len__(self) -> int:
        """Number of EFMs."""
        return len(self.modes)

    @overload
    def __getitem__(self, index: int) -> pd.Series: ...

    @overload
    def __getitem__(self, index: slice) -> EFMResult: ...

    def __getitem__(self, index: int | slice) -> pd.Series | EFMResult:
        """EFM `index` as Series, or a slice of EFMs as `EFMResult`."""
        if isinstance(index, slice):
            return EFMResult(
                modes=self.modes.iloc[index].reset_index(drop=True),
                reversible=self.reversible.iloc[index].reset_index(drop=True),
            )
        return self.modes.iloc[index]

    def __iter__(self) -> Iterator[pd.Series]:
        """Iterate over the EFMs as Series."""
        for i in range(len(self.modes)):
            yield self.modes.iloc[i]

    def to_frame(self) -> pd.DataFrame:
        """Copy of the EFMs x reactions table."""
        return self.modes.copy()

    def involving(self, *reactions: str) -> EFMResult:
        """EFMs in which every listed reaction carries non-zero flux.

        Examples
        --------
            >>> affected = efms.involving("v_target")  # lost on knockout

        """
        _check_names("reactions", reactions, list(self.modes.columns))
        rows = np.flatnonzero((self.modes[list(reactions)].to_numpy() != 0).all(axis=1))
        return EFMResult(
            modes=self.modes.iloc[rows].reset_index(drop=True),
            reversible=self.reversible.iloc[rows].reset_index(drop=True),
        )

    def max_yield(self, product: str, substrate: str) -> float:
        """Maximum product / substrate flux ratio over the EFMs.

        Only EFMs consuming substrate (flux > 0) and not consuming product
        (flux ≥ 0) count; a reversible EFM counts in both orientations. The
        maximum over the flux cone lies at an EFM, so this is the theoretical
        yield of the network.

        Raises
        ------
        ValueError
            If no EFM has positive `substrate` flux (0.0 if some have, but
            none of them produces `product`).

        """
        _check_names(
            "product / substrate", [product, substrate], list(self.modes.columns)
        )
        best: Fraction | None = None
        consumed = False
        for p, s, rev in zip(
            self.modes[product], self.modes[substrate], self.reversible, strict=True
        ):
            for sign in (1, -1) if rev else (1,):
                vp, vs = sign * int(p), sign * int(s)
                consumed |= vs > 0
                if vs > 0 and vp >= 0:
                    ratio = Fraction(vp, vs)
                    best = ratio if best is None else max(best, ratio)
        if not consumed:
            msg = f"No elementary flux mode has positive {substrate!r} flux"
            raise ValueError(msg)
        return 0.0 if best is None else float(best)


def elementary_flux_modes(
    model: KineticModelBuilder,
    *,
    reversible: Sequence[str] = (),
    external: Sequence[str] = (),
    exclude: Sequence[str] = (),
    two_cycles: bool = True,
    max_modes: int = 100_000,
    timeout: float | None = 600.0,
) -> EFMResult:
    """Enumerate the elementary flux modes of the model's stoichiometry.

    Exact (integer) nullspace double description algorithm: reversible
    reactions are split into forward / backward halves, the extreme rays of
    the resulting flux cone are enumerated, and the halves are merged back.

    **Reactions are irreversible (v ≥ 0) unless listed in `reversible`.**
    MxlPy reactions are directional rate laws; a net-rate reaction such as
    `kf·S - kr·P` must be listed in `reversible`, otherwise every mode
    running it backwards is missed. A `UserWarning` names the undeclared
    reactions whose flux is negative at the initial conditions, but cannot
    catch those that only turn negative later.

    Parameters
    ----------
    model
        Model whose stoichiometry is analysed. Rows are the variables (minus
        `external`), columns every flux with a stoichiometry
        (`model.get_stoichiometries()`): reactions in model order, then
        surrogate fluxes.
    reversible
        Reactions that may carry negative flux
    external
        Unbalanced boundary variables (e.g. an accumulating product pool):
        their rows are dropped, so their net production is allowed
    exclude
        Reactions removed before the enumeration (knockouts); zero in every
        EFM
    two_cycles
        Keep EFMs made of exactly two reactions with equal or opposite
        stoichiometry (over all variables), e.g. the DSL's `r_fwd` / `r_rev`
        pair. False drops them.
    max_modes
        Maximum number of (intermediate) modes; exceeding it raises
    timeout
        Wall-clock limit in seconds (None: no limit)

    Returns
    -------
    EFMResult
        EFMs as primitive integer vectors, sorted by support size, support
        and values

    Raises
    ------
    ValueError
        For stoichiometries depending on variables, variable terms,
        coefficients that aren't ratios of integers, unknown names, more
        than `max_modes` modes or entries ≥ 2**53.
    TimeoutError
        If the enumeration exceeds `timeout`.

    Examples
    --------
        >>> efms = elementary_flux_modes(model, reversible=["v2"])
        >>> len(efms), efms[0]
        >>> efms.involving("v_uptake", "v_export")
        >>> efms.max_yield(product="v_export", substrate="v_uptake")

    """
    net = _network(model, external)
    _check_names("reversible", reversible, net.columns)
    _check_names("exclude", exclude, net.columns)
    rev, excluded = set(reversible), set(exclude)
    _warn_negative_fluxes(model, [c for c in net.columns if c not in rev | excluded])

    active = [j for j, c in enumerate(net.columns) if c not in excluded]
    stoich = [_integer_row([row[j] for j in active]) for row in net.rows]
    deadline = None if timeout is None else time.monotonic() + timeout
    found = _efms(
        stoich,
        [net.columns[j] in rev for j in active],
        max_modes=max_modes,
        deadline=deadline,
    )

    full = net.full.to_numpy()
    modes: list[list[int]] = []
    for mode in found:
        vec = [0] * len(net.columns)
        for j, x in zip(active, mode, strict=True):
            vec[j] = x
        support = [j for j, x in enumerate(vec) if x]
        if not two_cycles and len(support) == _CYCLE_SIZE and _parallel(full, *support):
            continue
        modes.append(vec)
    modes.sort(
        key=lambda v: (sum(1 for x in v if x), [j for j, x in enumerate(v) if x], v)
    )

    if any(abs(x) >= _MAX_EXACT_FLOAT for v in modes for x in v):
        msg = (
            "An EFM has an entry ≥ 2**53, which float64 can't store exactly; "
            "usually caused by non-integer stoichiometric coefficients with large "
            "denominators (e.g. unit conversion factors)"
        )
        raise ValueError(msg)
    return EFMResult(
        modes=pd.DataFrame(
            np.array(modes, dtype=float).reshape(len(modes), len(net.columns)),
            columns=net.columns,
        ),
        reversible=pd.Series(
            [all(net.columns[j] in rev for j, x in enumerate(v) if x) for v in modes],
            dtype=bool,
        ),
    )


def conservation_laws(
    model: KineticModelBuilder,
    *,
    external: Sequence[str] = (),
) -> pd.DataFrame:
    """Integer basis of the mass-conservation relations (left null space of N).

    Every row `g` satisfies `g · N = 0`, so `g · x` stays constant. Each law
    is named by the variable it eliminates: its last variable in model
    order, which no other law contains (the same basis
    `symbolic.analytical_steady_state` uses). A variable no flux touches is
    its own single-variable law.

    Parameters
    ----------
    model
        Model whose stoichiometry is analysed
    external
        Boundary variables left out (rows dropped)

    Returns
    -------
    pd.DataFrame
        Laws x variables, primitive integer coefficients

    Raises
    ------
    ValueError
        For stoichiometries depending on variables, variable terms,
        coefficients that aren't ratios of integers or unknown names.

    Examples
    --------
        >>> conservation_laws(model)
               ATP  ADP
        ADP      1    1

    """
    net = _network(model, external)
    n = sympy.Matrix(
        [[sympy.Rational(x.numerator, x.denominator) for x in row] for row in net.rows]
    )
    if not net.columns:
        n = sympy.zeros(len(net.variables), 0)
    laws = _conservation_basis(n)
    return pd.DataFrame(
        np.array([row for _, row in laws], dtype=np.int64).reshape(
            len(laws), len(net.variables)
        ),
        index=[net.variables[pivot] for pivot, _ in laws],
        columns=net.variables,
    )


###############################################################################
# Network extraction
###############################################################################


@dataclass(frozen=True)
class _Network:
    variables: list[str]  # balanced rows
    columns: list[str]
    rows: list[list[Fraction]]  # variables x columns, exact
    full: pd.DataFrame  # all variables x columns


def _check_names(arg: str, names: Sequence[str], valid: Sequence[str]) -> None:
    if unknown := sorted(set(names) - set(valid)):
        msg = f"Unknown names in `{arg}`: {unknown}"
        raise ValueError(msg)


def _fraction(x: float, where: str) -> Fraction:
    if math.isfinite(x):
        fr = Fraction(x).limit_denominator(10**9)
        if abs(float(fr) - x) <= 1e-12 * abs(x):
            return fr
    msg = (
        f"Stoichiometric coefficient {x!r} of {where} isn't a ratio of integers "
        "(denominator ≤ 1e9), so the structural analysis can't be exact"
    )
    raise ValueError(msg)


def _network(model: KineticModelBuilder, external: Sequence[str]) -> _Network:
    dynamic, var_terms = model._non_constant_stoichiometries()  # noqa: SLF001
    if dynamic:
        msg = (
            f"The stoichiometries of {dynamic} depend on variables or time, so "
            "N isn't constant and the structural analysis doesn't apply"
        )
        raise ValueError(msg)
    if var_terms:
        msg = (
            f"The variable terms {var_terms} change derivatives outside the "
            "stoichiometric matrix, so the structural analysis doesn't apply"
        )
        raise ValueError(msg)
    variables = model.get_variable_names()
    _check_names("external", external, variables)
    stoich = model.get_stoichiometries()
    # reactions in model order (also those without stoichiometry), then the
    # other fluxes (surrogates); entries on parameters are ignored like
    # external rows
    reactions = model.get_reaction_names()
    columns = reactions + [str(c) for c in stoich.columns if c not in set(reactions)]
    full = stoich.reindex(index=variables, columns=columns, fill_value=0.0).astype(
        float
    )
    balanced = [v for v in variables if v not in set(external)]
    values = full.loc[balanced].to_numpy()
    rows = [
        [
            _fraction(float(x), f"{c!r} on {v!r}")
            for c, x in zip(columns, row, strict=True)
        ]
        for v, row in zip(balanced, values, strict=True)
    ]
    return _Network(variables=balanced, columns=columns, rows=rows, full=full)


def _warn_negative_fluxes(model: KineticModelBuilder, irreversible: list[str]) -> None:
    fluxes: dict[str, float] = model.get_fluxes().to_dict()
    if negative := [c for c in irreversible if fluxes.get(c, 0.0) < 0]:
        msg = (
            f"Fluxes {negative} are negative at the initial conditions but not "
            "declared `reversible`; they are treated as irreversible (v ≥ 0)"
        )
        warnings.warn(msg, UserWarning, stacklevel=3)


def _parallel(full: np.ndarray, j: int, k: int) -> bool:
    """Columns j and k are equal or opposite and non-zero."""
    a, b = full[:, j], full[:, k]
    return bool(np.any(a != 0)) and (
        bool(np.array_equal(a, b)) or bool(np.array_equal(a, -b))
    )


###############################################################################
# Exact linear algebra
###############################################################################


def _integer_row(row: Sequence[Fraction]) -> list[int]:
    """Positive multiple of `row` with coprime integer entries."""
    lcm = math.lcm(1, *(x.denominator for x in row))
    ints = [int(x * lcm) for x in row]
    gcd = math.gcd(*ints) or 1
    return [x // gcd for x in ints]


def _kernel(n: list[list[int]], ncol: int) -> tuple[list[list[int]], list[int]]:
    """Primitive integer kernel basis with an identity block on the free columns.

    Returns the basis (one vector per free column, positive on its own free
    column and zero on the others) and the pivot columns.
    """
    m = [[Fraction(x) for x in row] for row in n]
    pivots: list[int] = []
    r = 0
    for c in range(ncol):
        if r == len(m):
            break
        p = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        inv = m[r][c]
        m[r] = [x / inv for x in m[r]]
        for i in range(len(m)):
            if i != r and (f := m[i][c]) != 0:
                m[i] = [a - f * b for a, b in zip(m[i], m[r], strict=True)]
        pivots.append(c)
        r += 1
    is_pivot = set(pivots)
    basis = []
    for f in (c for c in range(ncol) if c not in is_pivot):
        vec = [Fraction(0)] * ncol
        vec[f] = Fraction(1)
        for row, p in zip(m, pivots, strict=False):
            vec[p] = -row[f]
        basis.append(_integer_row(vec))
    return basis, pivots


###############################################################################
# Double description
###############################################################################


def _efms(
    n: list[list[int]],
    reversible: list[bool],
    *,
    max_modes: int,
    deadline: float | None,
) -> list[list[int]]:
    """EFMs of the integer network `n` (rows x columns), signed, deduplicated.

    Blocked columns (zero in every kernel vector) are dropped first,
    reversible columns are split into forward / backward halves, the extreme
    rays of the split cone are enumerated, then the split 2-cycles are
    removed and the halves merged back.
    """
    ncol = len(reversible)
    basis, _ = _kernel(n, ncol)
    keep = [j for j in range(ncol) if any(v[j] for v in basis)]
    split = [(j, 1) for j in keep] + [(j, -1) for j in keep if reversible[j]]
    halves = {
        j: (split.index((j, 1)), split.index((j, -1))) for j in keep if reversible[j]
    }
    cycles = {frozenset(pair) for pair in halves.values()}
    split_n = [[sign * row[j] for j, sign in split] for row in n]

    found: dict[tuple[int, ...], None] = {}
    for ray in _extreme_rays(
        split_n, len(split), max_modes=max_modes, deadline=deadline
    ):
        support = frozenset(i for i, x in enumerate(ray) if x)
        if support in cycles:
            continue
        vec = [0] * ncol
        for i in support:
            j, sign = split[i]
            vec[j] += sign * ray[i]
        nonzero = [x for x in vec if x]
        if not nonzero:
            continue
        if all(reversible[j] for j, x in enumerate(vec) if x) and nonzero[0] < 0:
            vec = [-x for x in vec]
        found[tuple(vec)] = None
    return [list(v) for v in found]


def _extreme_rays(
    n: list[list[int]],
    ncol: int,
    *,
    max_modes: int,
    deadline: float | None,
) -> list[list[int]]:
    """Extreme rays of {v ≥ 0 : n · v = 0}, as primitive integer vectors.

    Nullspace double description (Wagner 2004; Gagneur & Klamt 2004): start
    from the kernel basis, which is non-negative on its free (identity)
    columns, then impose v_c ≥ 0 for one pivot column c at a time (the one
    with the fewest positive x negative pairs). Modes positive at c are
    kept, negative ones dropped, and every adjacent (positive, negative)
    pair is combined to cancel c. Adjacency is the combinatorial test: no
    third mode's support (over the processed columns) lies within the union
    of the pair's supports, preceded by the support-size bound
    |supp| ≤ k + 2 after k processed pivot columns.
    """
    basis, pivots = _kernel(n, ncol)
    if not basis:
        return []
    _check_mode_count(len(basis), max_modes)
    is_pivot = set(pivots)
    modes = basis
    # supports over the processed columns as bitsets of 64-bit words,
    # starting with the free columns
    n_words = (ncol + 63) // 64
    supports = np.zeros((len(modes), n_words), dtype=np.uint64)
    for i, v in enumerate(modes):
        for col in range(ncol):
            if col not in is_pivot and v[col]:
                supports[i, col // 64] |= np.uint64(1 << (col % 64))
    signs = np.array([[(x > 0) - (x < 0) for x in v] for v in modes], dtype=np.int8)
    remaining = list(pivots)
    pairs = 0
    for k in range(len(pivots)):
        _check_deadline(deadline)
        if not modes:
            return []
        rest = signs[:, remaining]
        counts = (rest > 0).sum(axis=0) * (rest < 0).sum(axis=0)
        c = remaining.pop(int(np.argmin(counts)))

        sign = signs[:, c]
        pos, neg = np.flatnonzero(sign > 0), np.flatnonzero(sign < 0)
        keep = np.flatnonzero(sign >= 0)
        new_modes = [modes[i] for i in keep]
        bit = np.zeros(n_words, dtype=np.uint64)
        bit[c // 64] = np.uint64(1 << (c % 64))
        new_supports = [supports[keep] | np.where(sign[keep, None] > 0, bit, 0)]
        new_signs = [signs[keep]]
        if len(pos) and len(neg):
            chunk = max(1, _CHUNK_ELEMENTS // len(modes))
            for p in pos:
                pairs += len(neg)
                if pairs >= _PAIRS_PER_TIMEOUT_CHECK:
                    pairs = 0
                    _check_deadline(deadline)
                unions = supports[p] | supports[neg]
                size = np.bitwise_count(unions).sum(axis=1)
                candidates = np.flatnonzero(size <= k + 2)
                for lo in range(0, len(candidates), chunk):
                    idx = candidates[lo : lo + chunk]
                    outside = ~unions[idx]
                    # sticks_out[i, r]: mode r has support outside union i
                    sticks_out = np.zeros((len(idx), len(modes)), dtype=bool)
                    for w in range(n_words):
                        sticks_out |= (supports[None, :, w] & outside[:, None, w]) != 0
                    adjacent = idx[(~sticks_out).sum(axis=1) == _PAIR]
                    for j in adjacent:
                        q = neg[j]
                        a, b = modes[p][c], -modes[q][c]
                        vec = [
                            b * x + a * y
                            for x, y in zip(modes[p], modes[q], strict=True)
                        ]
                        gcd = math.gcd(*vec)
                        vec = [x // gcd for x in vec]
                        new_modes.append(vec)
                        new_signs.append(
                            np.array([[(x > 0) - (x < 0) for x in vec]], dtype=np.int8)
                        )
                    new_supports.append(unions[adjacent])
                    _check_mode_count(len(new_modes), max_modes)
        modes = new_modes
        supports, signs = np.concatenate(new_supports), np.concatenate(new_signs)
    return modes


def _check_mode_count(count: int, max_modes: int) -> None:
    if count > max_modes:
        msg = f"More than max_modes={max_modes} modes; {_HINT}"
        raise ValueError(msg)


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        msg = f"EFM enumeration exceeded its timeout; {_HINT}"
        raise TimeoutError(msg)
