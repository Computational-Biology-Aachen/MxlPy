"""Elementary flux modes (EFMs) and mass-conservation relations of a model's stoichiometry.

Module: mxlpy.structural
Issue: 128
Title: elementary flux mode (EFM) analysis

Spec: misc/mxlpy-research/features/accepted/elementary_flux_modes.md (COPASI stoichiometric analysis, efmtool).
No skeleton in src yet: the symbols below are the planned API (stub syntax); the implementation lives in a new
`src/mxlpy/structural.py` (public module, `__all__`). Python-only (no mxl-web / mxl-schemas export).

Grill decisions (2026-12-08, auto):
- Module: SIGNATURE (vs issue): new public module `mxlpy.structural` (`elementary_flux_modes`, `EFMResult`,
  `conservation_laws`), not `mxlpy.analysis`, which is now the executable-analyses package (mxl-schemas ADR 0012).
  The docstring of `mxlpy.analysis` gets a one-line "structural (EFM / conservation) analysis: mxlpy.structural"
  pointer. (auto)
- Backend: own exact implementation, no optional dependency and no `[efm]` extra: nullspace-based double
  description (Wagner 2004; Gagneur & Klamt 2004, BMC Bioinf. 5:175) in Python ints (fraction-free, every candidate
  gcd-normalised), supports as int bitsets, combinatorial adjacency test (no other mode's support is a subset of
  the candidate's support) preceded by the support-length pre-filter (|supp| ≤ rank-bound). Dependent rows of N
  removed first (exact rank). Next row to process = fewest (positive × negative) pairs (efmtool / CNA heuristic).
  Reactions with a zero row in the kernel (blocked: can carry no steady-state flux) are removed before the DD and
  get flux 0 in every EFM; no further compression in v1. (auto, researched: efmtool / CNA / COPASI / EFMlrs use
  this method; exact integer arithmetic is CNA's "rational" and EFMlrs' mode, Python ints remove COPASI's int64
  overflow; `efmtool4py` doesn't exist, `efmtool` 0.2.1 needs JPype + a JVM, mewpy pulls ray / cobra — rejected)
- Reversible reactions: each declared reversible column is split into fwd / back irreversible columns; after the
  DD the 2-cycles formed by a split pair are removed, the halves merged back into one signed flux, and ± duplicates
  removed (keep one, see output sign). (auto, researched: Gagneur & Klamt / COPASI split + drop "meaningless"
  2-cycles; CNApy de-duplicates forward/backward pairs)
- Network: rows = model variables minus `external`, columns = `model.get_stoichiometries()` columns (reactions and
  any other flux that has stoichiometry), ordered as there. SIGNATURE: `external: Sequence[str] = ()` drops those
  variables' rows (unbalanced boundary species, e.g. an accumulating product pool modelled as a variable —
  otherwise N·v = 0 forbids net production and the substrate→product question has no answer; COPASI / CNA mark
  species external the same way). Dynamic (variable- / parameter-dependent) stoichiometries → ValueError listing
  them: detect them via the stoichiometry cache (`cache.dyn_stoich_by_cpds`, `_kinetic_builder.py:2096`) through
  a small private accessor, because `get_stoichiometries()` silently evaluates them at the initial conditions.
  Float coefficients → `Fraction(x).limit_denominator(10**9)`, ValueError if it doesn't reproduce x within 1e-12
  relative; each row scaled to integers. Unknown names in `external` / `exclude` / `reversible` → ValueError.
  (auto, DA: external + the dynamic-stoichiometry detection)
- Reversibility: SIGNATURE `reversible: Sequence[str] = ()`, i.e. all irreversible by default (MxlPy reactions are
  directional rate laws; the DSL already splits `<-->` into `_fwd` / `_rev`). UserWarning listing the reactions
  whose flux is negative at the initial conditions and nominal parameters (`model.get_fluxes()` once) but aren't
  declared reversible; the docstring says prominently that net-rate reactions (kf·S − kr·P) must be listed in
  `reversible` and that the warning only catches those negative at t = 0. (auto, researched: no tool guesses —
  CNA / cobra / efmtool default to irreversible or need an explicit flag; DA argued the one-point warning is weak
  and for a required kwarg — rejected: a required list is a burden for every DSL / irreversible model; the cheap
  warning plus docs is kept, overturnable)
- 2-cycles between two *separate* irreversible reactions with exactly opposite columns (DSL `r_fwd` + `r_rev`) are
  genuine EFMs and kept by default. SIGNATURE `two_cycles: bool = True`; False drops exactly the EFMs whose support
  is such an opposite pair (post-filter, no name heuristics). (auto, researched: efmtool / COPASI keep them, CNA's
  "isozymes once" opt-in drops them; DA: they inflate `len` / `efms[:5]` for every DSL `<-->` reaction → opt-out)
- All-zero columns (fluxes touching only parameters / external rows) are trivial single-reaction EFMs and kept.
  (auto, researched: efmtool returns them; DA: fine once `external` exists)
- Subset mode: SIGNATURE `exclude: Sequence[str] = ()` drops columns before enumeration (knockouts; makes the DD
  cheaper); "must involve r" stays the post-filter `.involving`. No cobra / mewpy integration (genome-scale is out
  of scope for kinetic models). (auto, researched: CNA notes enforcing can be slower than the full set; efmtool's
  `-enforce` not mirrored)
- Limits: SIGNATURE `max_modes: int = 100_000` replaces the issue's `max_efms`, and `timeout: float | None = 600.0`
  (seconds, wall clock) is added. `max_modes` bounds the intermediate mode count after every DD iteration;
  exceeding it raises ValueError, the timeout raises TimeoutError (checked between iterations and every 10_000
  candidate pairs); both messages suggest `exclude=` / `external=` / fewer `reversible`. No truncated result: the
  intermediate modes of the DD aren't EFMs, and an incomplete set makes `max_yield` wrong. Measure the default
  `max_modes` on the largest in-repo model + a ~60-reaction random network before settling it. BREAKING vs the
  issue's warn-and-stop. (auto, researched: efmtool / CNA / COPASI have no count limit and return nothing when
  aborted; only reverse-search tools (mplrs) give meaningful partial output; DA: a pair-count blow-up runs for
  hours before a mode cap trips → timeout added)
- Output: each EFM is a primitive integer vector (gcd 1) over all columns (excluded / blocked → 0). EFMs made only
  of reversible reactions get the sign whose first non-zero entry (column order) is positive; `EFMResult.reversible`
  flags them. Deterministic order: sort by support size, then support bitmask, then values. Stored as float64 in a
  DataFrame; ValueError if any |entry| ≥ 2**53 (float would no longer be exact). "Non-zero" is exact (== 0).
  (auto, researched: efmtool `normalize=none` / COPASI integer kernel vectors; DA: the 2**53 guard)
- `EFMResult` (frozen dataclass, `Sequence[pd.Series]`): backed by `modes: pd.DataFrame` (EFMs × columns, int
  index 0…n-1) + `reversible: pd.Series[bool]`; `len`; int index → `pd.Series` (reaction → flux); slice →
  `EFMResult`; iteration yields Series; `to_frame()` → a copy of `modes`; `involving(*reactions)` → `EFMResult`
  with every listed reaction non-zero (unknown name → ValueError; reindexed 0…k-1). (auto)
- `max_yield(product, substrate) -> float`: max of product / substrate flux over EFMs with substrate > 0 and
  product ≥ 0; a reversible EFM is considered in both orientations (v and −v), because only one sign is stored.
  ValueError if no EFM (either orientation) has substrate > 0; 0.0 if such EFMs exist but none produces product.
  Exact (Fraction) ratio, returned as float. (auto, researched: CNA yield definition, numerator ≥ 0; optimum of the
  linear-fractional yield over the flux cone lies at an EFM only for a complete set → the no-truncation rule;
  DA: the ±v case, test S⇌P queried in both orientations)
- Tests (auto): (1) independent oracle on random small networks (≤ 8 columns, mixed reversible / irreversible,
  including opposite-column pairs and all-zero columns): enumerate all supports S; S is an EFM support iff
  dim ker N[:, S] = 1 and its kernel vector has entries all non-zero on S with a sign orientation feasible for the
  irreversible columns (both orientations if all of S is reversible) — exact sympy rationals, compared as sets of
  primitive vectors; (2) properties on every result: N·v = 0 exactly, irreversible ≥ 0, primitive, no duplicates;
  (3) published textbook networks with known EFM counts (e.g. the Klamt & Stelling 2003 Trends Biotechnol. toy
  network, Schuster et al. 2000 examples — verify the counts from the paper, not from our code); (4) DSL `<-->`
  model with `two_cycles` True / False; `external` turning a no-EFM product-pool model into a substrate→product
  pathway; `exclude`; dynamic stoichiometry / bad float / unknown name refusals; the negative-flux warning;
  `max_modes` and `timeout` raising (tiny limits); `max_yield` cases above; the 2**53 guard. efmtool cross-check
  rejected (dev JVM dependency). (DA: the rank criterion alone is self-referential → explicit sign-feasibility
  oracle + literature counts)
- Docs: a short section (EFMs, `max_yield`, `conservation_laws`) in the docs next to MCA. (auto)
Fold-ins:
- Mass conservation relations (spec: COPASI computes them alongside EFMs) — size S: `conservation_laws(model,
  *, external=()) -> pd.DataFrame` (rows = laws, columns = variables, integer coefficients, rows named by their
  eliminated variable). Same basis convention as the shipped #225 code: extract the reversed-species rref from
  `symbolic/_steady_state.py:594` `_auto_laws` into a shared pure helper (exact sympy left null space of the
  numeric N, rref with species reversed so each law eliminates its last species, `_integer_row`), called by both
  `_auto_laws` (behaviour unchanged, its tests stay green) and `conservation_laws`; a test asserts both give the
  same laws. A variable with an all-zero row is its own single-variable law. Dynamic stoichiometries → ValueError
  (same check as above). `qa._n_conservation_relations` stays the numpy rank count. (auto, DA: don't write a
  second implementation with a different pivot convention)
Devil's advocate: folded in: ±v for reversible EFMs in `max_yield`; wall-clock `timeout` next to `max_modes`;
  pair-count row ordering + blocked-reaction removal; `external=`; dynamic-stoichiometry detection via the cache,
  not `get_stoichiometries()`; `two_cycles` opt-out; 2**53 guard on float output; conservation laws share #225's
  helper instead of a second implementation; sign-feasibility oracle + literature counts instead of a
  rank-only oracle. Tradeoffs decided (auto): `reversible` stays optional with the t = 0 negative-flux warning
  (rejected: a required kwarg); `max_modes` keeps a new name because its semantics changed (rejected: keeping
  `max_efms`); efmtool cross-check not added (rejected: dev JVM dependency).
Start here:
- src/mxlpy/structural.py (new) — `elementary_flux_modes`, `EFMResult`, `conservation_laws`; delete this file's
  stub symbols once implemented (keep the header until the issue closes).
- src/mxlpy/_kinetic_builder.py:2065 — `get_stoichiometries` (columns / order); :2096 `dyn_stoich_by_cpds` for the
  dynamic-stoichiometry refusal (add a private accessor).
- src/mxlpy/symbolic/_steady_state.py:587-621 — `_integer_row`, `_auto_laws`: extract the shared basis helper.
- src/mxlpy/analysis/__init__.py:1 — docstring pointer to `mxlpy.structural`.
- Dependents to keep working: #225 analytical steady state (`_auto_laws` tests); no planned issue consumes EFMs.
- Files to read: the spec above, `gh issue view 128`, _kinetic_builder.py (283-320 cache, 595-645, 2065-2110),
  dsl.py (240-300 reversible split), symbolic/_steady_state.py (562-621), qa.py:124, mca.py (module layout / docs
  style), docs next to the MCA docs.
"""

from collections.abc import Iterator, Sequence

import pandas as pd

from mxlpy._kinetic_builder import KineticModelBuilder

class EFMResult:
    """Elementary flux modes of a model: a sequence of flux vectors (pd.Series, reaction → flux).

    Module: mxlpy.structural
    """

    modes: pd.DataFrame
    reversible: pd.Series

    def __len__(self) -> int:
        """Number of EFMs."""

    def __iter__(self) -> Iterator[pd.Series]:
        """Iterate over the EFMs as Series."""

    def to_frame(self) -> pd.DataFrame:
        """Copy of the EFMs × reactions table."""

    def involving(self, *reactions: str) -> EFMResult:
        """EFMs in which every listed reaction carries non-zero flux."""

    def max_yield(self, product: str, substrate: str) -> float:
        """Maximum product / substrate flux ratio over the EFMs (CNA yield definition)."""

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
    """Enumerate the elementary flux modes of the model's stoichiometry (exact double description).

    Module: mxlpy.structural
    Calls: KineticModelBuilder.get_stoichiometries
    """

def conservation_laws(
    model: KineticModelBuilder,
    *,
    external: Sequence[str] = (),
) -> pd.DataFrame:
    """Integer basis of the mass-conservation relations (left null space of N).

    Module: mxlpy.structural
    Calls: KineticModelBuilder.get_stoichiometries
    """
