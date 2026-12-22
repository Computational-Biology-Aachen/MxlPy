# Candidate experiments and local FIM design (`mxlpy.design`, #260)

**Status:** Accepted (2026-12-04), MxlPy #260
**Scope:** `design.Candidate`, `design.information` / `CandidateInformation` / `Allocation`, the FIM criteria
(`DOptimal`, `AOptimal`, `EOptimal`, `ModifiedE`), `design.batch` / `next_experiment` / `Design`, `plot.design_scores`

The API (names, signatures) is the type-checked skeleton of the 2026-11-30 API grill. This records the behaviour,
numerics and defaults, decided in a user grill on 2026-12-04 and amended after an independent devil's-advocate
review.

## Decisions

- **Units: log10 parameters by default.** `information`, `batch` and `next_experiment` take
  `transform: Transform | None = "log"` (added to `batch` / `next_experiment`, which had none). Jacobian columns,
  target-Jacobian columns and the prior information are in the units of `identify.fisher_information`
  (`∂y/∂log10 θ = θ ln10 ∂y/∂θ`). A-, E- and ModifiedE-optimality depend on the units; biochemical parameters span
  orders of magnitude, so log units make them meaningful, and a `FisherInformation` prior from `identify` is directly
  comparable. The unit of a name is decided **once**, from its nominal value (the first parameter sample of the first
  model that has it): with the string `"log"`, names whose nominal value is ≤ 0 (correction weights at 0, signed
  offsets) stay linear; an explicit per-name dict is respected and raises for `"log"` with a non-positive value, like
  `identify`. Every sample of a design uses the same units, so later robust criteria (#262) never mix units.
- **Singular base information: an automatic vague ridge.** If prior information + scheduled experiments is singular
  (at the nominal sample) and `ridge=0`, `batch` adds τ₀I with τ₀ = 1e-6 · λmax of the information of prior,
  scheduled and every candidate together, warns once, and records it in `Design.ridge`. Scores and gains stay finite
  and comparable; with it, `DOptimal` is a Laplace EIG with a vague prior on the directions no experiment determines.
  An explicit `ridge > 0` or a positive-definite prior is used as given.
- **Samples within a candidate (`select_samples=True`): backward elimination, then replicates.** Start from every
  (time, observable) sample once. Resolve `min_spacing` first: while two selected times are closer than it, drop the
  less informative time of the closest pair (all its observables). Then drop single samples while that raises gain
  per cost, or while the candidate exceeds the remaining budget, never below `Candidate.min_samples` distinct samples
  (default 1; replicates don't count; per run, so a repeated experiment keeps it in each run; over the budget at that
  floor the candidate doesn't fit; `__post_init__` raises if `min_spacing` makes it unreachable, and if the
  information-greedy spacing pass still leaves fewer, a warning keeps all that remain). Then add replicates (up to
  `replicates` per sample) while that raises gain per cost and the budget allows. `sample_cost` is per (time, observable) sample, as the
  `Candidate` docstring says. Replaces the spec's relaxed weights + rounding, which need criterion gradients that the
  general `DesignCriterion` protocol doesn't have.
- **Ranking key: gain per cost.** Gain = score(current + added) − score(current). A zero-cost option with positive
  gain ranks before every costly one (by gain); options with gain ≤ 0 are never added (greedy stops early, warns).
- **Repeated experiments are allowed.** A pick is a run with its own setup cost; the same candidate may be picked
  again. The search keeps one `Allocation` per run internally (`_greedy` / `_exchange` / `_brute_force` take and
  return `list[Allocation]`); `Design.allocation` is the merged one (information is additive in replicates, so the
  merge is exact for scoring); `Design.candidates` may list a candidate twice; the table's `chosen` is a count.
- **Search.** Greedy re-chooses each pool candidate's samples against the current allocation at each of the k
  steps. With a budget it also runs a pure-gain greedy and keeps the better final score (the classic fix for ratio
  greedy under a knapsack budget, which can otherwise crowd out one expensive but much better experiment). Fedorov
  exchange swaps a chosen run for a pool candidate (samples re-chosen) while the final score improves by more than
  1e-9 · max(1, |score|) and the budget holds; at most 20 passes. Brute force (when the pool has ≤ 200 k-multisets)
  is exact over multisets (see the review amendments), with every candidate's samples chosen once against the base
  (order-independent). A budget
  that no candidate fits into raises; greedy that runs out of budget or positive gains returns fewer than k runs and
  warns.
- **Criteria numerics.** `DOptimal`: log det via Cholesky, −inf if not positive definite; with a prior P,
  ½[log det(F + P) − log det P]. `AOptimal`: −tr (F + P)⁻¹, −inf if singular. `EOptimal`: λmin (`eigvalsh`).
  `ModifiedE`: −λmax/λmin, −inf if λmin ≤ 1e-12 λmax. With `target`: on Σ_C = C (F + P)⁻¹ Cᵀ, D = −log det Σ_C, A =
  −tr Σ_C, E = −λmax(Σ_C), ModifiedE = −cond Σ_C; a target outside the range of F + P (not estimable) scores −inf;
  `DOptimal` / `ModifiedE` raise for more targets than `wrt` names (Σ_C is then always singular).
- **Prior information.** `FisherInformation` (converted to the design's units per name) or a labelled matrix: names
  outside `wrt` are marginalised out (Schur complement with a pseudo-inverse, the information about `wrt` when the
  others are uncertain too), missing `wrt` names get zero rows, then `ridge`·I. `Mapping[str, Prior]`: the curvature
  JᵀJ of the prior's pseudo-residuals (as in `identify`) at the nominal values; priors on names outside `wrt` are
  independent factors that carry no information about `wrt` and are ignored; Laplace priors raise.
- **Implementation review (2026-12-04) amendments.** The first run is always chosen, ranked by gain (non-monotone
  criteria such as `ModifiedE` lose with every experiment against the vague ridge); later runs need a positive gain.
  The vague ridge is also added when given prior information is singular on its own (`DOptimal` reports the gain
  over the prior), and only for one model. Brute force maximises over 1..k runs (one expensive run can beat k cheap
  ones within a budget) and runs only with a budget: with a budget every path maximises the criterion within it,
  without one the greedy ranks by gain per cost, so the pool size never changes the objective. Each model's
  information is about the `wrt` names it has (rival mechanisms have different parameters). Candidates left out by
  `prefilter` keep a table row (`prefiltered`). Fedorov exchange accepts any improvement over a −inf score.
- **Steady-state candidates** (`times=()`) have one row per observable at time `inf`.
- **Failed simulations.** A candidate whose simulation fails at any parameter sample is excluded with one warning
  naming it and `failed=True` in the table. Raise if every candidate fails or a scheduled one does.
- **Result table.** One row per pool candidate and per scheduled one: `score` (base + that candidate alone, samples
  chosen), `gain`, `cost`, `gain_per_cost`, `chosen` (count), `scheduled`, `samples` (number chosen), `failed`;
  sorted by `gain_per_cost`. It's the first-step marginal ranking: a candidate that is redundant with an earlier pick
  can rank high and stay unchosen.

## Devil's-advocate review (2026-12-04) and how it was resolved

1. *Rank-by-score on a singular base ties at −inf* (a single experiment rarely identifies every parameter; backward
   elimination and exchange then have no signal; a singular sequential prior raised). → The grill's "rank by score"
   was replaced by the automatic vague ridge (user decision), which also removes the "singular prior raises" case.
2. *Gain per cost under a budget has no guarantee; negative gains divided by cost rank backwards; zero costs give
   inf/NaN.* → Pure-gain greedy run alongside under a budget, keep the better; gain ≤ 0 is never added; zero cost
   ranks first by gain.
3. *Backward elimination is order-dependent, quadratic; spacing chains ill-defined; cost granularity unclear.* →
   Kept (works for every criterion, the singular start is gone with the ridge, and pools are small in practice);
   spacing resolved on the closest pair iteratively, per time; `sample_cost` per (time, observable). The Jacobian rows
   are cached as arrays, so a score is a small p×p factorisation. Forward greedy with a PD base has the (1−1/e)
   guarantee for log det and is the alternative if trimming turns out too slow.
4. *Targets: more targets than parameters make Σ_C singular; a pseudo-inverse silently reports a finite variance for
   non-estimable targets.* → D / ModifiedE raise for more targets than `wrt`; non-estimable targets score −inf.
5. *Per-sample log/linear fallback mixes units across samples (#262).* → The unit is decided once per name from the
   nominal value.
6. *½[log det(F+P) − log det P] raises for singular sequential priors.* → Resolved by the ridge (1).
7. *Repeats vs the merged `Allocation`.* → Kept: information is additive in replicates, so the merge is exact; runs
   are kept separately only inside the search.
8. *Brute force was order-dependent; exchange objective unclear.* → Brute force exact with fixed per-candidate
   samples; exchange maximises the score subject to the budget.
9. *One failed simulation kills a large design.* → Drop + warn (user decision).
10. *Prior name rules inconsistent.* → Priors on non-`wrt` names are ignored (independent factors); extra names of an
    information matrix are marginalised. Curvature at the nominal values.
11. *Table is a first-step ranking.* → Documented.
