# Scenario conditions beyond identify / mcmc / select

**Status:** Accepted (2026-12-02), follow-up to #288 (TODO.md), no issue
**Scope:** `fit.Condition`, `identify.Prediction`, `fit.ensemble_*`, `carousel_*`, `lab.FittingLab`

ADR 0015 made analysis scenarios fit conditions (`fit.Condition(data, scenario=...)`) for `identify`, `fit.mcmc` and
`select`. This records how the remaining fitting routines take them, as decided in a user grill and an independent
devil's-advocate review.

## Decisions

- **Scope.** Ensemble and carousel fits (carousel wraps the ensemble functions), `identify.Prediction(scenario=...)`
  and the fitting lab. Augmented fits followed in #290 (see "Augmented fits" below).
- **A. `Condition(parameters=..., scenario=...)` is allowed** (`y0` / `protocol` stay forbidden). The parameters are
  set in the model the condition is simulated on before the scenario's root edits and values. The scenario may not
  set or edit them anywhere in its `from` chain (its own and every ancestor's values, `pre` runs' `set` and protocol
  steps, protocol steps of the recorded run, root edits): a `ValueError`, never a silent override. It may *read* them
  (in values or initial expressions): they're set before it runs, so its expressions see the condition's values.
  (The grill said "sets, edits or reads"; the implementation review showed rejecting reads breaks the lab: fixing a
  condition-specific estimate that an initial expression reads moves it into `parameters`, and the refit then
  raised. Reads are well defined, so only sets and edits raise. Same check as for fitted names
  (`_check_overlap`), which additionally rejects parameter values computed from fitted names, as their derivatives
  aren't carried.) The prefix cache key holds every parameter value of the model, so a cached `from` prefix is never reused
  across different condition parameters.
- **B. One validator** (`fit.abstract._check_scenario`) holds the scenario-vs-settings rules for `Condition` and
  `Prediction`, and later the planned `fit.Setting` base (`graph/planned/260_candidate_fim_design.pyi`): no y0 /
  protocol with a scenario; no `stages`; no pure prefix; a steadyState scenario for steady-state data / no time, a
  timeCourse or protocol one for a time course / a time; times on the scenario's output clock (from the end of its
  `from` chain, to the end of its protocol if it records one).
- **C. `identify.Prediction(target, time, *, parameters, local, scenario)`** mirrors `Condition`. With a single
  scenario data set, a prediction without its own y0 / protocol defaults to that data set's scenario, as it already
  defaulted to its y0 / protocol / parameters. This fixes a silent bug: such predictions simulated the base model.
  A mismatch with the default scenario (a time in a steady-state scenario, or none in a time course) raises. With
  several data sets the scenario applies only when given. All prediction paths (`predict`, `prediction_jacobian`,
  constrained refits of profiles and bands) simulate the scenario through the scenario residual, so gradients are
  the carried forward sensitivities.
- **D. Ensemble / carousel members** with a scenario condition are fitted through one problem part, as identify /
  mcmc / select fit them, and return a `fit.Fit`. `Fit.model` is the unedited member with the condition's parameters
  and its fitted values: the scenario's root edits belong to the condition. A non-default `residual_fn` is a
  `ValueError` (a scenario has its own residual), and the scenario's kind must match the function (steadyState:
  `*_steady_state`, timeCourse: `*_time_course`, protocol: `*_protocol_time_course`).
- **E. The lab** simulates scenario conditions through the scenario executor with its runner, at exactly the data's
  (output) times, as the scenario residual does; a missing time fails loudly. Lab data stay DataFrames, and
  `lab.resume` restores conditions with scenarios from the pickled inputs.

## Devil's-advocate points and their resolution

1. *Parameters with a scenario reverse the 2026-12-02 decision that a scenario replaces them.* Reversed on purpose
   (user confirmed): the lab's identifiability step moves fixed condition-specific values into `cond.parameters`,
   and one mechanism serves the lab, predictions and problems. The overlap check keeps the reversal from introducing
   silent overrides.
2. *An overlap check on the leaf scenario misses the chain.* It covers the whole `from` chain (values, `pre` runs,
   protocol steps, initial expressions, root edits). Extending it showed that a parameter set by a `pre` run or a
   protocol step from an expression over a fitted name was not rejected either, although its derivative isn't
   carried; that check now covers the same values.
3. *Defaulting a prediction to the data set's scenario vs. raising.* Default (user choice), consistent with the
   existing y0 / protocol defaults; mismatches with the default raise instead of silently simulating something else.
4. *Lab alignment.* The lab compares with the scenario's run at exactly the data's times, as the fit does: no
   interpolation, no reindexing that could hide a missing time.
5. *Rules drifting between `Condition`, `Prediction` and ensembles.* One validator; ensembles reuse the kind it
   returns.
6. *`Fit.model` of a scenario member is ambiguous.* The unedited member with its fitted values, documented on the
   ensemble functions.
7. *Augmented fits.* Deferred at the time, done in #290 (below).
8. *Runner inconsistency.* `analysis.execute` uses Native by default, fits use the fit's runner (ADR 0015 point 3);
   accepted by an earlier user decision.

## Implementation review (2026-12-02), resolved

- Reads of condition parameters are allowed (see A).
- `analysis.execute`: Native's Radau gets `(10·rtol)^(3/2)` so RADAU5 (which solves at `0.1·rtol^(2/3)`) runs at the
  file's tolerance; file rtol below ~1e-11 would fall under RADAU5's `rtol > 10·UROUND` limit, so those go straight to
  Scipy instead of failing every solve first.
- A prediction's own scenario wins over the single data set's inherited parameters it sets or edits (as the
  prediction's own parameters do), instead of raising as if the prediction had set them.
- Every time of a prediction band is checked against the scenario's output window, not only the prediction's own.
- The diagnose step reports "done" (`passed=None`), not "failed", when hidden states are skipped for scenarios.
- `Prediction.overridden` keeps its pre-existing meaning (its own parameters and y0) and is used again.

## Augmented fits (#290, 2026-12-04)

User grill 2026-12-04, then an independent devil's-advocate review.

- **F. h(0) per chain root.** With `fit_h0`, data sets whose scenarios share a chain root share one `{h}_0_{root.name}`
  per hidden state, an `InitialAssignment` the executor evaluates where every chain starts
  (`model.get_initial_conditions()`); a `from` child continues with the hidden states its prefix ended with. Data sets
  without a scenario keep `{h}_0_{data set}`. Roots are grouped by object identity (`Scenario` is `eq=False`); two
  different roots with one name, or a root named like a plain data set, raise. Rejected: h(0) per data set (a child
  would replay its parent's prefix with another h(0): two hidden trajectories for one experiment) and per recorded run
  (resets the carried state, which no scenario op does). With exactly one h(0) group, it is written into `.model`'s
  block `h0` (generalises the single-data-set rule).
- **G. Hidden states set by a scenario.** With `fit_h0`, a chain that sets or edits a hidden state (`initial`, `pre`
  `set`, protocol steps, root edits) raises (`_check_overlap`, as for fitted names); without `fit_h0` it may. Reads
  (`init.<h>` in expressions) are fine: their derivatives are carried. Every scenario data set is also checked against
  all fitted names up front (`p0`, weights, h(0), condition-specific names), not only per stage.
- **H. Scales** come from the scenario executor's recorded run at the data's times (prefix, `pre`, root edits,
  condition parameters, readouts zeroed), like the plain path's run at the data's times and what the residual sees.
- **I. Kinds and protocols.** Both `augmented_time_course` and `augmented_protocol_time_course` take timeCourse and
  protocol scenarios (no `residual_fn` bakes in a kind, unlike decision D). `protocol=` covers only data sets without
  a scenario: a protocol mapped to a scenario data set, or one left unused, raises; the "some data sets have a
  protocol" check counts only plain data sets.
- **J. `AugmentedFit.models[name]`** is the unedited member (condition parameters, fitted values, h(0) parameters),
  like D; root edits are applied to each stage's own copy of the part (`apply_edits` after the h(0) parameters were
  added). Scale and result simulations of scenario data sets use the fit's runner with `integrator=` swapped in.

### Devil's-advocate points and their resolution

1. *The prefix cache key ignores the weights* (confirmed, blocking). `_conditions._key` held
   `get_parameter_values()`, not the weights, so a `from` prefix with hidden states was reused after the weights
   changed: stale residuals and gradients. The key now holds `get_addressable_values()` (parameters + weights). This
   also affected identify / select fits of models with hidden states. Regression test fails without the fix.
2. *`fit._problem._edited` rebuilds from the problem's model and would drop the per-part h(0) parameters*
   (confirmed). Augmented fits don't use it: each stage applies the root edits to its copy of the part's model.
3. *Identity grouping is fragile under copies.* Kept: `Scenario` has no value equality, a pickle round trip of the
   conditions (`lab.resume`) keeps shared roots shared, and two different roots named alike raise instead of
   silently splitting a group.
4. *h(0) is unidentifiable after a steady-state `pre` run.* True, as for a plain data set whose hidden states relax
   fast: its gradient is ~0 and the fit leaves it at its start. Not rejected; no estimability check covers h(0) today.
5. *Leave-one-condition-out in #267.* Root-shared h(0) is the contract #267 inherits: a held-out child keeps the
   h(0) fitted from its root's other data sets; holding out a whole root group leaves its h(0) at the block's `h0`.
   #267 decides its folds.
6. *Sensitivities w.r.t. a root h(0) through a prefix.* Tested against central differences (rel. error < 1e-4).
7. *Scale init on the output clock.* Times are output times as in the residual; scales are RMS values, so the clock
   doesn't enter them.
8. *Prefix cache size.* With weights in the key every objective evaluation is a new key; the cache still serves
   data sets sharing a prefix within one evaluation, which is its purpose. Unchanged (LRU of 64).

### Implementation review (2026-12-04), resolved

- The scenario checks ran after the block scaling (a scenario setting `k` was simulated first): they now run before
  it, against `p0` and the weights (h(0) parameters don't exist in the scenario's model, so they can't be set by it).
  Root edits that can't be applied to the augmented model (e.g. `clampVariable` of a block input) raise there, naming
  the condition and the scenario.
- With `fit_h0`, adding the h(0) parameter to each data set's copy gave the data sets of one chain different
  structures, so they didn't share the cached prefix: each chain root now gets one model with its h(0) parameters,
  which its data sets copy (plain data sets keep theirs per data set, after their condition's `y0`).
- `analysis._conditions.check_hidden_states` (next to `check_parameters`) instead of calling `_check_overlap`;
  `_augmented._with_root_edits` instead of a second `_edited`; `integrator=` with a runner that isn't a dataclass with
  an `integrator` field raises a `TypeError` that says so.
- Tests added for root edits, `pre` runs and protocol scenarios with real steps (results equal the scenarios' runs
  of the unedited `models[name]` with the edits applied), the shared structure of a chain, two h(0) groups, the
  integrator swap and the check order.
