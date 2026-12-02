# Scenario conditions beyond identify / mcmc / select

**Status:** Accepted (2026-12-02), follow-up to #288 (TODO.md), no issue
**Scope:** `fit.Condition`, `identify.Prediction`, `fit.ensemble_*`, `carousel_*`, `lab.FittingLab`

ADR 0015 made analysis scenarios fit conditions (`fit.Condition(data, scenario=...)`) for `identify`, `fit.mcmc` and
`select`. This records how the remaining fitting routines take them, as decided in a user grill and an independent
devil's-advocate review.

## Decisions

- **Scope.** Ensemble and carousel fits (carousel wraps the ensemble functions), `identify.Prediction(scenario=...)`
  and the fitting lab. Augmented fits keep raising `NotImplementedError` (their per-data-set h(0) parameters and the
  scaling of the blocks along the mechanistic trajectory don't follow scenario chains); TODO.md stays partial.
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
7. *Augmented fits.* Deferred; TODO.md stays partial.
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
