"""Model adequacy / Markov check with a library of augmented-ODE corrections.

Issue: 267
Title: model_adequacy_markov_check
Blocked-by: 229, 257

The API is skeleton code in src/mxlpy (`graph.py query planned '#267'`).

Grill decisions (2026-12-07):
- Corrections: every library entry is ONE hidden-state block (augmented_time_course only
  trains blocks; the skeleton's add_term path is dropped). additive=[X] -> n_hidden=0,
  targets=[X], "additive"; relative=[R] -> n_hidden=0, targets=[R], "relative";
  hidden_states=[k] -> n_hidden=k, targets=all variables, "additive". layers=(8,), block
  name "adequacy", block seed derived from `seed`. Row names "additive X", "relative R",
  "hidden_states=k"; "base" is reserved (also a row of `table`).
- SIGNATURE / BREAKING: CorrectionLibrary.delay removed (user).
- Always fit every correction (user); `triggered` is informational: pd.Series of bool,
  index ["whiteness", "runs", "chi2"]. Fix the docstring ("trigger fits" -> reported).
- Noise: given `noise` wins; else estimate_sigma(data) ONCE (replicates, else its existing
  Gasser-Sroka cubic pseudo-residuals) and FIXED for chi2, every fit, CV and the bootstrap;
  never from base residuals (makes chi2 vacuous, inflates sigma). Drop `_augment`'s
  noise=1.0 fallback. SIGNATURE: Adequacy gains `noise: pd.Series` (sigma per observable)
  and `noise_source: pd.Series` ("given" | "replicates" | "differences" | "floor"); warn
  when the floor fallback is used or < 10 points per observable (user: report + warn;
  estimate_sigma itself unchanged, it already removes cubic trends).
- best (user): candidate iff held-out NLL beats base by > 1 SE of the per-fold
  differences (correction - base) AND bootstrap LRT p < 0.05; among candidates the one with
  the smallest effective dof whose held-out NLL is within 1 SE (SE of the lowest-NLL
  candidate's per-fold differences) of the lowest; else "base". No multiplicity correction
  (documented).
- CV: folds = scenario chain-root groups (`fit._augmented._h0_groups` contract); base
  mechanistic parameters are refitted on each training set; a held-out group keeps the
  block h0; its `local` parameters stay at the full-data values (documented leak, same for
  base and corrections). With < 3 groups (user, after devil's advocate): held-out NLL is
  reported (NaN for 1 group) with a warning but NOT used; best = LRT p < 0.05, then the
  smallest effective dof.
- Bootstrap LRT: T = 2 (NLL_base - NLL_corr) with the fixed sigma. Replicates simulate the
  fitted base + Gaussian noise; the base refit (start: `parameters`) and the replicate data
  are SHARED by all corrections; the corrected refit starts from the block's initial
  weights (null-consistent, not the observed fit's weights) and the replicate's base fit;
  T* = max(0, .); p = (1 + #{T* >= T}) / (B_valid + 1); failed replicates dropped, warn if
  > 10 %. Run only for corrections that pass the CV criterion (when CV is used; all
  otherwise); others get p = NaN. Replicates run in parallel (existing parallel map, memory
  cap in mind). n_bootstrap=0 skips the LRT (warning; the LRT clause is then dropped).
  Same minimizer/penalties/priors as the observed fits. SIGNATURE: default n_bootstrap
  200 -> 199.
- Effective dof: Gauss-Newton tr(J (J^T J + Lambda)^-1 J^T) on standardised residual rows,
  Lambda = weight-prior curvature (1/s^2) + correction-penalty pseudo-data rows; over all
  fitted values; correction dof = total - number of base parameters. Reported + tie-break.
  Documented: GN ignores residual curvature, underestimates dof of misspecified fits.
- Re-profiling: only ONE correction (cost): `best`, or if best == "base" the top-ranked
  correction (lowest held-out NLL; lowest LRT p when CV isn't used). Weights are nuisance
  values re-optimised at every profile step; the profile loss keeps the weight priors
  (`prior=`) and the correction-penalty pseudo-data (`penalty=`), as in the fit. Table:
  per mechanistic parameter width ratio corrected/base and a flag "identifiable only
  without the correction" (closed base interval, open/flat corrected one); NaN rows for
  unprofiled corrections. Note the penalised profile makes the threshold approximate.
- SIGNATURE: adequacy gains `bounds` and `prior` (passed to fits, CV, bootstrap, profiles).
- Adequacy.model(name) -> (augmented model, fit.Fit whose parameters include the weights;
  loss = NLL); "base" -> (model, its fit at `parameters`). weights(name) -> that block's
  weight names (no h0 names: fit_h0=False). Docs: best == "base" doesn't block
  correction(name) / model(name) for #268/#269; hidden_states=k corrections depend on h,
  #268's `_hidden_to_intermediate` handles that.
- Steady-state data raise (`_time_courses`); chi2 n_parameters = len(start) (locals incl.).
- plot.adequacy: 3 panels: trigger p-values; held-out dNLL ranking annotated with LRT p;
  the best (or top-ranked) correction over time.
Fold-ins:
- Section 11 bounds/prior/penalty/transform for design.RobustMaxMin and
  identify.profile_wise_prediction, mirrored from PredictionWidth (profile_wise_prediction's
  `bound` sides stop counting as open once it takes fit bounds). Own commit, no issue.
- Section 11 discrete adjoint with LSODA/CVODE (-1002) - C-side (user): in mxl-solvers'
  discrete_adjoint.c a non-finite vjp entry J_ij with cotangent lambda_i exactly 0
  contributes 0 (exact: d(lambda^T f)/dy has no f_i term); a non-zero cotangent still
  returns -1002. Push mxl-solvers via sync.sh (no release/tag), vendor into mxlpy-native
  with scripts/vendor.sh (user cuts the mxlpy-native release; bump MxlPy's pin then).
  PLUS MxlPy guard (primary, covers old wheels): a non-finite adjoint gradient is a
  failure -> next candidate method; `auto` raises with the list of tried methods when all
  fail. Test: sqrt(x) at x=0 with LSODA/CVODE vs Radau / FD (relative error).
Devil's advocate: folded in: null-consistent cold start of corrected bootstrap refits;
shared base refits/replicates; LRT only for CV-passing corrections; n_bootstrap=0;
parallel replicates; re-profile the top-ranked correction when best == "base"; docs on
best == "base" and h0/weights; guard as primary adjoint fix + raise listing methods.
Rejected: score test instead of bootstrap LRT (spec asks for the LRT); inf*0 objection
(wrong for exactly-zero cotangents); "estimate_sigma inflates on sparse data" (it already
uses cubic pseudo-residuals). User tradeoffs: CV enters the rule from 3 groups on (chosen
over 2); sigma: report + warn (second differences already implemented). Full critique
goes into docs/design/adequacy-design.md.
Start here:
- src/mxlpy/select/_adequacy.py:29 - CorrectionLibrary.names (drop `delay`), then
  _augmented_model (:192), _time_courses (:221), _standardised_residuals (:182),
  _triggers (:167), _augment (:199), _loco_cv (:226), _bootstrap_lrt (:240, restructure
  to share replicates across corrections), _effective_dof (:251), _reprofile (:256),
  adequacy assembly (:164), Adequacy.correction/model/weights (:82-93); drop @planned.
- src/mxlpy/plot.py:2822 - plot.adequacy.
- Dependents to keep working: _flow_adequacy (tests/test_planned_api.py:157) -> real
  test; #268 select/_proposals.py:82-162 (Adequacy._base/_data/correction); #269
  design/_misspecification.py:26 (model/weights); notebook docs/optimal-experimental-design.ipynb
  steps 7-8 (TODO.md section 9).
- Files to read: fit/_augmented.py :82-130, :204-345, :456-707, :708-820;
  _hidden_states.py :563-700; fit/diagnostics.py :76-128, :153-330; fit/losses.py :239,
  :357; identify/_profile.py :562; adjoint_sensitivities/_core.py :1020-1060, :1260-1290;
  adjoint_sensitivities/_discrete.py :50-60; spec
  misc/mxlpy-research/features/accepted/model_adequacy_markov_check.md.
"""
