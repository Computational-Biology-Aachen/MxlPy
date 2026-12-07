"""Designs that detect / learn model misspecification (corrections) and separate corrected rivals.

Issue: 269
Title: oed_misspecification_design
Blocked-by: 260, 267

The API is skeleton code in src/mxlpy (`graph.py query planned '#269'`).
From #266 (2026-12-05, docs/design/bayesian-design.md): `ModelEig` takes the model probabilities from
`info.model_weights` (pass them via `batch(model_weights=...)`); rival mappings accept `(model, fit.Posterior)`,
so each model's predictive is its posterior cloud.
From #267 (2026-12-07, docs/design/adequacy-design.md): `Adequacy._base` = (model, base refit at the fixed
noise), `Adequacy._data` = the conditions with that noise attached; every correction is one hidden-state block
`"adequacy"` (`select._adequacy.BLOCK`, layers (8,)); `correction(name)` / `model(name)` / `weights(name)` work for
every fitted correction even when `best == "base"` (`model("base")` = the refitted base, `weights("base") == []`);
`hidden_states=k` corrections depend on the hidden states h. `CorrectionLibrary.delay` is gone (BREAKING).
From #268 (2026-12-07, `select._proposals` module docstring): `Proposals.rivals()` = {label: (model with the
refitted values, Fit)} for every proposal whose refit didn't fail, plus `"base"` (refitted in the same `compare`);
`rivals(include_corrected=True)` adds `"corrected: <correction>"` (= `Adequacy.model`, parameters include the NN
weights) — opt-in, for detection designs. Proposal parameters are named `{param}_{template}_{species}_{target}`
(model units: k·P, Km back-scaled; `_2` suffix on a clash), intermediates add `z_{R}_{y}` (z(0) = 0, not fitted)
and `kz_{R}_{y}`. `Proposals.table["linear_regime"]` flags a k–Km ridge (fitted Km > 10 × the species' max):
expect a singular FIM there. No Akaike weights on proposals (structure search on the same data): weight rivals
equally or by SMC evidence, not by `Selection` weights.

Grill decisions (2026-12-07, auto):
- detect = profiled noncentrality (Atkinson 1972 / T-optimality, linearised refit of the base under H0):
  λ(A) = ‖(I − H_n) d_s‖², d_s = sqrt(r)·sqrt(w_fisher)·(y_corrected − y_reference) over every selected cell of the
  allocation (scheduled included, rows as `_allocation_rows`), H_n = J_n (P_n + J_nᵀJ_n)⁺ J_nᵀ the hat matrix of the
  nuisance columns J_n (design `wrt` minus `weights`, same sqrt(r)-scaled noise-weighted rows), P_n = nuisance block of
  `info.prior` (zero if None: flat, i.e. profiled). wrt == weights ⇒ no nuisance ⇒ λ = Σ r d²/σ² (conditional on the
  fitted mechanistic values). Monotone in added cells (gains ≥ 0), linear in replicates, reported as λ (χ²
  noncentrality of the LR test of "no correction"; NOT nats, unlike learn: documented). Pseudo-inverse with a
  relative eigenvalue cutoff (null(P_n+JᵀJ) ∩ range(Jᵀd) = ∅, so the projection is well defined). (auto, researched:
  T-optimality / Atkinson profile the nuisance; Box–Hill/Buzzi-Ferraris discount by prediction variance)
- detect "accounting for its uncertainty" = `design.Expected(CorrectionDetection(...))` over a weights `Posterior`
  (E_w[λ]), not a variance term inside λ: the marginal form dᵀ(I + JΣJᵀ)⁻¹d saturates at w̃ᵀP w̃, so with
  P = I/0.1² the ranking of informative candidates is set by the prior (DA). The criterion stays deterministic
  (`uses_samples=False`, scored at the single sample). (auto; rejected: marginal/Box–Hill form; C&D's KL, which
  rewards uncertainty) — fix the spec's "detect criterion of Catanach & Das" attribution (C&D = KL/expected log Bayes
  factor) when moving it to done/; cite Atkinson 1972, Atkinson & Fedorov 1975, Box–Hill 1967.
- Reference prediction = the augmented model with the output of every block owning one of `weights` zeroed, at the
  same sample values: hidden-state blocks set the readout W = 0 (exact, h doesn't feed the targets); Markovian blocks
  set the last layer's weights + biases = 0, valid only if the output activation f has f(0) = 0 (None, tanh; checked
  symbolically via `layers[-1].apply(0)`), else ValueError (softplus/sigmoid would leave f(0) ≠ 0, DA). Mechanism must
  be a preset ("additive", "relative": term 0 ⇒ no change); custom Mechanism → ValueError. One extra simulation per
  candidate, lazy (not prefetched), cached through a new private `CandidateInformation._reference_predictions(
  model_name, sample, candidate, blocks)` (the criterion doesn't touch `info._cache`; #270/#271 reuse it). Reference
  failures are handled like the other lazy simulation failures. (auto, researched: Plate 2024 outer scale p_o = 0)
- learn = D_s-optimality over the weights: ½[log det S_w(F + P) − log det S_w(P)], F = Σ_allocation J_sᵀJ_s over all
  `wrt` columns, S_w = Schur complement onto the weight block (nuisance = wrt minus weights; pinv for a singular nuisance
  block), P = `info.prior` + I/weight_prior_scale² on the weight block (other blocks of P as given). wrt == weights ⇒
  DOptimal()(F_w, P). In nats, comparable with `Eig`. (auto, researched: Shulkind et al. Bayesian D / DuMouchel–Jones
  ridge; Plate 2024 itself uses the joint FIM + lumping/SVD, not a ridge — cite Shulkind, not Plate, for the ridge)
- SIGNATURE: new field `weight_prior_scale: float = 0.1` (= `select._adequacy._WEIGHT_PRIOR_SCALE`, used by learn
  only). Docstring: `prior_information` must be the information of the data WITHOUT the weight prior (it is added
  here once; don't also pass a prior that contains it); the correction_penalty's curvature is left out of P. info.prior
  excludes the scheduled allocation (batch keeps it separate), so scheduled cells count once via the allocation. (auto)
- `wrt` must contain every name of `weights`, else ValueError ("pass wrt=adequacy.weights(name), or the estimated
  parameters + weights to profile them out"). Docs: wrt == weights is conditional on the fitted mechanistic values and
  over-claims a correction a base parameter could absorb; the notebook uses wrt = estimated parameters + weights.
  `_flow_adequacy` (wrt=weights) stays valid. (auto, researched: Plate 2024 / Atkinson don't condition)
- BREAKING (units): hidden-state weight/bias/readout names are never log-transformed — `transform="log"` skips them
  (they're sign-random; positive ones got log10 units and `_unit_factors` raised on samples ≤ 0), a transform mapping
  that names one raises. Fix at the `_log_parameters` call in `_information` with the model's
  `get_raw_hidden_states()` weight names as an exclude set; changes existing designs with weights in wrt (commit `!`).
  (auto, researched: PEtab.jl `PEtabMLParameter` / PEtab SciML keep network params linear)
- Edge cases: `weights=[]` (e.g. `Adequacy.weights("base")`) → ValueError in `__post_init__`; names that are no
  hidden-state weight names of the model → ValueError at first score; deterministic ties (blind candidates, λ ≈ 0) not
  broken; detect trusts the fitted NN where it extrapolates (documented; Expected over a Posterior tempers it);
  steady-state candidates and relaxed (non-integer) replicates work through sqrt(r). d uses the same Fisher weights as
  the info rows (variance_term=False default ⇒ 1/σ). (auto)
- Discrimination: nothing new; `discriminate(proposals.rivals())` keeps the corrected rival out by default
  (`include_corrected=False`), equal model weights unless `model_weights` given. (auto)
Fold-ins:
- Notebook step 8 + §9 text (docs/optimal-experimental-design.ipynb): detect design (wrt = estimated params + weights)
  for the flagged correction, then `discriminate(proposals.rivals())`; add a short docs/design/misspecification-design.md
  (decisions + DA record below).
Not folded in (auto):
- `identify.prediction_band(method="integrated")` saturation bug — size M, shares no symbols, left for a later run.
- I-optimal (correction-output covariance) learn variant — follow-up idea from DA (weight-space D is gauge-dominated
  for ~50 NN weights), not in the spec.
Devil's advocate: (1) marginal detect form saturates at the prior → replaced by profiled noncentrality + Expected for
  uncertainty (auto, rejected alternative: Box–Hill marginal form). (2) P in the flow is only the ridge → P no longer
  enters detect; learn documents prior_information = data information without the weight prior, scheduled counted
  once. (3) zeroing the output layer isn't exact for f(0) ≠ 0 → checked, raises. (4) wrt == weights over-claims →
  documented, notebook profiles. (5) units fix location → exclude set from the model, BREAKING. (6) reference cache
  exposed as a CandidateInformation method, sample handling = single sample. (7) pinv with relative cutoff; λ vs nats
  scales documented. (8) learn test must use a nuisance against a direct block inverse (not tautological);
  DOptimal(target=) is Prediction-based, so the Schur log det is hand-rolled (small).
Start here:
- src/mxlpy/design/_misspecification.py:48 — `CorrectionDetection.score`: learn (D_s over weights) and detect via
  `_correction_signal`; add `weight_prior_scale` + `__post_init__` checks; drop `@planned(269)`.
- src/mxlpy/design/_misspecification.py:56 — `_correction_signal`: profiled λ from d_s (needs reference predictions)
  and the nuisance rows.
- src/mxlpy/design/_information.py:~341 — add `_reference_predictions` (zeroed block outputs, cached), and the
  weight-name exclusion at the `_log_parameters` call (:860).
- Tests: `_flow_adequacy` (tests/test_planned_api.py:156-175) → real test; reference == base prediction for
  Markovian + hidden-state blocks (and ValueError for a softplus output); λ == Σ r d²/σ² without nuisance; profiled λ
  == direct projection; a nuisance that fully absorbs the correction ⇒ λ ≈ 0; λ linear in replicates; two candidates
  of different information rank correctly; learn with a nuisance == direct block-inverse D_s; weights linear under
  transform="log"; error cases.
- Dependents to keep working: `_flow_criteria` (tests/test_planned_api.py:69-92, mode="learn"), `_flow_adequacy`,
  #270 (`Candidate | Free`: score code must not assume fixed candidate fields), #271.
- Files to read: src/mxlpy/design/_information.py 119-200, 341-420, 850-1063; _criteria.py 84-260; _select.py
  119-260, 319-365, 510-540; select/_adequacy.py 60-80, 220-260, 773-800; _hidden_states.py 200-300, 374-470,
  563-640; select/_proposals.py (rivals); docs/design/adequacy-design.md, bayesian-design.md; spec
  misc/mxlpy-research/features/accepted/oed_misspecification_design.md; TODO.md §7/§9.
"""
