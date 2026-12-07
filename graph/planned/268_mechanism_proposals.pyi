"""From a learned correction to readable candidate mechanisms (sparse regression).

Issue: 268
Title: correction_to_mechanism_regression
Blocked-by: 267

The API is skeleton code in src/mxlpy (`graph.py query planned '#268'`).
From #267 (2026-12-07, docs/design/adequacy-design.md): `Adequacy._base` = (model, base refit at the fixed
noise), `Adequacy._data` = the conditions with that noise attached; every correction is one hidden-state block
`"adequacy"` (`select._adequacy.BLOCK`, layers (8,)); `correction(name)` / `model(name)` / `weights(name)` work for
every fitted correction even when `best == "base"` (`model("base")` = the refitted base, `weights("base") == []`);
`hidden_states=k` corrections depend on the hidden states h. `CorrectionLibrary.delay` is gone (BREAKING).

Grill decisions (2026-12-07, auto):
Δ, targets, rows
- The regression target is the block's contribution Δ = mechanism(prev, term) - prev (`AugmentedFit.correction`,
  an absolute rate per target). A proposal puts symbolic terms at the correction's own target with its own mechanism, via
  `add_term(..., target=, mechanism=)` on the base model from `adequacy.model("base")`.
  - "additive X": rate terms added to dX/dt (sign carried by the term fn, coefficient > 0).
  - "relative R": multiplicative factors of v_R (see Library). The regression feature is v_R·(g - 1), so there is no
    division by v_R. (auto)
- `hidden_states=k` corrections get the intermediate templates ONLY, no term regression. The spec says "instead of
  terms"; Δ is history-dependent there, so state regression would propose confident wrong sinks or sources. (auto,
  devil's advocate; the reactive-SINDy vector-ansatz variant was rejected as unneeded)
- Rows: re-simulate each data set's corrected model (`AugmentedFit.models`) at 200 points inside that set's data time
  range. Read the variables (hidden excluded), the reaction rates and the Δ readout there. If a set can't be
  re-simulated, fall back to its data times (`adequacy.correction`). `_states` returns the states and Δ on the same
  rows; the skeleton's `target = adequacy.correction(...)` line changes accordingly (internal, no public SIGNATURE).
  (auto, researched: the SciML missing-physics showcase evaluates the UDE densely inside the data range; Strouwen
  2025 uses the data times)
- Species slots = variables plus "inputs": parameters whose value differs between the data sets of `adequacy._data`
  (constant in time within a set). The spec says "states/inputs". (auto, devil's advocate)
- UserWarning (still proposes) when `correction != adequacy.best`, `"base"` included. ValueError when RMS(Δ) <
  1e-12·scale ("nothing to explain"), when `max_terms < 1` or `n_proposals < 1`, or when the library is empty. (auto)
Library (`RateLawLibrary`)
- SIGNATURE: new field `kinds: dict[str, Literal["rate", "factor"]]`. Rate terms serve additive targets, factors
  serve relative targets. (auto)
- Templates are evaluated on x~ = x / RMS(x). The RMS is global: pooled over all data sets' dense rows. Km, Ki and Ka
  grids are therefore dimensionless and are back-scaled when the model is built. (auto, devil's advocate: per-set
  scales made Km mean different things per condition)
- Species slots are the positional args of the callable that are not grid params. Pairs are ordered, x = y allowed.
  Column names are readable, e.g. `mm(S; km=0.3)`.
- `default()`:
  - rate terms:
    - constant 1
    - mass_action x~
    - mass_action_2 x~·y~
    - mm x~/(km+x~), km ∈ {0.1, 0.3, 1, 3, 10}
    - hill with n ∈ {2, 4} and km as for mm
    - mm_inhibited x~/(km+x~)/(1+y~/ki), km and ki ∈ {0.1, 1, 10}
  - factors (exact forms in the model, multiplied together when there are several):
    - inhibition g = 1/(1+(y~/ki)^n), n ∈ {1, 2, 4}
    - activation g = 1 + a·y~/(ka+y~), with a > 0
  - A relative proposal is ONE relative term with fn = Π g_i - 1, so v_R·Π g_i. "Inhibition by y" is then only ever
    named for a model that is that form. (auto, devil's advocate: c·MM(y) with c free is not inhibition and goes
    negative for c > 1)
  - The chain-trick delay moves out of the library into the intermediate templates; fix the class docstring.
Screen (`_best_subset`, `_stlsq`)
- Features and target are normalised by their RMS. Each data set gets equal weight (its rows × 1/sqrt(n_rows)). No
  uncertainty weighting: the network has no uncertainty estimate. (auto, researched: pysindy / DataDrivenDiffEq use no
  row weights, Mangan 2017 weights each series equally; rejected: down-weighting rows far from data times)
- Exhaustive best subset up to `max_terms` by least squares. Skip subsets with condition number > 1e8. Allow at most
  one grid variant per (template, species), the best.
- `_stlsq` (threshold 0.1 on normalised coefficients, ≤ 10 iterations) only screens. It runs when Σ_k C(p, k) > 2e5:
  keep the union of the nonzero features at thresholds {0.1, 0.03, 0.01}, capped at 40 by |coef|.
- Score: AICc = n_data·log(MSE_dense) + 2k + 2k(k+1)/(n_data-k-1). n_data counts the data points, not the
  autocorrelated dense rows, and MSE keeps the scales consistent. (auto, researched: Mangan 2017 / Strouwen 2025 only
  screen by regression and rank after the refit)
- Diversity: at most 2 proposals per (species set, sign) family, so MM, Hill and mass action of one species can't take
  all n_proposals slots. Refit the top `n_proposals` after that. (auto, devil's advocate)
Refit and ranking
- ONE `compare(models | {"base": base}, adequacy._data, p0, bounds=...)`. The loss is the default Gaussian NLL from
  the noise attached to `_data`, as in adequacy. Test: the base row's NLL equals `adequacy.table.loc["base", "nll"]`
  (rtol 1e-6). (devil's advocate)
- p0:
  - mechanistic parameters: the base fit's values as fixed starts
  - coefficients, a: the back-scaled regression value, log-uniform ±1 decade, bounds (0, inf)
  - Km, Ki, Ka: grid × scale, freed, same distribution
  - Hill n: freed, start at the grid value, bounds [1, 6], so it is counted in k (devil's advocate: fixed n chosen by
    the data biased the AICc towards Hill)
  - (auto, researched: SciML refits from the sparse values; pyPESTO select seeds from the previous MLE)
- Parameter names: deterministic identifiers `{param}_{template}_{species}[_{target}]`, independent of rank and
  label. When two proposals share a name with different starts, the higher-ranked proposal's start wins (the
  multistart covers ±1 decade). (auto)
- The NN-corrected model is never in `compare`, because its dof are ill-defined.
- `Proposals.table`: one row per proposal plus "base", sorted by AICc, `"base"` row included.
  - Columns: `label`, `terms`, `target`, `mechanism`, `screen_aicc`, `r2`, `n_params`, `nll`, `aicc`, `delta_aicc`.
  - `conserves_mass`: False for additive source/sink terms. The docs carry the caveat "hypotheses; designs decide".
  - `linear_regime`: True when a fitted Km/Ki is > 10 × the species' max, i.e. a k–Km ridge that is non-identifiable
    for #269. A flag only, no Hessian check here.
  - No Akaike `weight` or `support` labels: the structure search used the same data, so they would overstate the
    evidence. (auto, devil's advocate; rejected: keeping weights)
  - No held-out NLL. (auto; rejected: a condition-level holdout refit)
- A failed refit keeps its row with NaN, raises a warning and is excluded from `rivals()`. Check that `compare`
  tolerates one failing model; if it doesn't, catch it per model.
- Labels (= `rivals()` keys) are readable and unique: "v3 · inhibition by y", "S · MM(S) sink", "intermediate
  A→z→B", with " (2)" on clashes. `rivals()` returns models with the fitted values set (as `Adequacy.model`), plus
  "base", plus "corrected: <correction>" (`adequacy.model(correction)`).
- SIGNATURE: `rivals(include_corrected=False)` by default. The corrected rival's parameters are NN weights, so it is
  opt-in for detection-style designs (`Adequacy.weights`); `_flow_adequacy` stays valid. (auto, devil's advocate;
  rejected: default True)
Intermediate templates (`_hidden_to_intermediate`, hidden_states only)
- For every reaction R and each product y (stoichiometry > 0): R produces z instead of y, plus a new reaction
  z → y = k_z·z.
  - z(0) = 0, not fitted.
  - k_z: log-uniform on [1/T, 30/T], nominal 3/T, bounds (0, inf); T is the longest data set's span.
- Refit ALL pairs, with no pre-ranking cap; warn when there are more than 30. (auto, researched: transit
  compartments (Savic 2007) start empty with k = (n+1)/MTT; devil's advocate: a Δ-RMS cap can drop the true pair)
Fold-ins:
- `Proposals._base` typing: `adequacy._base` is (model, dict). Use `_base = adequacy.model("base")` (model, Fit) and
  `base_pars` = its `best_pars`. `_corrected = adequacy.model(correction)`, always set (keep the `| None`).
Not folded in (auto):
- none. No other open item touches `select._proposals`, `Adequacy` or `compare`. The §11 `prediction_band
  ("integrated")` and `trajectory_similarity` items are unrelated.
Devil's advocate: 14 points.
- Folded in:
  - the loss/base-NLL check
  - inputs as slots
  - exact factor forms
  - hidden_states as templates only
  - refit all templates
  - Hill n freed
  - the `linear_regime` flag
  - MSE-consistent screen AICc
  - the diversity cap
  - global scales
  - stable parameter names
  - `conserves_mass`
- Tradeoffs decided (auto):
  - `include_corrected=False` (rejected: True)
  - no Akaike weights or labels (rejected: keep)
  - no uncertainty / distance weighting of the dense rows (rejected: weight by distance to the data)
  - no held-out NLL (rejected: holdout refit)
Start here:
- src/mxlpy/select/_proposals.py:26 RateLawLibrary: add `kinds`, implement `default()` / `features()` on scaled
  states.
- :121 `_stlsq`, :131 `_best_subset` (screen AICc, diversity), :126 `_states` (dense re-simulation, inputs, Δ).
- :151 `_build_model` (add_term at the correction's target/mechanism, deterministic names, p0 and bounds).
- :158 `_hidden_to_intermediate`. :81 `propose_mechanisms` (warnings, one `compare`, table). :67 `rivals`.
- Dependents to keep working: `_flow_adequacy` (tests/test_planned_api.py:156-175) → #269 `design.discriminate`
  (needs (model, Fit) with named params), #265 posterior probabilities on rivals, §9 notebook step 7 (needs data
  where a correction wins; don't loosen the selection rule).
- Files to read: select/_adequacy.py:72-258, 657-830; fit/_augmented.py:82-125, 588-720; select/_select.py:147
  (Selection), :929 (compare); _terms.py (add_term mechanisms); docs/design/adequacy-design.md:54;
  misc/mxlpy-research/features/accepted/correction_to_mechanism_regression.md.
"""
