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
"""
