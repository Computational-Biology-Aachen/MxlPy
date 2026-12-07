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
"""
