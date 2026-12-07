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
"""
