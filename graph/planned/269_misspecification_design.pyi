"""Designs that detect / learn model misspecification (corrections) and separate corrected rivals.

Issue: 269
Title: oed_misspecification_design
Blocked-by: 260, 267

The API is skeleton code in src/mxlpy (`graph.py query planned '#269'`).
From #266 (2026-12-05, docs/design/bayesian-design.md): `ModelEig` takes the model probabilities from
`info.model_weights` (pass them via `batch(model_weights=...)`); rival mappings accept `(model, fit.Posterior)`,
so each model's predictive is its posterior cloud.
"""
