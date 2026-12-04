"""Candidate experiments + local FIM design criteria (phase 1 of the OED suite).

Issue: 260
Title: oed_candidate_fim_design
Blocked-by: 257, 258, 288

Grill 2026-11-30: shared `fit.Setting` base for `Condition` / `Candidate`; two-level
criteria (general `DesignCriterion.score(info, allocation)`, FIM criteria are thin
`(F) -> float` wrappers); one result type `Design` (`next_experiment` = `batch(k=1)`
without exchange); parameter-sample axis in `information` from the start; automatic
sample selection under a budget; designs default to `variance_term=True` with public
data-free `Noise.d_sigma` / `fisher_weights`; `prior_information=` FisherInformation or labelled
matrix + `ridge=`; greedy + Fedorov exchange, brute force for tiny spaces.

The API is skeleton code in src/mxlpy (`graph.py query planned '#260'`).
"""
