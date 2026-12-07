# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Designs that detect / learn model misspecification (corrections) (#269).

`CorrectionDetection` scores an allocation by how well it would detect the
correction of an augmented model (`select.Adequacy.model(name)`) or learn its
weights. Design record: docs/design/misspecification-design.md.

detect
    Profiled noncentrality of the likelihood-ratio test of "no correction"
    (T-optimality, Atkinson & Fedorov 1975; Atkinson 1972 for the profiling).
    With d the noise-weighted difference between the corrected predictions
    and the reference (the same model with the correction's output zeroed)
    in the selected samples (scaled by sqrt(replicates)), and J_n the
    noise-weighted Jacobian rows of the nuisance names (`wrt` without the
    correction's weights),

        λ = min_δ ‖d - J_n δ‖² + δᵀ P_n δ = dᵀd - dᵀJ_n (P_n + J_nᵀJ_n)⁺ J_nᵀd

    with P_n the nuisance block of the prior information (zero without one:
    profiled). The part of the correction a refit of the nuisance names
    could absorb doesn't count. λ is the χ² noncentrality, not nats.
learn
    D_s-optimality over the weights: ½[log det S_w(F + P) - log det S_w(P)]
    in nats, S_w the Schur complement onto the weights (nuisance profiled
    out), P the prior information plus I / weight_prior_scale² on the weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from mxlpy.design._criteria import _RTOL, _check_local, _logdet, _total
from mxlpy.design._information import _aligned, _hidden_state_blocks
from mxlpy.fit.losses import as_noise

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.types import Array

__all__ = ["CorrectionDetection"]

# Names shown in an error message
_SHOWN = 5


def _names(names: Sequence[str]) -> str:
    return str(list(names[:_SHOWN])) + ("..." if len(names) > _SHOWN else "")


@dataclass(kw_only=True)
class CorrectionDetection:
    """Detectability of a correction in the observables, or D_s-optimality over its weights.

    Use with the augmented model of `select.Adequacy.model(name)` and its
    weights `Adequacy.weights(name)`; discriminating base vs proposed rivals
    (`select.Proposals.rivals()`) uses `design.discriminate`.

    `wrt` (of the design) must contain every weight. Its other names are
    nuisance names, profiled out: pass the estimated parameters plus the
    weights, so a correction a refit of the mechanistic parameters could
    absorb doesn't count. `wrt=weights` conditions on the fitted mechanistic
    values and over-claims such corrections.

    `"detect"` is deterministic at the fitted weights (and trusts the
    network where it extrapolates); to account for their uncertainty, use
    `design.Expected(CorrectionDetection(...))` over a weights posterior.

    Parameters
    ----------
    weights
        Addressable weight names of the correction (of one or more
        hidden-state blocks of the model)
    mode
        `"detect"`: noncentrality λ of the likelihood-ratio test of "no
        correction" in the selected samples, with the nuisance names
        profiled out (the χ² noncentrality, not nats; linear in the
        replicates); `"learn"`: D_s-optimality over the weights (in nats,
        comparable with `Eig`)
    weight_prior_scale
        Standard deviation of the Gaussian prior of every weight (`"learn"`
        only), as in `select.adequacy`. Its information I / scale² is added
        here: the design's `prior_information` must be that of the data
        without the weight prior (the correction penalty is left out)

    """

    weights: Sequence[str]
    mode: Literal["detect", "learn"] = "detect"
    weight_prior_scale: float = 0.1
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions", "jacobian"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the weights, the mode and the prior scale."""
        if isinstance(self.weights, str):
            msg = "weights must be a sequence of weight names, not one string"
            raise TypeError(msg)
        self.weights = list(self.weights)
        if not self.weights:
            msg = (
                "No weights: the correction has none (e.g. Adequacy.weights('base')), "
                "so there is nothing to detect"
            )
            raise ValueError(msg)
        if len(set(self.weights)) != len(self.weights):
            msg = f"weights list a name twice: {self.weights}"
            raise ValueError(msg)
        if self.mode not in ("detect", "learn"):
            msg = f"mode must be 'detect' or 'learn', not {self.mode!r}"
            raise ValueError(msg)
        if not (math.isfinite(self.weight_prior_scale) and self.weight_prior_scale > 0):
            msg = (
                "weight_prior_scale must be finite and positive, not "
                f"{self.weight_prior_scale}"
            )
            raise ValueError(msg)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Noncentrality λ (detect) or the D_s information gain over the weights (learn)."""
        _check_local(self, info)
        if self.mode == "learn":
            name = info._model_name(None)  # noqa: SLF001
            _, weights, nuisance = _split(info, name, self.weights)
            return _learn(info, allocation, weights, nuisance, self.weight_prior_scale)
        return _correction_signal(info, allocation, self.weights)


def _split(
    info: CandidateInformation, model_name: str, weights: Sequence[str]
) -> tuple[tuple[str, ...], list[int], list[int]]:
    """Blocks owning the weights, columns of the weights and of the nuisance names in `wrt`."""
    owned = _blocks(info, model_name, weights)
    own = info._wrt(model_name)  # noqa: SLF001
    if missing := [w for w in weights if w not in own]:
        msg = (
            f"wrt lacks the weights {_names(missing)}: "
            "pass wrt=adequacy.weights(name), or the estimated parameters + "
            "weights to profile them out"
        )
        raise ValueError(msg)
    chosen = set(weights)
    return (
        owned,
        [own.index(w) for w in weights],
        [i for i, k in enumerate(own) if k not in chosen],
    )


def _blocks(
    info: CandidateInformation, model_name: str, weights: Sequence[str]
) -> tuple[str, ...]:
    """Hidden-state blocks owning one of `weights` (in model order); raises for other names."""
    raw = _hidden_state_blocks(info._models[model_name])  # noqa: SLF001
    owner = {w: b for b, block in raw.items() for w in block.weight_names(b)}
    if unknown := [w for w in weights if w not in owner]:
        msg = (
            f"{_names(unknown)} aren't weights of a "
            "hidden-state block of the model (use select.Adequacy.weights(name) "
            "with the model of select.Adequacy.model(name))"
        )
        raise ValueError(msg)
    used = {owner[w] for w in weights}
    return tuple(b for b in raw if b in used)


def _learn(
    info: CandidateInformation,
    allocation: Allocation,
    weights: list[int],
    nuisance: list[int],
    scale: float,
) -> float:
    """½[log det S_w(F + P) - log det S_w(P)], P with the weight prior."""
    fim = info._fisher(allocation)  # noqa: SLF001
    p = len(fim)
    prior = np.zeros((p, p)) if info.prior is None else info.prior.to_numpy(dtype=float)
    prior = prior.copy()
    prior[weights, weights] += 1 / scale**2
    base = _schur_logdet(prior, weights, nuisance)
    if not math.isfinite(base):  # pragma: no cover - S_w(P) ⪰ I / scale²
        msg = "The prior information of the weights isn't positive definite"
        raise ValueError(msg)
    return 0.5 * (_schur_logdet(fim + prior, weights, nuisance) - base)


def _schur_logdet(matrix: Array, keep: list[int], out: list[int]) -> float:
    """Log det of the Schur complement of `matrix` onto `keep` (pseudo-inverse of the rest)."""
    m = _total(matrix, None)
    a = m[np.ix_(keep, keep)]
    if out:
        b = m[np.ix_(keep, out)]
        c = m[np.ix_(out, out)]
        a = a - b @ np.linalg.pinv(c, rcond=_RTOL, hermitian=True) @ b.T
    return _logdet(_total(a, None))


def _correction_signal(
    info: CandidateInformation, allocation: Allocation, weights: Sequence[str]
) -> float:
    """Profiled noncentrality λ of the correction (weights vs zeroed outputs).

    λ = min_δ ‖d - J_n δ‖² + δᵀ P_n δ over the selected samples of
    `allocation` at the only parameter sample (see the module docstring),
    solved as one least-squares problem [J_n; L] δ ≈ [d; 0] with LᵀL = P_n
    (singular values below sqrt(_RTOL) of the largest count as zero, the
    relative eigenvalue cutoff of P_n + J_nᵀJ_n).
    """
    name = info._model_name(None)  # noqa: SLF001
    owned, _, nuisance = _split(info, name, weights)
    d_parts: list[Array] = []
    j_parts: list[Array] = []
    for cname, samples in allocation.samples.items():
        candidate = info._candidate(cname)  # noqa: SLF001
        r = _aligned(samples, candidate)
        keep = r > 0
        if not keep.any():
            continue
        pred = info._get((name, 0, cname), jacobian=False)[0]  # noqa: SLF001
        ref = info._reference_predictions(name, 0, cname, owned)  # noqa: SLF001
        noise = info.noise if candidate.noise is None else as_noise(candidate.noise)
        w = noise.fisher_weights(pred, variance_term=info.variance_term)
        diff = pred.to_numpy(dtype=float) - ref.to_numpy(dtype=float)
        root = np.sqrt(r[keep])
        d_parts.append((np.sqrt(w.to_numpy(dtype=float)) * diff).ravel()[keep] * root)
        if nuisance:
            jac = info._jacobian_array(name, 0, cname)  # noqa: SLF001
            j_parts.append(jac[keep][:, nuisance] * root[:, None])
    if not d_parts:
        return 0.0
    d = np.concatenate(d_parts)
    total = float(d @ d)
    if not nuisance or total == 0.0:
        return total
    jn = np.vstack(j_parts)
    if info.prior is not None:
        pn = info.prior.to_numpy(dtype=float)[np.ix_(nuisance, nuisance)]
        ev, vecs = np.linalg.eigh(0.5 * (pn + pn.T))
        root_prior = np.sqrt(np.clip(ev, 0.0, None))[:, None] * vecs.T
        jn = np.vstack([jn, root_prior])
        d = np.concatenate([d, np.zeros(len(nuisance))])
    delta = np.linalg.lstsq(jn, d, rcond=math.sqrt(_RTOL))[0]
    residual = d - jn @ delta
    return min(total, float(residual @ residual))
