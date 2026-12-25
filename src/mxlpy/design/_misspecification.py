# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Designs that detect / learn model misspecification (corrections) (#269).

`CorrectionDetection` scores an allocation by how well it would detect the
correction of an augmented model (`select.Adequacy.model(name)`) or learn its
weights or output. Design record: docs/design/misspecification-design.md.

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
learn_output
    I-optimality of the correction's output: the mean over its targets k of
    ½ log(V_k(0) / V_k(F)) in nats, V_k(F) the mean over the samples of the
    `region` experiments of the variance diag(C_k (F + P)⁻¹ C_kᵀ) of the
    target's term, C_k its total derivatives w.r.t. `wrt` there, P as in learn.

References
----------
- T-optimality: Atkinson & Fedorov (1975). The design of experiments for discriminating
  between two rival models. Biometrika 62(1). https://doi.org/10.1093/biomet/62.1.57
- Profiled nuisance parameters: Atkinson (1972). Planning experiments to detect
  inadequate regression models. Biometrika 59(2).
  https://doi.org/10.1093/biomet/59.2.275
- Prior on the terms of an assumed misfit: DuMouchel & Jones (1994). A simple Bayesian
  modification of D-optimal designs to reduce dependence on an assumed model.
  Technometrics 36(1). https://doi.org/10.1080/00401706.1994.10485399
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from scipy.linalg import solve_triangular

from mxlpy.design._candidate import Candidate, _require_fixed
from mxlpy.design._criteria import _RTOL, _check_local, _cholesky, _logdet, _total
from mxlpy.design._information import (
    _aligned,
    _hidden_state_blocks,
    _jacobian_rows,
    _SimulationFailedError,
)
from mxlpy.fit.losses import as_noise

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.types import Array

__all__ = ["CorrectionDetection"]

# Names shown in an error message
_SHOWN = 5

# Prior standard deviations of an output below this fraction of its largest
# value count as zero (numerical noise of the sensitivities)
_NO_SPREAD = 1e-6


def _names(names: Sequence[str]) -> str:
    return str(list(names[:_SHOWN])) + ("..." if len(names) > _SHOWN else "")


@dataclass(kw_only=True)
class CorrectionDetection:
    """Detectability of a correction, or the information gain about its weights or output.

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
        comparable with `Eig`); `"learn_output"`: I-optimality of the
        correction's output in the experiments of `region` (in nats).
        `"learn"` also rewards weight directions that hardly change the
        output there; prefer `"learn_output"` for networks with many weights
    region
        Experiments in which the output should become known (`"learn_output"`
        only, required): the block's terms (their contributions to the
        targets) along the trajectories of these candidates, at their times.
        Their observables, noise and costs aren't used. The output is that
        of the coupled model: at a steady state that pins it, it is known
        although the network isn't, so use transient experiments
    weight_prior_scale
        Standard deviation of the Gaussian prior of every weight (not for
        `"detect"`), as in `select.adequacy`. Its information I / scale² is added
        here: the design's `prior_information` must be that of the data
        without the weight prior (the correction penalty is left out).
        `"learn_output"` needs it to bound the nuisance names too, else a
        ridge (`batch` adds a vague one)

    Examples
    --------
    >>> design.CorrectionDetection(
    ...     weights=check.weights(check.best),
    ...     mode="learn_output",
    ...     region=[design.Candidate("S0=2", observables=["P"], times=t, y0={"S": 2})],
    ... )

    """

    weights: Sequence[str]
    mode: Literal["detect", "learn", "learn_output"] = "detect"
    region: Sequence[Candidate] | None = None
    weight_prior_scale: float = 0.1
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions", "jacobian"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the weights, the mode, the region and the prior scale."""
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
        if self.mode not in ("detect", "learn", "learn_output"):
            msg = f"mode must be 'detect', 'learn' or 'learn_output', not {self.mode!r}"
            raise ValueError(msg)
        self._check_region()
        if not (math.isfinite(self.weight_prior_scale) and self.weight_prior_scale > 0):
            msg = (
                "weight_prior_scale must be finite and positive, not "
                f"{self.weight_prior_scale}"
            )
            raise ValueError(msg)

    def _check_region(self) -> None:
        if self.mode != "learn_output":
            if self.region is not None:
                msg = f"region is only used by mode='learn_output', not {self.mode!r}"
                raise ValueError(msg)
            return
        if isinstance(self.region, Candidate):
            msg = "region must be a sequence of candidates, not one candidate"
            raise TypeError(msg)
        if not self.region:
            msg = (
                "mode='learn_output' needs region=: the experiments (candidates) in "
                "which the correction's output should become known"
            )
            raise ValueError(msg)
        self.region = list(self.region)
        for c in self.region:
            _require_fixed(c)

    def _bounded(self, info: CandidateInformation) -> bool:
        """Whether the prior information and the weight prior bound every `wrt` name."""
        _, weights, _ = _split(info, info._model_name(None), self.weights)  # noqa: SLF001
        prior = _with_weight_prior(info, weights, self.weight_prior_scale)
        return _mean_variances(prior, []) is not None

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Noncentrality λ (detect) or information gain (learn: weights, learn_output: output)."""
        _check_local(self, info)
        if self.mode == "learn_output":
            return _learn_output(
                info,
                allocation,
                self.weights,
                cast("Sequence[Candidate]", self.region),
                self.weight_prior_scale,
            )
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
    prior = _with_weight_prior(info, weights, scale)
    base = _schur_logdet(prior, weights, nuisance)
    if not math.isfinite(base):  # pragma: no cover - S_w(P) ⪰ I / scale²
        msg = "The prior information of the weights isn't positive definite"
        raise ValueError(msg)
    return 0.5 * (_schur_logdet(fim + prior, weights, nuisance) - base)


def _with_weight_prior(
    info: CandidateInformation, weights: list[int], scale: float
) -> Array:
    """Prior information (zero without one) plus I / scale² on the weights."""
    p = len(info.wrt)
    prior = np.zeros((p, p)) if info.prior is None else info.prior.to_numpy(dtype=float)
    prior = prior.copy()
    prior[weights, weights] += 1 / scale**2
    return prior


def _learn_output(
    info: CandidateInformation,
    allocation: Allocation,
    names: Sequence[str],
    region: Sequence[Candidate],
    scale: float,
) -> float:
    """Mean over the targets of ½ log(V_k(0) / V_k(F)), V_k the mean output variance.

    A target the prior already fixes in the region gains nothing.
    """
    model_name = info._model_name(None)  # noqa: SLF001
    blocks, weights, _ = _split(info, model_name, names)
    prior = _with_weight_prior(info, weights, scale)
    outputs = _output_jacobians(info, model_name, blocks, region)
    before = _mean_variances(prior, [c for c, _ in outputs])
    if before is None:
        msg = (
            "The prior information doesn't bound every nuisance name of wrt, so the "
            "correction's output has no finite prior variance: pass "
            "prior_information= (that of the data) or ridge="
        )
        raise ValueError(msg)
    open_ = [
        math.sqrt(v) > _NO_SPREAD * size
        for v, (_, size) in zip(before, outputs, strict=True)
    ]
    if not any(open_):
        msg = (
            "The correction's output doesn't depend on wrt in the region (e.g. at a "
            "steady state that pins it), so there is nothing to learn; use other "
            "(transient) region experiments"
        )
        raise ValueError(msg)
    after = _mean_variances(
        prior + info._fisher(allocation),  # noqa: SLF001
        [c for c, _ in outputs],
    )
    if after is None:
        return -math.inf
    gains = [
        0.5 * math.log(v0 / v) if o else 0.0
        for v0, v, o in zip(before, after, open_, strict=True)
    ]
    return sum(gains) / len(gains)


def _mean_variances(information: Array, jacobians: list[Array]) -> list[float] | None:
    """Mean of diag(C M⁻¹ Cᵀ) per Jacobian C, None if M isn't positive definite.

    M is scaled to a unit diagonal first: weights and mechanistic parameters
    differ by orders of magnitude in their information.
    """
    m = _total(information, None)
    d = np.diag(m)
    if not (d > 0).all():
        return None
    s = 1 / np.sqrt(d)
    if (chol := _cholesky(m * np.outer(s, s))) is None:
        return None
    return [
        float(np.square(solve_triangular(chol, (c * s).T, lower=True)).sum() / len(c))
        for c in jacobians
    ]


def _output_jacobians(
    info: CandidateInformation,
    model_name: str,
    blocks: tuple[str, ...],
    region: Sequence[Candidate],
) -> list[tuple[Array, float]]:
    """Per target of `blocks`: dΔ/d`wrt` of its term in the region, and max |Δ|.

    Rows are the samples of every region experiment, columns the model's
    `wrt` in the design's units, at the only parameter sample. Cached in the
    information.
    """
    row = info._row(model_name, 0)  # noqa: SLF001
    key = (model_name, row, blocks, tuple(id(c) for c in region))
    # Holding the region keeps its ids from being reused
    if (cached := info._outputs.get(key)) is not None:  # noqa: SLF001
        return cached[1]
    raw = _hidden_state_blocks(info._models[model_name])  # noqa: SLF001
    terms = [f"{b}_{t}" for b in blocks for t in raw[b].targets]
    wrt = info._wrt(model_name)  # noqa: SLF001
    values: list[Array] = []
    rows: list[Array] = []
    for c in region:
        try:
            pred, _, jac = _jacobian_rows(
                info._problems[model_name],  # noqa: SLF001
                info._models[model_name],  # noqa: SLF001
                info._samples[model_name].iloc[0],  # noqa: SLF001
                replace(c, observables=terms, noise=None, min_samples=1),
                wrt=wrt,
                noise=as_noise(1.0),
                variance_term=False,
                log=info.log_parameters,
            )
        except _SimulationFailedError as e:
            msg = f"The region experiment {c.name!r} can't be simulated: {e}"
            raise ValueError(msg) from e
        values.append(pred.to_numpy(dtype=float))
        rows.append(jac.reshape(len(pred), len(terms), len(wrt)))
    value, jacobian = np.concatenate(values), np.concatenate(rows)
    out = [
        (jacobian[:, k], float(np.abs(value[:, k]).max())) for k in range(len(terms))
    ]
    info._outputs[key] = (list(region), out)  # noqa: SLF001
    return out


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
