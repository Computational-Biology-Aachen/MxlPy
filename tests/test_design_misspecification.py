# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Designs that detect / learn a model correction (`design.CorrectionDetection`, #269)."""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Simulator, design, fns, identify, select
from mxlpy.design._information import Allocation

T = np.linspace(0.5, 6.0, 12)
SIGMA = 0.05
K = 0.7


def _decay() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": K})
        .add_variables({"x": 2.0})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


def _with_block(
    model: KineticModelBuilder,
    values: dict[str, float],
    **kwargs: Any,
) -> KineticModelBuilder:
    """The model with a block "aug" (n_hidden=0 unless given), weights set by name.

    Weights not in `values` are zero.
    """
    kwargs = {"n_hidden": 0, "targets": ["x"], "mechanism": "additive"} | kwargs
    out = model.add_hidden_states("aug", layers=(2,), seed=1, **kwargs)
    weights = dict.fromkeys(out.get_weight_names(), 0.0) | values
    return out.update_addressable(weights)


def _offset(b: float = -0.1, **kwargs: Any) -> KineticModelBuilder:
    """dx/dt = -k x + b (a Markovian correction the decay rate can't absorb).

    Linear output layer, zero hidden weights: the term is the output bias.
    """
    return _with_block(_decay(), {"aug_b1_0": b}, **kwargs)


def _rate_factor(b: float = 0.3) -> KineticModelBuilder:
    """v = k x (1 + b): a correction a refit of k absorbs exactly."""
    return _with_block(_decay(), {"aug_b1_0": b}, targets=["v"], mechanism="relative")


def _simulate(model: KineticModelBuilder) -> pd.Series:
    res = Simulator(model).simulate_time_course(T).get_result().unwrap_or_err()
    return cast(pd.Series, res.variables["x"].reindex(T))


def _signal(model: KineticModelBuilder) -> np.ndarray:
    """(corrected - uncorrected) / sigma at the samples of every candidate (early, late)."""
    d = (_simulate(model) - _simulate(_decay())).to_numpy() / SIGMA
    return np.concatenate([d[:3], d[-4:]])


def _candidates() -> list[design.Candidate]:
    return [
        design.Candidate(name="early", observables=["x"], times=T[:3], setup_cost=1.0),
        design.Candidate(name="late", observables=["x"], times=T[-4:], setup_cost=1.0),
    ]


def _info(
    model: KineticModelBuilder, wrt: list[str], **kwargs: Any
) -> design.CandidateInformation:
    pars = model.get_addressable_values()
    return design.information(
        model,
        {k: pars[k] for k in wrt},
        _candidates(),
        wrt=wrt,
        noise=SIGMA,
        variance_term=False,
        **kwargs,
    )


def _weights(model: KineticModelBuilder) -> list[str]:
    return model.get_weight_names()


###############################################################################
# Reference predictions
###############################################################################


@pytest.mark.parametrize(
    ("n_hidden", "activation"), [(0, None), (0, "tanh"), (1, None), (1, "softplus")]
)
def test_reference_is_the_model_without_the_correction(
    n_hidden: int, activation: Literal["tanh", "softplus"] | None
) -> None:
    model = _decay().add_hidden_states(
        "aug",
        n_hidden=n_hidden,
        targets=["x"],
        mechanism="relative",
        layers=(3,),
        output_activation=activation,
        init_scale=2.0,
        seed=3,
    )
    if n_hidden:
        # A hidden-state block: only the readout is zeroed, any output layer works
        model.update_addressable(dict.fromkeys(model.get_weight_names(), 0.4))
    info = _info(model, ["k", *_weights(model)])
    corrected = info.predictions(sample=0).loc["late", "x"].to_numpy()
    reference = info._reference_predictions("", 0, "late", ("aug",))
    base = _simulate(_decay()).to_numpy()[-4:]
    assert not np.allclose(corrected, base, rtol=1e-3)
    # Up to the solver tolerance (the hidden states change the step sizes)
    np.testing.assert_allclose(reference["x"].to_numpy(), base, rtol=1e-5)
    # Cached, and the model's weights are untouched
    assert info._reference_predictions("", 0, "late", ("aug",)) is reference
    assert model.get_weight_values() == info._models[""].get_weight_values()


@pytest.mark.parametrize("activation", ["softplus", "sigmoid"])
def test_reference_needs_a_vanishing_output_activation(activation: str) -> None:
    model = _offset(output_activation=activation)
    info = _info(model, _weights(model))
    with pytest.raises(ValueError, match="isn't zero at zero"):
        info._reference_predictions("", 0, "late", ("aug",))
    criterion = design.CorrectionDetection(weights=_weights(model))
    with pytest.raises(ValueError, match="isn't zero at zero"):
        criterion.score(info, Allocation.whole(info.candidates))


def test_reference_needs_a_preset_mechanism() -> None:
    model = _offset(mechanism=lambda base, term: base + term)
    info = _info(model, _weights(model))
    with pytest.raises(ValueError, match="custom mechanism"):
        info._reference_predictions("", 0, "late", ("aug",))


###############################################################################
# detect
###############################################################################


def test_detect_without_nuisance_is_the_weighted_squared_signal() -> None:
    model = _offset()
    info = _info(model, _weights(model))
    whole = Allocation.whole(info.candidates)
    lam = design.CorrectionDetection(weights=_weights(model)).score(info, whole)
    d = _signal(model)
    early = d[:3] @ d[:3]
    late = d[3:] @ d[3:]
    assert lam == pytest.approx(early + late, rel=1e-6)
    # Replicates count linearly; an empty allocation detects nothing
    late_only = Allocation(samples={"late": 3 * whole.samples["late"]}, cost=0.0)
    criterion = design.CorrectionDetection(weights=_weights(model))
    assert criterion.score(info, late_only) == pytest.approx(3 * late, rel=1e-6)
    assert criterion.score(info, Allocation(samples={}, cost=0.0)) == 0.0


def test_profiled_detect_is_the_projection_off_the_nuisance() -> None:
    model = _offset()
    weights = _weights(model)
    info = _info(model, ["k", *weights])
    whole = Allocation.whole(info.candidates)
    lam = design.CorrectionDetection(weights=weights).score(info, whole)
    d = _signal(model)
    j = info.jacobian()["k"].to_numpy()
    direct = d @ d - (j @ d) ** 2 / (j @ j)
    assert 0 < lam < d @ d
    assert lam == pytest.approx(direct, rel=1e-6)
    # Linear in replicates with a flat (profiled) nuisance
    doubled = Allocation(samples={k: 2 * v for k, v in whole.samples.items()}, cost=0.0)
    assert design.CorrectionDetection(weights=weights).score(
        info, doubled
    ) == pytest.approx(2 * lam, rel=1e-6)


def test_prior_on_the_nuisance_is_a_penalised_profile() -> None:
    model = _offset()
    weights = _weights(model)
    info = _info(model, ["k", *weights])
    names = info.wrt
    tau = 50.0
    info.prior = pd.DataFrame(np.diag([tau] + [0.0] * len(weights)), names, names)
    whole = Allocation.whole(info.candidates)
    lam = design.CorrectionDetection(weights=weights).score(info, whole)
    d = _signal(model)
    j = info.jacobian()["k"].to_numpy()
    # min_δ |d - jδ|² + τδ²
    assert lam == pytest.approx(d @ d - (j @ d) ** 2 / (tau + j @ j), rel=1e-6)
    info.prior = None
    assert design.CorrectionDetection(weights=weights).score(info, whole) < lam


def test_absorbed_correction_is_not_detected() -> None:
    # k x (1 + b) = (k + kb) x: only the linearisation's O(b²) residual is left
    model = _rate_factor(0.03)
    weights = _weights(model)
    whole = Allocation.whole(_candidates())
    conditional = design.CorrectionDetection(weights=weights).score(
        _info(model, weights), whole
    )
    profiled = design.CorrectionDetection(weights=weights).score(
        _info(model, ["k", *weights]), whole
    )
    assert conditional > 0.1
    assert profiled < 1e-3 * conditional


def test_detect_ranks_the_informative_candidate() -> None:
    # The offset b = -0.1 matters once x has decayed: late beats early
    model = _offset()
    weights = _weights(model)
    wrt = ["k", *weights]
    with warnings.catch_warnings():
        # No vague ridge: detect profiles the flat nuisance
        warnings.simplefilter("error", UserWarning)
        best = design.next_experiment(
            model,
            {k: model.get_addressable_values()[k] for k in wrt},
            _candidates(),
            criterion=design.CorrectionDetection(weights=weights),
            wrt=wrt,
            noise=SIGMA,
            select_samples=False,
        )
    assert best.best.name == "late"
    table = best.table
    assert table.loc["late", "score"] > table.loc["early", "score"]
    late = Allocation(samples={"late": best.allocation.samples["late"]}, cost=0.0)
    direct = design.CorrectionDetection(weights=weights).score(_info(model, wrt), late)
    assert table.loc["late", "score"] == pytest.approx(direct, rel=1e-10)


def test_expected_detect_over_weight_samples() -> None:
    model = _offset()
    weights = _weights(model)
    nominal = model.get_addressable_values()
    rng = np.random.default_rng(0)
    samples = pd.DataFrame(
        [
            {"k": K} | {w: nominal[w] + 0.02 * rng.standard_normal() for w in weights}
            for _ in range(4)
        ]
    )
    info = design.information(
        model, samples, _candidates(), wrt=["k", *weights], noise=SIGMA
    )
    whole = Allocation.whole(info.candidates)
    local = design.CorrectionDetection(weights=weights)
    with pytest.raises(ValueError, match="Expected"):
        local.score(info, whole)
    value = design.Expected(criterion=local).score(info, whole)
    assert math.isfinite(value)
    assert value > 0


###############################################################################
# learn
###############################################################################


def _schur_ds(f: np.ndarray, p: np.ndarray, w: list[int]) -> float:
    """½[log det S_w(F + P) - log det S_w(P)] from the inverse's weight block."""

    def logdet_s(m: np.ndarray) -> float:
        return -np.linalg.slogdet(np.linalg.inv(m)[np.ix_(w, w)])[1]

    return 0.5 * (logdet_s(f + p) - logdet_s(p))


def test_learn_profiles_the_nuisance() -> None:
    model = _offset()
    weights = _weights(model)
    info = _info(model, ["k", *weights])
    names = info.wrt
    info.prior = pd.DataFrame(np.diag([4.0] + [0.0] * len(weights)), names, names)
    whole = Allocation.whole(info.candidates)
    scale = 0.5
    value = design.CorrectionDetection(
        weights=weights, mode="learn", weight_prior_scale=scale
    ).score(info, whole)
    p = info.prior.to_numpy() + np.diag([0.0] + [1 / scale**2] * len(weights))
    f = info.fisher(whole).to_numpy()
    w = list(range(1, len(names)))
    assert value == pytest.approx(_schur_ds(f, p, w), rel=1e-8)
    # Not the joint D-optimality, nor the conditional one
    assert value != pytest.approx(design.DOptimal()(f, p), rel=1e-3)
    conditional = design.DOptimal()(f[np.ix_(w, w)], p[np.ix_(w, w)])
    assert value < conditional


def test_learn_without_nuisance_is_bayesian_d() -> None:
    model = _offset()
    weights = _weights(model)
    info = _info(model, weights)
    whole = Allocation.whole(info.candidates)
    value = design.CorrectionDetection(weights=weights, mode="learn").score(info, whole)
    p = np.eye(len(weights)) / 0.1**2
    assert value == pytest.approx(design.DOptimal()(info.fisher(whole).to_numpy(), p))
    # A singular (flat) nuisance block is profiled with the pseudo-inverse
    info = _info(model, ["k", *weights])
    zero = Allocation(samples={}, cost=0.0)
    learn = design.CorrectionDetection(weights=weights, mode="learn")
    assert learn.score(info, zero) == pytest.approx(0.0, abs=1e-12)
    assert learn.score(info, whole) > 0


###############################################################################
# learn_output
###############################################################################


def _network(**kwargs: Any) -> KineticModelBuilder:
    """A correction of dx/dt by a network whose weights are all non-zero."""
    values = {
        "aug_b0_0": 0.3,
        "aug_w0_0_0": -0.8,
        "aug_b0_1": -0.6,
        "aug_w0_1_0": 1.1,
        "aug_b1_0": -0.05,
        "aug_w1_0_0": 0.1,
        "aug_w1_0_1": -0.08,
    }
    return _with_block(_decay(), values, **kwargs)


def _region(x0: float = 1.5, **kwargs: Any) -> design.Candidate:
    return design.Candidate(
        name="region", observables=["x"], times=T[::3], y0={"x": x0}, **kwargs
    )


def _output(model: KineticModelBuilder, x0: float) -> np.ndarray:
    res = (
        Simulator(model)
        .update_variables({"x": x0})
        .simulate_time_course(T[::3])
        .get_result()
        .unwrap_or_err()
    )
    return res.get_args(include_terms=True)["aug_x"].loc[T[::3]].to_numpy()


def _with_nuisance_prior(
    model: KineticModelBuilder, tau: float = 4.0
) -> design.CandidateInformation:
    info = _info(model, ["k", *_weights(model)])
    p = np.zeros((len(info.wrt), len(info.wrt)))
    p[0, 0] = tau
    info.prior = pd.DataFrame(p, info.wrt, info.wrt)
    return info


@pytest.mark.parametrize("mechanism", ["additive", "relative"])
def test_learn_output_is_the_output_variance_ratio(
    mechanism: Literal["additive", "relative"],
) -> None:
    model = _network(mechanism=mechanism)
    weights = _weights(model)
    info = _with_nuisance_prior(model)
    region = _region()
    scale = 0.5
    # Central differences of the term, k in log10 units
    pars = model.get_addressable_values()
    columns = []
    for name in info.wrt:
        h = 1e-3
        sides = []
        for sign in (1, -1):
            moved = pars[name] * 10 ** (sign * h) if name == "k" else None
            value = pars[name] + sign * h if moved is None else moved
            changed = _network(mechanism=mechanism).update_addressable({name: value})
            sides.append(_output(changed, 1.5))
        columns.append((sides[0] - sides[1]) / (2 * h))
    c = np.stack(columns, axis=1)
    p = cast(pd.DataFrame, info.prior).to_numpy() + np.diag(
        [0.0] + [1 / scale**2] * len(weights)
    )
    whole = Allocation.whole(info.candidates)
    f = info.fisher(whole).to_numpy()

    def variance(m: np.ndarray) -> float:
        return float(np.mean(np.diag(c @ np.linalg.inv(m) @ c.T)))

    value = design.CorrectionDetection(
        weights=weights, mode="learn_output", region=[region], weight_prior_scale=scale
    ).score(info, whole)
    assert value > 0
    assert value == pytest.approx(
        0.5 * math.log(variance(p) / variance(p + f)), rel=1e-3
    )


def test_learn_output_agrees_with_v_optimality_of_the_term() -> None:
    model = _network()
    info = _with_nuisance_prior(model)
    whole = Allocation.whole(info.candidates)
    # Two region experiments are pooled; their min_samples doesn't matter
    criterion = design.CorrectionDetection(
        weights=_weights(model),
        mode="learn_output",
        region=[_region(min_samples=4), _region(0.6)],
    )
    value = criterion.score(info, whole)
    prior = cast(pd.DataFrame, info.prior).copy()
    for w in _weights(model):
        prior.loc[w, w] += 1 / 0.1**2
    info.prior = prior
    a = design.AOptimal(
        target=[
            identify.Prediction("aug_x", float(t), y0={"x": x0})
            for x0 in (1.5, 0.6)
            for t in T[::3]
        ]
    )
    nothing = Allocation(samples={}, cost=0.0)
    direct = 0.5 * math.log(a.score(info, nothing) / a.score(info, whole))
    assert value == pytest.approx(direct, rel=1e-5)


def test_learn_output_grows_with_the_data() -> None:
    model = _network()
    info = _with_nuisance_prior(model)
    whole = Allocation.whole(info.candidates)
    criterion = design.CorrectionDetection(
        weights=_weights(model), mode="learn_output", region=[_region()]
    )
    late = Allocation(samples={"late": whole.samples["late"]}, cost=0.0)
    double = Allocation(samples={k: 2 * v for k, v in whole.samples.items()}, cost=0.0)
    nothing = criterion.score(info, Allocation(samples={}, cost=0.0))
    assert nothing == pytest.approx(0.0, abs=1e-12)
    assert (
        0
        < criterion.score(info, late)
        < criterion.score(info, whole)
        < criterion.score(info, double)
    )


def test_learn_output_averages_the_targets() -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"k": K, "off": 0.0})
        .add_variables({"x": 2.0, "y": 2.0})
        .add_reaction(
            "vx", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
        )
        .add_reaction(
            "vy", fns.mass_action_1s, args=["y", "k"], stoichiometry={"y": -1}
        )
    )
    # cz corrects y too, but is switched off: its output is known
    for name, x, scale in (("cx", "x", None), ("cy", "y", None), ("cz", "y", "off")):
        model = model.add_hidden_states(
            name,
            n_hidden=0,
            targets=[x],
            inputs=[x],
            mechanism="additive",
            layers=(2,),
            scale=scale,
            seed=2,
        )
    weights = model.get_weight_names()
    pars = model.get_addressable_values()
    candidates = [design.Candidate(name="x", observables=["x"], times=T)]
    info = design.information(
        model, {w: pars[w] for w in weights}, candidates, wrt=weights, noise=SIGMA
    )
    whole = Allocation.whole(candidates)

    def score(*blocks: str) -> float:
        chosen = [w for w in weights if w.split("_")[0] in blocks]
        # The other weights are nuisance names: the same prior for all of them
        info.prior = pd.DataFrame(
            np.diag([0.0 if w in chosen else 100.0 for w in weights]), weights, weights
        )
        return design.CorrectionDetection(
            weights=chosen, mode="learn_output", region=[_region()]
        ).score(info, whole)

    only_x = score("cx")
    assert only_x > 0.1
    # x carries no information about the correction of y
    assert score("cy") == pytest.approx(0.0, abs=1e-6)
    assert score("cx", "cy") == pytest.approx(only_x / 2, rel=1e-6)
    assert score("cx", "cy", "cz") == pytest.approx(only_x / 3, rel=1e-6)
    with pytest.raises(ValueError, match="nothing to learn"):
        score("cz")


def test_learn_output_ranks_by_the_region() -> None:
    model = _network()
    weights = _weights(model)
    pars = model.get_addressable_values()
    candidates = [
        design.Candidate(name=f"x0={x0}", observables=["x"], times=T, y0={"x": x0})
        for x0 in (0.3, 4.0)
    ]
    info = design.information(
        model, {w: pars[w] for w in weights}, candidates, wrt=weights, noise=SIGMA
    )

    def best(x0: float) -> str:
        criterion = design.CorrectionDetection(
            weights=weights, mode="learn_output", region=[_region(x0)]
        )
        return max(
            candidates, key=lambda c: criterion.score(info, Allocation.whole([c]))
        ).name

    assert best(0.3) == "x0=0.3"
    assert best(4.0) == "x0=4.0"


def test_optimise_simulates_the_region_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from mxlpy.design import _misspecification  # noqa: PLC0415

    calls = []
    original = _misspecification._jacobian_rows  # pyright: ignore[reportPrivateImportUsage]

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(_misspecification, "_jacobian_rows", counted)
    model = _network()
    weights = _weights(model)
    pars = model.get_addressable_values()
    template = design.Candidate(
        name="free", observables=["x"], times=T, y0={"x": design.Free(1.0, (0.3, 4.0))}
    )
    best = design.optimise(
        model,
        {w: pars[w] for w in weights},
        template,
        criterion=design.CorrectionDetection(
            weights=weights, mode="learn_output", region=[_region(4.0)]
        ),
        wrt=weights,
        noise=SIGMA,
        n_starts=2,
        n_steps=5,
    )
    assert len(calls) == 1
    assert cast(Any, best.best.y0)["x"] > 1.0


def test_learn_output_of_a_hidden_state_block() -> None:
    model = _decay().add_hidden_states(
        "aug", n_hidden=1, targets=["x"], mechanism="relative", layers=(2,), seed=3
    )
    model.update_addressable(dict.fromkeys(model.get_weight_names(), 0.4))
    weights = _weights(model)
    criterion = design.CorrectionDetection(
        weights=weights, mode="learn_output", region=[_region()]
    )
    info = _with_nuisance_prior(model)
    assert criterion.score(info, Allocation.whole(info.candidates)) > 0
    # Over weight samples through Expected: the mean of the local scores
    values = pd.Series(model.get_addressable_values())[["k", *weights]]
    samples = pd.DataFrame([values, values * 1.1])
    several = design.information(
        model, samples, _candidates(), wrt=["k", *weights], noise=SIGMA
    )
    several.prior = info.prior
    whole = Allocation.whole(several.candidates)
    single = []
    for _, row in samples.iterrows():
        one = design.information(
            model, row.to_dict(), _candidates(), wrt=["k", *weights], noise=SIGMA
        )
        one.prior = info.prior
        single.append(criterion.score(one, whole))
    assert single[0] != pytest.approx(single[1], rel=1e-3)
    assert design.Expected(criterion=criterion).score(several, whole) == pytest.approx(
        np.mean(single), rel=1e-6
    )


def _next(model: KineticModelBuilder, wrt: list[str], **kwargs: Any) -> design.Design:
    pars = model.get_addressable_values()
    return design.next_experiment(
        model,
        {k: pars[k] for k in wrt},
        kwargs.pop("candidates", _candidates()),
        criterion=design.CorrectionDetection(
            weights=_weights(model), mode="learn_output", region=[_region()]
        ),
        wrt=wrt,
        noise=SIGMA,
        select_samples=False,
        **kwargs,
    )


def test_learn_output_ridge_bounds_only_the_nuisance() -> None:
    model = _network()
    weights = _weights(model)
    wrt = ["k", *weights]
    with pytest.warns(UserWarning, match=r"doesn't bound \['k'\]"):
        ridged = _next(model, wrt)
    assert ridged.ridge > 0
    scores = cast(pd.Series, ridged.table["score"]).to_numpy(dtype=float)
    assert np.isfinite(scores).all()
    assert (scores > 0).all()
    # Scheduled data that identify k don't replace its prior
    early, late = _candidates()
    with pytest.warns(UserWarning, match=r"doesn't bound \['k'\]"):
        _next(model, wrt, candidates=[late], scheduled=[early])
    with warnings.catch_warnings():
        # The weight prior is enough for the weights, prior information for k
        warnings.simplefilter("error", UserWarning)
        assert _next(model, weights).ridge == 0
        known = pd.DataFrame([[4.0]], ["k"], ["k"])
        given = _next(model, wrt, prior_information=known)
    assert given.ridge == 0


def test_learn_output_validation() -> None:
    model = _network()
    weights = _weights(model)
    region = [_region()]

    def criterion(region: Any, mode: Any = "learn_output") -> Any:
        return design.CorrectionDetection(weights=weights, mode=mode, region=region)

    for missing in (None, []):
        with pytest.raises(ValueError, match="needs region="):
            criterion(missing)
    with pytest.raises(TypeError, match="not one candidate"):
        criterion(region[0])
    with pytest.raises(ValueError, match="only used by mode='learn_output'"):
        criterion(region, "learn")
    free = design.Candidate(
        name="free", observables=["x"], times=T, y0={"x": design.Free(1.0, (1.0, 2.0))}
    )
    with pytest.raises(ValueError, match="Free design variables"):
        criterion([free])
    # A flat nuisance name gives the output no finite prior variance
    info = _info(model, ["k", *weights])
    whole = Allocation.whole(info.candidates)
    with pytest.raises(ValueError, match="no finite prior variance"):
        criterion(region).score(info, whole)
    with pytest.raises(ValueError, match="region experiment 'region' can't be"):
        criterion([_region(math.nan)]).score(_with_nuisance_prior(model), whole)
    # scale = 0 switches the correction off: nothing to learn
    off = _with_block(_decay().add_parameters({"s": 0.0}), {"aug_b1_0": 0.1}, scale="s")
    with pytest.raises(ValueError, match="nothing to learn"):
        design.CorrectionDetection(
            weights=_weights(off), mode="learn_output", region=region
        ).score(_info(off, _weights(off)), whole)


###############################################################################
# Units and validation
###############################################################################


def test_weights_stay_linear_under_log_transform() -> None:
    model = _with_block(_decay(), {"aug_b1_0": 0.2, "aug_w1_0_0": -0.3})
    weights = _weights(model)
    info = _info(model, ["k", *weights])
    assert info.log_parameters == {"k"}
    linear = _info(model, ["k", *weights], transform="linear")
    assert linear.log_parameters == set()
    j_log = info.jacobian()
    j_lin = linear.jacobian()
    np.testing.assert_allclose(j_log[weights].to_numpy(), j_lin[weights].to_numpy())
    np.testing.assert_allclose(
        j_log["k"].to_numpy(), j_lin["k"].to_numpy() * K * math.log(10)
    )
    with pytest.raises(ValueError, match="can't be log-transformed"):
        _info(model, ["k", *weights], transform={"k": "log", "aug_b1_0": "log"})
    # identify.fisher_information agrees, so its matrix is a valid prior_information
    data = _simulate(model).to_frame()
    pars = {k: model.get_addressable_values()[k] for k in ["k", *weights]}
    fim = identify.fisher_information(model, data, pars, noise=SIGMA, transform="log")
    assert fim.log_parameters == {"k"}
    with pytest.raises(ValueError, match="can't be log-transformed"):
        identify.fisher_information(
            model, data, pars, noise=SIGMA, transform={"aug_b1_0": "log"}
        )


def test_validation() -> None:
    model = _offset()
    weights = _weights(model)
    with pytest.raises(ValueError, match="No weights"):
        design.CorrectionDetection(weights=[])
    with pytest.raises(ValueError, match="twice"):
        design.CorrectionDetection(weights=[weights[0], weights[0]])
    with pytest.raises(TypeError, match="one string"):
        design.CorrectionDetection(weights=weights[0])
    with pytest.raises(ValueError, match="mode"):
        design.CorrectionDetection(weights=weights, mode="other")  # type: ignore[arg-type]
    for scale in (0.0, -1.0, math.inf):
        with pytest.raises(ValueError, match="weight_prior_scale"):
            design.CorrectionDetection(weights=weights, weight_prior_scale=scale)
    whole = Allocation.whole(_candidates())
    info = _info(model, ["k", *weights])
    with pytest.raises(ValueError, match="aren't weights of a hidden-state block"):
        design.CorrectionDetection(weights=["k"]).score(info, whole)
    partial = _info(model, ["k", *weights[:2]])
    with pytest.raises(ValueError, match="wrt lacks the weights"):
        design.CorrectionDetection(weights=weights).score(partial, whole)
    with pytest.raises(ValueError, match="aren't weights of a hidden-state block"):
        design.CorrectionDetection(weights=weights).score(_info(_decay(), ["k"]), whole)


###############################################################################
# Adequacy -> detection design -> discrimination of the proposals
###############################################################################


def _conditions() -> dict[str, Any]:
    from mxlpy import fit  # noqa: PLC0415

    truth = (
        KineticModelBuilder()
        .add_parameters({"k": 1.0, "kd": 0.3})
        .add_variables({"S": 1.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "P": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["P", "kd"], stoichiometry={"P": -1}
        )
    )
    times = np.linspace(0, 8, 13)
    out = {}
    for i, s0 in enumerate((0.8, 1.0, 1.2)):
        m = truth.update_variable("S", s0)
        res = Simulator(m).simulate_time_course(times).get_result().unwrap_or_err()
        df = res.variables.loc[:, ["S", "P"]]
        rng = np.random.default_rng(i)
        out[f"S0={s0}"] = fit.Condition(
            df + 0.01 * rng.standard_normal(df.shape), y0={"S": s0}
        )
    return out


@pytest.mark.timeout(900)
def test_adequacy_to_detection_to_discrimination() -> None:
    from mxlpy.select import _adequacy  # noqa: PLC0415

    model = (
        KineticModelBuilder()
        .add_parameters({"k": 1.0})
        .add_variables({"S": 1.0, "P": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k"], stoichiometry={"S": -1, "P": 1}
        )
    )
    # The adequacy result without its CV / bootstrap / profiles (as test_proposals)
    corrections = select.CorrectionLibrary(additive=["P"])
    noisy, sources = _adequacy._with_noise(_conditions(), 0.01)
    settings = _adequacy._Settings(bounds=None, prior=None)
    base_pars, base_loss = _adequacy._fit_base(model, noisy, {"k": 1.0}, settings)
    augmented = _adequacy._augmented_model(model, "additive P", corrections, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fitted = _adequacy._augment(augmented, noisy, base_pars, settings)
    check = select.Adequacy(
        triggered=pd.Series(dtype=bool),
        table=pd.DataFrame({"nll": {"base": base_loss, "additive P": fitted.loss}}),
        best="additive P",
        noise=pd.Series({"S": 0.01, "P": 0.01}),
        noise_source=sources,
        _fits={"additive P": fitted},
        _models={"additive P": augmented},
        _base=(model, base_pars),
        _data=noisy,
        _base_loss=base_loss,
    )
    candidates = [
        design.Candidate(
            name=f"S0={s0}",
            observables=["P"],
            times=np.linspace(1, 12, 6),
            y0={"S": s0},
        )
        for s0 in (0.5, 2.0, 4.0)
    ]
    corrected, weights_fit = check.model(check.best)
    weights = check.weights(check.best)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detect = design.next_experiment(
            corrected,
            weights_fit,
            candidates,
            criterion=design.CorrectionDetection(weights=weights),
            wrt=["k", *weights],
            noise=0.01,
        )
    scores = detect.table["score"]
    assert (scores.loc[[c.name for c in candidates]] > 0).all()
    # The degradation of P shows most at high P: the largest S0
    assert detect.best.name == "S0=4.0"
    proposals = select.propose_mechanisms(check, correction=check.best)
    rivals = proposals.rivals()
    assert "base" in rivals
    assert not any(k.startswith("corrected") for k in rivals)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        separate = design.discriminate(rivals, candidates, scheduled=detect)
    assert separate.best.name in {c.name for c in candidates}
