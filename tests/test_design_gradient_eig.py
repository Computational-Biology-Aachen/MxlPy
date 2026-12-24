# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""PCE bound, its design gradient, and the deep adaptive design policy (#271)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, design, distributions, fit, fns
from mxlpy.design import _gradient_eig as ge
from mxlpy.design._candidate import _times
from mxlpy.design._continuous import _blocks, _start_values, _values, _with_values

SIGMA = 0.2
PRIOR_MEAN = 1.0
PRIOR_SD = 0.3


def _rate(k: float) -> float:
    return k


def _linear() -> KineticModelBuilder:
    """x(t) = x0 + k t: linear in k."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": PRIOR_MEAN})
        .add_variables({"x": 0.0})
        .add_reaction("v", _rate, args=["k"], stoichiometry={"x": 1})
    )


def _decay() -> KineticModelBuilder:
    """x(t) = x0 exp(-k t)."""
    return (
        KineticModelBuilder()
        .add_parameters({"k": 0.7})
        .add_variables({"x": 2.0})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


def _cloud(n: int, seed: int = 0, mean: float = PRIOR_MEAN) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"k": mean + PRIOR_SD * rng.standard_normal(n)})


def _info(
    model: KineticModelBuilder,
    samples: pd.DataFrame,
    candidates: list[design.Candidate],
    **kwargs: Any,
) -> design.CandidateInformation:
    kwargs.setdefault("noise", SIGMA)
    return design.information(model, samples, candidates, transform="linear", **kwargs)


def _score(
    criterion: design.Pce,
    model: KineticModelBuilder,
    samples: pd.DataFrame,
    c: design.Candidate,
    **kwargs: Any,
) -> tuple[float, float]:
    info = _info(model, samples, [c], **kwargs)
    return criterion.score_se(info, design.Allocation.whole([c]))


###############################################################################
# Pce
###############################################################################


def test_pce_matches_linear_gaussian() -> None:
    samples = _cloud(2000)
    var = float(np.var(samples["k"].to_numpy()))
    for t in (0.5, 1.0):
        c = design.Candidate(name="c", observables=["x"], times=[t])
        value, se = _score(
            design.Pce(n_outer=2000, n_contrastive=1023, seed=1), _linear(), samples, c
        )
        exact = 0.5 * math.log1p(var * t * t / SIGMA**2)
        assert exact < math.log(1024) / 4
        assert abs(value - exact) < 3 * se + 0.02 * exact, (t, value, exact, se)


def test_pce_is_capped_and_grows_with_contrastive_samples() -> None:
    samples = _cloud(2000)
    c = design.Candidate(name="c", observables=["x"], times=[3.0])
    small, _ = _score(
        design.Pce(n_outer=500, n_contrastive=3, seed=2), _linear(), samples, c
    )
    large, _ = _score(
        design.Pce(n_outer=500, n_contrastive=255, seed=2), _linear(), samples, c
    )
    assert small <= math.log(4)
    assert small < large


def test_pce_ranks_like_eig_on_a_decay_model() -> None:
    samples = _cloud(400, mean=0.7)
    early = design.Candidate(name="early", observables=["x"], times=[0.05])
    mid = design.Candidate(name="mid", observables=["x"], times=[1.5])
    info = _info(_decay(), samples, [early, mid])
    pce = design.Pce(n_outer=400, n_contrastive=63, seed=3)
    eig = design.Eig(n_outer=400, seed=3)
    scores = {}
    for c in (early, mid):
        a = design.Allocation.whole([c])
        scores[c.name] = (pce.score(info, a), eig.score(info, a))
        assert scores[c.name][0] <= math.log(64)
    assert (scores["mid"][0] > scores["early"][0]) == (
        scores["mid"][1] > scores["early"][1]
    )


def test_pce_checks_and_seed() -> None:
    with pytest.raises(ValueError, match="n_contrastive"):
        design.Pce(n_contrastive=0)
    with pytest.raises(ValueError, match="n_outer"):
        design.Pce(n_outer=1)
    assert design.Pce().seed is not None
    c = design.Candidate(name="c", observables=["x"], times=[1.0])
    point = pd.DataFrame({"k": [1.0, 1.0]})
    with pytest.raises(ValueError, match="single parameter vector"):
        _score(design.Pce(seed=1), _linear(), point, c)


def test_pce_saturation_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = _cloud(2000)
    c = design.Candidate(name="c", observables=["x"], times=[1.0])
    info = _info(_linear(), samples, [c])
    a = design.Allocation.whole([c])
    criterion = design.Pce(n_outer=300, n_contrastive=15, seed=4)
    value = criterion.score(info, a)
    cap = math.log(16)
    monkeypatch.setattr(ge, "_CAP_MARGIN", cap - value - 1e-6)
    assert not criterion._saturated(info, a)
    monkeypatch.setattr(ge, "_CAP_MARGIN", cap - value + 1e-6)
    assert criterion._saturated(info, a)


def test_pce_in_batch_table() -> None:
    samples = _cloud(300)
    candidates = [
        design.Candidate(name=f"t{t}", observables=["x"], times=[t]) for t in (0.5, 2.0)
    ]
    d = design.batch(
        _linear(),
        samples,
        candidates,
        k=1,
        criterion=design.Pce(n_outer=200, n_contrastive=31, seed=5),
        noise=SIGMA,
        transform="linear",
    )
    assert {"se", "tied", "saturated"} <= set(d.table.columns)
    assert d.best.name == "t2.0"


###############################################################################
# Pce gradient
###############################################################################


def _template(**kwargs: Any) -> design.Candidate:
    return design.Candidate(
        name="tpl",
        observables=["x"],
        times=design.Free([0.5, 1.5], bounds=(0.0, 5.0)),
        y0={"x": design.Free(2.0, bounds=(0.5, 4.0))},
        min_spacing=0.1,
        **kwargs,
    )


def _natural_fd(
    criterion: design.Pce,
    samples: pd.DataFrame,
    template: design.Candidate,
    values: np.ndarray,
    *,
    noise: fit.Noise,
    rel: float = 1e-4,
) -> np.ndarray:
    out = np.zeros(len(values))
    for i in range(len(values)):
        h = rel * max(abs(values[i]), 1.0)
        f = []
        for sign in (1, -1):
            v = values.copy()
            v[i] += sign * h
            c = _with_values(template, v)
            f.append(_score(criterion, _decay(), samples, c, noise=noise)[0])
        out[i] = (f[0] - f[1]) / (2 * h)
    return out


def test_pce_gradient_matches_finite_differences() -> None:
    samples = _cloud(60, mean=0.7)
    noise = fit.Noise(absolute=0.05, relative=0.1)
    template = _template()
    values = _start_values(template)
    criterion = design.Pce(n_outer=50, n_contrastive=15, seed=6)
    fixed = _with_values(template, values)
    info = _info(_decay(), samples, [fixed], noise=noise)
    g = ge._pce_gradient(info, fixed, criterion, _blocks(template))
    assert g is not None
    fd = _natural_fd(criterion, samples, template, values, noise=noise)
    assert np.max(np.abs(g - fd)) / np.max(np.abs(fd)) < 1e-3, (g, fd)


def test_pce_gradient_censored_is_finite_with_fd_sign() -> None:
    samples = _cloud(60, mean=0.7)
    # late times of a decay fall below the limit for some samples
    noise = fit.Noise(absolute=0.05, relative=0.1, lower_limit=0.5)
    template = _template()
    values = np.array([0.5, 2.5, 2.0])
    criterion = design.Pce(n_outer=50, n_contrastive=15, seed=7)
    fixed = _with_values(template, values)
    info = _info(_decay(), samples, [fixed], noise=noise)
    g = ge._pce_gradient(info, fixed, criterion, _blocks(template))
    assert g is not None
    assert np.isfinite(g).all()
    fd = _natural_fd(criterion, samples, template, values, noise=noise)
    big = np.abs(fd) > 0.1 * np.max(np.abs(fd))
    assert (np.sign(g[big]) == np.sign(fd[big])).all(), (g, fd)


def _inflow() -> KineticModelBuilder:
    """dx/dt = kin + kl - k x, kin / kl set by protocols / scenarios."""
    return (
        _decay()
        .add_parameters({"kin": 0.2, "kl": 0.0})
        .add_reaction("vin", _rate, args=["kin"], stoichiometry={"x": 1})
        .add_reaction("vl", _rate, args=["kl"], stoichiometry={"x": 1})
    )


def _tree_candidate(kind: str) -> design.Candidate:
    from mxlpy import analysis  # noqa: PLC0415

    if kind == "protocol":
        return _template(
            protocol=pd.DataFrame(
                {"kin": [0.8, 0.1]},
                index=pd.Index(pd.to_timedelta([1.0, 5.0], unit="s"), name="Time"),
            )
        )
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "dark": {"pre": [{"kind": "steadyState"}]},
                        "lit": {
                            "from": "dark",
                            "parameters": {"kl": 0.6},
                            "simulate": {"kind": "timeCourse", "tEval": [0.0, 5.0]},
                        },
                    },
                }
            ],
        }
    )
    # the free inflow moves the steady-state prefix too (x = kin / k)
    return design.Candidate(
        name="tpl",
        observables=["x"],
        times=design.Free([0.5, 1.5], bounds=(0.0, 5.0)),
        parameters={"kin": design.Free(0.4, bounds=(0.1, 1.0))},
        min_spacing=0.1,
        scenario=a.scenarios["lit"],
    )


@pytest.mark.parametrize("kind", ["protocol", "scenario"])
def test_pce_gradient_of_tree_candidates_matches_finite_differences(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protocol / scenario candidates take their pullbacks through the op tree."""
    calls: list[str] = []
    original = ge._tree_pullback

    def spy(*args: Any) -> Any:
        calls.append(kind)
        return original(*args)

    monkeypatch.setattr(ge, "_tree_pullback", spy)
    samples = _cloud(30, mean=0.7)
    noise = fit.Noise(absolute=0.05, relative=0.1)
    template = _tree_candidate(kind)
    values = _start_values(template)
    criterion = design.Pce(n_outer=30, n_contrastive=11, seed=6)
    fixed = _with_values(template, values)
    info = _info(_inflow(), samples, [fixed], noise=noise)
    g = ge._pce_gradient(info, fixed, criterion, _blocks(template))
    assert g is not None
    assert calls
    out = np.zeros(len(values))
    for i in range(len(values)):
        h = 1e-4 * max(abs(values[i]), 1.0)
        f = []
        for sign in (1, -1):
            v = values.copy()
            v[i] += sign * h
            c = _with_values(template, v)
            f.append(_score(criterion, _inflow(), samples, c, noise=noise)[0])
        out[i] = (f[0] - f[1]) / (2 * h)
    # max |g - fd| / max |fd|
    assert np.max(np.abs(g - out)) / np.max(np.abs(out)) < 1e-3, (g, out)


def test_pce_gradient_of_free_protocol_cells_matches_finite_differences() -> None:
    """Free levels are differentiated through stand-in parameters (#288 Phase 3a)."""
    samples = _cloud(30, mean=0.7)
    noise = fit.Noise(absolute=0.05, relative=0.1)
    template = design.Candidate(
        name="tpl",
        observables=["x"],
        times=[0.5, 1.5, 3.0, 4.5],
        protocol=pd.DataFrame(
            {"kin": [design.Free(0.8, bounds=(0.1, 2.0)), 0.1]},
            index=pd.Index(pd.to_timedelta([1.0, 5.0], unit="s"), name="Time"),
        ),
    )
    values = _start_values(template)
    criterion = design.Pce(n_outer=30, n_contrastive=11, seed=6)
    fixed = _with_values(template, values)
    info = _info(_inflow(), samples, [fixed], noise=noise)
    blocks = _blocks(template)
    assert [b.path for b in blocks] == ["protocol.kin[0]"]
    g = ge._pce_gradient(info, fixed, criterion, blocks)
    assert g is not None
    # FD steps of 1e-4 hit the solver's noise (2e-3 relative), 1e-5 converge
    h = 1e-5 * max(abs(values[0]), 1.0)
    f = [
        _score(
            criterion,
            _inflow(),
            samples,
            _with_values(template, values + d),
            noise=noise,
        )[0]
        for d in (h, -h)
    ]
    fd = (f[0] - f[1]) / (2 * h)
    # |g - fd| / |fd|
    assert abs(g[0] - fd) / abs(fd) < 1e-4, (g, fd)


def test_pce_gradient_of_a_free_step_duration_matches_finite_differences() -> None:
    """A Free in the index frees a step's duration (#288 Phase 3b)."""
    samples = _cloud(30, mean=0.7)
    noise = fit.Noise(absolute=0.05, relative=0.1)
    template = design.Candidate(
        name="tpl",
        observables=["x"],
        times=[0.5, 1.5, 3.0, 4.5],
        protocol=pd.DataFrame(
            {"kin": [0.8, 0.1]},
            # durations: the first free, the second 4 s
            index=pd.Index([design.Free(1.2, bounds=(0.2, 2.5)), 4.0], name="Time"),
        ),
    )
    values = _start_values(template)
    fixed = _with_values(template, values)
    ends = fixed.protocol.index.total_seconds().to_numpy()  # type: ignore[union-attr]
    np.testing.assert_allclose(ends, [1.2, 5.2])
    criterion = design.Pce(n_outer=30, n_contrastive=11, seed=6)
    info = _info(_inflow(), samples, [fixed], noise=noise)
    blocks = _blocks(template)
    assert [b.path for b in blocks] == ["durations.0"]
    g = ge._pce_gradient(info, fixed, criterion, blocks)
    assert g is not None
    h = 1e-5 * max(abs(values[0]), 1.0)
    f = [
        _score(
            criterion,
            _inflow(),
            samples,
            _with_values(template, values + d),
            noise=noise,
        )[0]
        for d in (h, -h)
    ]
    fd = (f[0] - f[1]) / (2 * h)
    # |g - fd| / |fd|
    assert abs(g[0] - fd) / abs(fd) < 1e-4, (g, fd)


def _natural_gradient_error(
    model: KineticModelBuilder,
    samples: pd.DataFrame,
    template: design.Candidate,
    values: np.ndarray,
) -> float:
    """Max |g - fd| / max |fd| of `_pce_gradient` (FD into the box at its ends)."""
    noise = fit.Noise(absolute=0.05, relative=0.1)
    criterion = design.Pce(n_outer=30, n_contrastive=11, seed=6)
    fixed = _with_values(template, values)
    info = _info(model, samples, [fixed], noise=noise)
    g = ge._pce_gradient(info, fixed, criterion, _blocks(template))
    assert g is not None

    def at(i: int, d: float) -> float:
        v = values.copy()
        v[i] += d
        c = _with_values(template, v)
        return _score(criterion, model, samples, c, noise=noise)[0]

    upper = [u for b in _blocks(template) for u in [b.free.bounds[1]] * b.size]
    fd = np.zeros(len(values))
    for i in range(len(values)):
        h = 1e-4 * max(abs(values[i]), 1.0)
        if values[i] + h > upper[i]:
            fd[i] = (3 * at(i, 0.0) - 4 * at(i, -h) + at(i, -2 * h)) / (2 * h)
        else:
            fd[i] = (at(i, h) - at(i, -h)) / (2 * h)
    return float(np.max(np.abs(g - fd)) / np.max(np.abs(fd)))


def test_pce_gradient_with_local_parameters_matches_finite_differences() -> None:
    samples = _cloud(30, mean=0.7).assign(k_mut=lambda d: 0.5 * d["k"] ** 2 + 0.2)
    template = _template(local={"k": "k_mut"})
    values = _start_values(template)
    assert _natural_gradient_error(_decay(), samples, template, values) < 1e-3


def test_pce_gradient_at_a_protocols_end_matches_finite_differences() -> None:
    """A time on the protocol's end has no simulation after it to difference with."""
    template = _tree_candidate("protocol")
    values = np.array([0.5, 5.0, 2.0])
    error = _natural_gradient_error(_inflow(), _cloud(30, mean=0.7), template, values)
    assert error < 1e-3


def test_pce_gradient_at_the_end_of_free_durations() -> None:
    """The summed steps can end a rounding error before or after the time."""
    samples = _cloud(8, mean=0.7)
    criterion = design.Pce(n_outer=4, n_contrastive=3, seed=6)
    rng = np.random.default_rng(0)
    for first, last in np.round(rng.uniform(0.3, 3.0, (40, 2)), 1):
        template = design.Candidate(
            name="tpl",
            observables=["x"],
            times=design.Free([0.2, first + last], bounds=(0.0, first + last)),
            protocol=pd.DataFrame(
                {"kin": [0.8, 0.1]},
                index=pd.Index([design.Free(first, bounds=(first, 4.0)), last]),
            ),
        )
        fixed = _with_values(template, _start_values(template))
        info = _info(_inflow(), samples, [fixed])
        g = ge._pce_gradient(info, fixed, criterion, _blocks(template))
        assert g is not None, (first, last)
        assert np.isfinite(g).all()


def test_policy_simulates_a_step_without_duration() -> None:
    protocol = pd.DataFrame(
        {"kin": [0.8, 0.1]},
        index=pd.Index([design.Free(0.0, bounds=(0.0, 2.0)), 4.0]),
    )
    template = replace(_pulse_template(), protocol=protocol)
    setup = ge._Setup.of(_inflow(), _prior(), template, horizon=1)
    values = _start_values(template)
    runs = [
        ge._simulate(setup, {"k": 0.7}, values, gradient=gradient)
        for gradient in (True, False)
    ]
    assert runs[0] is not None
    assert runs[1] is not None
    np.testing.assert_allclose(runs[0].pred, runs[1].pred, rtol=1e-5)


def test_time_stencil_stays_in_its_window() -> None:
    times = np.array([1000.0, 1001.0, 1002.0])
    # steps scale with the time since the window's start, not with t
    st = ge._Stencil.of(times, floor=1e-6, window=(1000.0, 1002.0))
    assert st.grid[0] == 1000.0
    assert st.grid[-1] == 1002.0
    assert st.central.tolist() == [False, True, False]
    assert (np.abs(st.step) < 3e-3).all()
    # exact for a quadratic
    dy = st.derivative((st.grid[:, None] - 1000.0) ** 2)
    np.testing.assert_allclose(dy[:, 0], [0.0, 2.0, 4.0], atol=1e-6)


def test_free_variable_set_by_local_is_rejected() -> None:
    for setting in ("parameters", "y0"):
        with pytest.raises(ValueError, match="no effect"):
            design.Candidate(
                name="c",
                observables=["x"],
                times=[1.0],
                local={"x": "other"},
                **{setting: {"x": design.Free(1.0, bounds=(0.5, 2.0))}},  # type: ignore[arg-type]
            )


def test_free_step_durations_keep_the_candidates_min_spacing() -> None:
    def candidate(lower: float) -> design.Candidate:
        return design.Candidate(
            name="c",
            observables=["x"],
            times=design.Free([1.0, 2.0], (0.0, 3.0)),
            min_spacing=0.5,
            protocol=pd.DataFrame(
                {"kin": [0.8]},
                index=pd.Index([design.Free(1.0, bounds=(lower, 2.0))], name="Time"),
            ),
        )

    with pytest.raises(ValueError, match=r"lower bound >= 0\.5"):
        candidate(0.1)
    candidate(0.5)


def test_free_step_durations_need_a_lower_bound_of_zero() -> None:
    with pytest.raises(ValueError, match="lower bound >= 0"):
        design.Candidate(
            name="c",
            observables=["x"],
            times=[1.0],
            protocol=pd.DataFrame(
                {"kin": [0.8]},
                index=pd.Index([design.Free(1.0, bounds=(-1.0, 2.0))], name="Time"),
            ),
        )


def test_optimise_with_pce_rescores_out_of_sample() -> None:
    samples = _cloud(40, mean=0.7)
    template = design.Candidate(
        name="tpl", observables=["x"], times=design.Free(0.3, bounds=(0.0, 5.0))
    )
    d = design.optimise(
        _decay(),
        samples,
        template,
        criterion=design.Pce(n_outer=40, n_contrastive=15, seed=8),
        n_starts=2,
        seed=0,
        noise=0.1,
        transform="linear",
    )
    assert {"score", "se", "in_sample"} <= set(d.table.columns)
    assert d.best.name == "tpl"
    assert d.table["score"].is_monotonic_decreasing
    # the out-of-sample score uses other draws than the optimised one
    assert not np.allclose(d.table["score"], d.table["in_sample"])
    for column in ("tied", "saturated"):
        assert d.table[column].dtype == bool
    assert not d.table.loc["tpl", "tied"]


def test_optimise_flags_saturated_and_tied_optima(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = _cloud(40, mean=0.7)
    # two copies of one template reach close optima whose scores differ only by
    # the outcome noise (keyed by name): the second-best is tied with the best
    templates = [
        design.Candidate(
            name=name, observables=["x"], times=design.Free(0.3, bounds=(0.0, 5.0))
        )
        for name in ("a", "b")
    ]
    # every estimate counts as saturated
    monkeypatch.setattr(ge, "_CAP_MARGIN", 100.0)
    with pytest.warns(UserWarning, match="saturated"):
        d = design.optimise(
            _decay(),
            samples,
            templates,
            criterion=design.Pce(n_outer=20, n_contrastive=7, seed=8),
            n_starts=1,
            n_steps=3,
            seed=0,
            noise=0.1,
            transform="linear",
        )
    assert d.table["saturated"].to_numpy(dtype=bool).all()
    tied = dict(zip(d.table.index, d.table["tied"].to_numpy(dtype=bool), strict=True))
    assert not tied.pop(d.best.name)
    assert all(tied.values())


###############################################################################
# Policy
###############################################################################


def _policy_template() -> design.Candidate:
    return design.Candidate(
        name="round",
        observables=["x"],
        times=design.Free([0.5, 2.0], bounds=(0.0, 5.0)),
        y0={"x": design.Free(2.0, bounds=(0.5, 4.0))},
        min_spacing=0.1,
        noise=fit.Noise(absolute=0.05, relative=0.1),
    )


def _prior() -> dict[str, Any]:
    return {"k": distributions.LogNormal(math.log(0.7), 0.3)}


def test_adam_minimises_a_quadratic() -> None:
    w = [np.array([0.0, 5.0]), np.array([[1.0]])]
    state = ge._AdamState.start(w)
    for _ in range(3000):
        grad = [2 * (w[0] - 3.0), 2 * (w[1] + 1.0)]
        w, state = ge._adam(w, grad, state, lr=1e-2)
    assert np.allclose(w[0], 3.0, atol=1e-3)
    assert np.allclose(w[1], -1.0, atol=1e-3)
    assert state.step == 3000


@pytest.mark.parametrize("bound", ["sPCE", "sNMC"])
def test_bound_gradient_matches_finite_differences(
    bound: Literal["sPCE", "sNMC"],
) -> None:
    template = _policy_template()
    setup = ge._Setup.of(_decay(), _prior(), template, horizon=2)
    rng = np.random.default_rng(0)
    mean, sd = ge._outcome_scale(setup, rng)
    weights = ge._init_mlp(template, rng, mean=mean, sd=sd)
    # move off the initialisation so every layer matters
    weights = [w + 0.3 * rng.standard_normal(w.shape) for w in weights]

    def batch(ws: list[np.ndarray]) -> tuple[float, list[np.ndarray] | None]:
        value, grad, dropped = ge._batch_bound(
            setup,
            ws,
            bound=bound,
            batch_size=2,
            n_contrastive=3,
            rng=np.random.default_rng(1),
        )
        assert dropped == 0
        return value, grad

    _, grad = batch(weights)
    assert grad is not None
    direction = [rng.standard_normal(w.shape) for w in weights]
    analytic = -sum(float(np.sum(g * v)) for g, v in zip(grad, direction, strict=True))
    eps = 1e-5
    up, _ = batch([w + eps * v for w, v in zip(weights, direction, strict=True)])
    down, _ = batch([w - eps * v for w, v in zip(weights, direction, strict=True)])
    fd = (up - down) / (2 * eps)
    assert abs(analytic - fd) / abs(fd) < 1e-3, (analytic, fd)


def _pulse_template() -> design.Candidate:
    """A pulse of free level and duration, samples at free times."""
    return design.Candidate(
        name="round",
        observables=["x"],
        times=design.Free([0.5, 2.0], bounds=(0.0, 4.0)),
        protocol=pd.DataFrame(
            {"kin": [design.Free(0.8, bounds=(0.1, 2.0)), 0.1]},
            index=pd.Index([design.Free(1.2, bounds=(0.2, 2.5)), 4.0], name="Time"),
        ),
        noise=fit.Noise(absolute=0.05, relative=0.1),
    )


def _edited_scenario() -> Any:
    """A scenario whose root edits the model, continued at a higher inflow."""
    from mxlpy import analysis  # noqa: PLC0415

    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "dark": {
                            "edits": [{"removeReaction": "vin"}],
                            "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]},
                        },
                        "lit": {
                            "from": "dark",
                            "parameters": {"kl": 0.6},
                            "simulate": {"kind": "timeCourse", "tEval": [0.0, 5.0]},
                        },
                    },
                }
            ],
        }
    )
    return a.scenarios["lit"]


def _setting(kind: str) -> tuple[design.Candidate, dict[str, Any]]:
    """A policy template in each kind of setting, and its prior."""
    noise = fit.Noise(absolute=0.05, relative=0.1)
    match kind:
        case "pulse":
            return _pulse_template(), _prior()
        case "local":
            template = replace(_policy_template(), local={"k": "k_mut"})
            return template, {"k_mut": _prior()["k"]}
        case "edited":
            template = design.Candidate(
                name="round",
                observables=["x"],
                times=design.Free([1.5, 3.0], bounds=(1.0, 6.0)),
                scenario=_edited_scenario(),
                noise=noise,
            )
            return template, _prior()
        case _:
            return replace(_tree_candidate(kind), noise=noise), _prior()


_SETTINGS = ["protocol", "scenario", "local", "pulse", "edited"]


@pytest.mark.parametrize("kind", _SETTINGS)
def test_bound_gradient_in_settings_matches_finite_differences(kind: str) -> None:
    template, prior = _setting(kind)
    setup = ge._Setup.of(_inflow(), prior, template, horizon=2)
    rng = np.random.default_rng(0)
    mean, sd = ge._outcome_scale(setup, rng)
    weights = ge._init_mlp(template, rng, mean=mean, sd=sd)
    weights = [w + 0.3 * rng.standard_normal(w.shape) for w in weights]

    def batch(ws: list[np.ndarray]) -> tuple[float, list[np.ndarray] | None]:
        value, grad, dropped = ge._batch_bound(
            setup,
            ws,
            bound="sPCE",
            batch_size=2,
            n_contrastive=3,
            rng=np.random.default_rng(1),
        )
        assert dropped == 0
        return value, grad

    _, grad = batch(weights)
    assert grad is not None
    analytic, fd = [], []
    eps = 1e-4
    for _ in range(3):
        v = [rng.standard_normal(w.shape) for w in weights]
        analytic.append(
            -sum(float(np.sum(g * d)) for g, d in zip(grad, v, strict=True))
        )
        up, _ = batch([w + eps * d for w, d in zip(weights, v, strict=True)])
        down, _ = batch([w - eps * d for w, d in zip(weights, v, strict=True)])
        fd.append((up - down) / (2 * eps))
    # max |analytic - fd| / max |fd| over the directions: along one with a
    # small derivative, the solver's noise in fd dominates
    error = np.max(np.abs(np.subtract(analytic, fd))) / np.max(np.abs(fd))
    assert error < 2e-3, (analytic, fd)


@pytest.mark.parametrize("kind", _SETTINGS)
def test_policy_simulates_as_design_information(kind: str) -> None:
    """Training and forward-only rollouts predict what `design.information` does."""
    template, prior = _setting(kind)
    setup = ge._Setup.of(_inflow(), prior, template, horizon=1)
    values = _start_values(template)
    theta = dict.fromkeys(prior, 0.55)
    fixed = _with_values(template, values)
    info = _info(_inflow(), pd.DataFrame([theta]), [fixed])
    expected = info._get(("", 0, fixed.name), jacobian=False)[0].to_numpy(dtype=float)
    for gradient in (True, False):
        sim = ge._simulate(setup, theta, values, gradient=gradient)
        assert sim is not None
        # max |pred - expected| / expected
        np.testing.assert_allclose(sim.pred, expected, rtol=1e-5)


def test_policy_with_a_pulse_reads_its_own_designs_back() -> None:
    template = _pulse_template()
    policy = design.train_policy(
        _inflow(),
        _prior(),
        template,
        horizon=2,
        n_steps=2,
        batch_size=2,
        n_contrastive=3,
        seed=0,
    )
    first = policy([])
    assert first.protocol is not None
    outcome = pd.DataFrame({"x": [1.5, 0.6]}, index=_times(first))
    second = policy([(first, outcome)])
    assert second.protocol is not None
    result = policy.evaluate(_inflow(), _prior(), n_rollouts=4, n_contrastive=7, seed=1)
    assert float(result.loc["dropped"]) == 0.0

    blocks = _blocks(template)
    paths = [b.path for b in blocks]
    # durations on their bounds are read back from rounded step ends
    for low in np.random.default_rng(0).uniform(0.1, 1.0, 50):
        protocol = pd.DataFrame(
            {"kin": [0.3, 0.8, 0.1]},
            index=pd.Index([1 / 3, design.Free(low, bounds=(low, 2.0)), 4.0]),
        )
        tpl = replace(template, protocol=protocol)
        c = _with_values(tpl, np.array([0.7, 3.1, low]))
        data = pd.DataFrame({"x": [1.0, 0.2]}, index=_times(c))
        u, _ = ge._history_round(tpl, c, data)
        assert 0.0 <= u[-1] < 1e-8

    values = np.array([0.7, 3.1, *([0.0] * 2)])
    values[paths.index("durations.0") + 1] = 1.7
    values[paths.index("protocol.kin[0]") + 1] = 0.4
    c = _with_values(template, values)
    data = pd.DataFrame({"x": [1.0, 0.2]}, index=_times(c))
    u, _ = ge._history_round(template, c, data)
    np.testing.assert_allclose(_values(blocks, u), values, rtol=1e-8)
    with pytest.raises(ValueError, match="template's steps"):
        ge._history_round(template, replace(c, protocol=None), data)
    values[paths.index("protocol.kin[0]") + 1] = 5.0
    with pytest.raises(ValueError, match="outside the template's bounds"):
        ge._history_round(template, _with_values(template, values), data)


def test_policy_checks_settings() -> None:
    def train(template: design.Candidate, prior: dict[str, Any] | None = None) -> None:
        design.train_policy(
            _inflow(), prior or _prior(), template, horizon=1, n_steps=0, seed=0
        )

    pulse = _pulse_template()
    late = replace(pulse, times=design.Free([0.5, 2.0], bounds=(0.0, 5.0)))
    with pytest.raises(ValueError, match=r"from 0 to 4\.2"):
        train(late)
    early, _ = _setting("edited")
    early = replace(early, times=design.Free([1.5, 3.0], bounds=(0.0, 6.0)))
    with pytest.raises(ValueError, match="from 1 to inf"):
        train(early)
    both = replace(pulse, parameters={"kin": design.Free(0.5, bounds=(0.1, 1.0))})
    with pytest.raises(ValueError, match="also set by the candidate's protocol"):
        train(both)
    # a name nothing gives a value
    unknown = replace(_policy_template(), local={"k": "k_mut"})
    with pytest.raises(ValueError, match="k_mut"):
        train(unknown)


def _limited_template() -> design.Candidate:
    # x(2) ≈ 0.49 at the start values: the late cell is often below 0.5, the
    # early one (≈ 1.4) sometimes above 1.6
    return replace(
        _policy_template(),
        noise=fit.Noise(absolute=0.05, relative=0.1, lower_limit=0.5, upper_limit=1.6),
    )


def test_bound_gradient_with_detection_limits_matches_finite_differences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template = _limited_template()
    setup = ge._Setup.of(_decay(), _prior(), template, horizon=2)
    rng = np.random.default_rng(0)
    mean, sd = ge._outcome_scale(setup, rng)
    weights = ge._init_mlp(template, rng, mean=mean, sd=sd)
    weights: list[Any] = [w + 0.3 * rng.standard_normal(w.shape) for w in weights]
    draws = np.random.default_rng(1)
    rollouts = [ge._rollout(setup, weights, 3, draws, gradient=False) for _ in range(4)]
    censored = np.concatenate(
        [rnd.censored for r in rollouts if r is not None for rnd in r.rounds]
    )
    assert 0 < censored.sum() < censored.size
    # finite differences of the realised rollouts see the pathwise part only
    monkeypatch.setattr(ge, "_boundary_cotangent", lambda rnd, *_: np.zeros(len(rnd.y)))

    def batch(ws: list[np.ndarray]) -> tuple[float, list[np.ndarray] | None]:
        value, grad, dropped = ge._batch_bound(
            setup,
            ws,
            bound="sPCE",
            batch_size=4,
            n_contrastive=3,
            rng=np.random.default_rng(1),
        )
        assert dropped == 0
        return value, grad

    _, grad = batch(weights)
    assert grad is not None
    direction = [rng.standard_normal(w.shape) for w in weights]
    analytic = -sum(float(np.sum(g * v)) for g, v in zip(grad, direction, strict=True))
    eps = 1e-5
    up, _ = batch([w + eps * v for w, v in zip(weights, direction, strict=True)])
    down, _ = batch([w - eps * v for w, v in zip(weights, direction, strict=True)])
    fd = (up - down) / (2 * eps)
    assert abs(analytic - fd) / abs(fd) < 1e-3, (analytic, fd)


class _FixedNoise:
    """Prior draws from a fixed generator, every outcome noise ε = `eps`."""

    def __init__(self, eps: float) -> None:
        self.eps = eps
        self.prior = np.random.default_rng(7)

    def lognormal(self, *args: Any) -> np.ndarray:
        return self.prior.lognormal(*args)

    def standard_normal(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.full(shape, self.eps)


def test_policy_gradient_with_a_detection_limit_is_unbiased(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E_ε of the gradient (boundary term included) = d/dw E_ε of the bound.

    One round, one cell, fixed prior draws: both expectations are 1-d
    integrals over ε, by Gauss-Legendre on each side of the boundary ε*.
    """
    template = design.Candidate(
        name="one",
        observables=["x"],
        times=[2.0],
        y0={"x": design.Free(2.0, bounds=(0.5, 4.0))},
        noise=fit.Noise(absolute=0.05, relative=0.1, lower_limit=0.5),
    )
    setup = ge._Setup.of(_decay(), _prior(), template, horizon=1)
    rng = np.random.default_rng(0)
    mean, sd = ge._outcome_scale(setup, rng)
    weights = ge._init_mlp(template, rng, mean=mean, sd=sd)
    weights = [w + 0.3 * rng.standard_normal(w.shape) for w in weights]
    direction = [rng.standard_normal(w.shape) for w in weights]
    nodes, node_weights = np.polynomial.legendre.leggauss(24)

    def rollout(ws: list[np.ndarray], e: float, *, gradient: bool) -> Any:
        r = ge._rollout(setup, ws, 3, _FixedNoise(e), gradient=gradient)  # type: ignore[arg-type]
        assert r is not None
        return r

    def expectation(ws: list[np.ndarray], f: Any) -> float:
        sim = rollout(ws, 0.0, gradient=False).rounds[0].sims[0]
        e_star = float((0.5 - sim.pred.ravel()[0]) / sim.sigma.ravel()[0])
        total = 0.0
        for lo, hi in ((-8.0, e_star), (e_star, 8.0)):
            for x, w in zip(nodes, node_weights, strict=True):
                e = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
                phi = math.exp(-0.5 * e * e) / math.sqrt(2 * math.pi)
                total += 0.5 * (hi - lo) * w * phi * f(ws, e)
        return total

    def value(ws: list[np.ndarray], e: float) -> float:
        r = rollout(ws, e, gradient=False)
        return float(ge._contrastive_terms(r.own[None], r.other[None, :], "sPCE")[0])

    def slope(ws: list[np.ndarray], e: float) -> float:
        r = rollout(ws, e, gradient=True)
        _, g = ge._rollout_gradient(setup, ws, r, "sPCE")
        return sum(float(np.sum(gi * v)) for gi, v in zip(g, direction, strict=True))

    h = 1e-4
    fd = (
        expectation([w + h * v for w, v in zip(weights, direction, strict=True)], value)
        - expectation(
            [w - h * v for w, v in zip(weights, direction, strict=True)], value
        )
    ) / (2 * h)
    analytic = expectation(weights, slope)
    assert abs(analytic - fd) / abs(fd) < 1e-3, (analytic, fd)
    # without the boundary term the gradient is biased
    monkeypatch.setattr(ge, "_boundary_cotangent", lambda rnd, *_: np.zeros(len(rnd.y)))
    pathwise = expectation(weights, slope)
    assert abs(pathwise - fd) / abs(fd) > 1e-2, (pathwise, fd)


def test_policy_clips_outcomes_at_the_detection_limits() -> None:
    template = _limited_template()
    rng = np.random.default_rng(0)
    weights = ge._init_mlp(template, rng, mean=np.zeros(2), sd=np.ones(2))
    weights: list[Any] = [w + 0.3 * rng.standard_normal(w.shape) for w in weights]
    policy = design.Policy(candidate=template, weights=weights, horizon=2)
    first = policy([])
    at_limit = policy([(first, pd.DataFrame({"x": [1.6, 0.5]}, index=_times(first)))])
    beyond = policy([(first, pd.DataFrame({"x": [3.0, 0.1]}, index=_times(first)))])
    inside = policy([(first, pd.DataFrame({"x": [1.2, 0.8]}, index=_times(first)))])
    assert np.allclose(_times(at_limit), _times(beyond))
    assert not np.allclose(_times(at_limit), _times(inside))


def test_train_policy_with_detection_limits() -> None:
    template = _limited_template()
    policy = design.train_policy(
        _decay(),
        _prior(),
        template,
        horizon=2,
        n_steps=2,
        batch_size=2,
        n_contrastive=3,
        seed=0,
    )
    result = policy.evaluate(_decay(), _prior(), n_rollouts=4, n_contrastive=7, seed=1)
    assert np.isfinite(result.reindex(["sPCE", "sNMC"]).to_numpy(dtype=float)).all()


def test_train_policy_and_evaluate() -> None:
    template = _policy_template()
    policy = design.train_policy(
        _decay(),
        _prior(),
        template,
        horizon=2,
        n_steps=3,
        batch_size=2,
        n_contrastive=3,
        seed=0,
    )
    assert isinstance(policy, design.Policy)
    first = policy([])
    assert first.name == "round"
    assert first._crn_times is None
    # the untrained policy proposed the start values; three Adam steps move little
    assert np.allclose(_times(first), [0.5, 2.0], atol=0.1)
    outcome = pd.DataFrame({"x": [1.5, 0.6]}, index=_times(first))
    second = policy([(first, outcome)])
    assert len(_times(second)) == 2
    result = policy.evaluate(_decay(), _prior(), n_rollouts=4, n_contrastive=7, seed=1)
    assert set(result.index) == {"sPCE", "sPCE_se", "sNMC", "sNMC_se", "dropped"}
    r: dict[str, float] = {str(k): float(v) for k, v in result.items()}
    assert r["sPCE"] <= math.log(8)
    assert r["sPCE"] <= r["sNMC"]
    assert r["dropped"] == 0


def test_untrained_policy_proposes_the_start_values() -> None:
    template = _policy_template()
    setup = ge._Setup.of(_decay(), _prior(), template, horizon=3)
    rng = np.random.default_rng(2)
    mean, sd = ge._outcome_scale(setup, rng)
    weights = ge._init_mlp(template, rng, mean=mean, sd=sd)
    policy = design.Policy(candidate=template, weights=weights, horizon=3)
    first = policy([])
    assert np.allclose(_times(first), [0.5, 2.0], rtol=1e-6)
    assert first.y0 is not None
    assert first.y0["x"] == pytest.approx(2.0, rel=1e-6)


def test_policy_round_trips_values() -> None:
    template = _policy_template()
    blocks = _blocks(template)
    values = np.array([0.7, 3.1, 1.3])
    c = _with_values(template, values)
    u, y = ge._history_round(
        template, c, pd.DataFrame({"x": [1.0, 0.2]}, index=_times(c))
    )
    back = np.concatenate(
        [b.values(u[i : i + b.size]) for i, b in zip((0, 2), blocks, strict=True)]
    )
    assert np.allclose(back, values)
    assert np.allclose(y, [1.0, 0.2])


def test_policy_validates_history() -> None:
    template = _policy_template()
    policy = design.Policy(candidate=template, weights=[], horizon=2)
    c = _with_values(template, np.array([0.5, 2.0, 2.0]))
    with pytest.raises(ValueError, match="NaN"):
        policy([(c, pd.DataFrame({"x": [1.0, np.nan]}, index=_times(c)))])
    with pytest.raises(ValueError, match="indexed by its times"):
        policy([(c, pd.DataFrame({"x": [1.0, 2.0]}, index=[0.0, 1.0]))])
    with pytest.raises(ValueError, match="misses the observables"):
        policy([(c, pd.DataFrame({"y": [1.0, 2.0]}, index=_times(c)))])
    no_y0 = design.Candidate(name="round", observables=["x"], times=_times(c))
    with pytest.raises(ValueError, match=r"fixed value of y0\.x"):
        policy([(no_y0, pd.DataFrame({"x": [1.0, 2.0]}, index=_times(c)))])
    outside = _with_values(_policy_template(), np.array([0.5, 2.0, 2.0]))
    outside = design.Candidate(
        name="round", observables=["x"], times=_times(outside), y0={"x": 9.0}
    )
    with pytest.raises(ValueError, match="outside the template's bounds"):
        policy([(outside, pd.DataFrame({"x": [1.0, 2.0]}, index=_times(c)))])
    with pytest.raises(ValueError, match="trained for 2"):
        policy([(c, pd.DataFrame({"x": [1.0, 2.0]}, index=_times(c)))] * 2)


def test_train_policy_checks_inputs() -> None:
    template = _policy_template()
    with pytest.raises(ValueError, match="at least one parameter"):
        design.train_policy(_decay(), {}, template, horizon=1)
    with pytest.raises(TypeError, match="sample"):
        design.train_policy(_decay(), {"k": object()}, template, horizon=1)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="aren't parameters"):
        design.train_policy(
            _decay(), {"q": distributions.Normal(0, 1)}, template, horizon=1
        )
    limited = design.Candidate(
        name="r",
        observables=["x"],
        times=design.Free([0.5], bounds=(0.0, 5.0)),
        noise=fit.Noise(
            absolute=0.1, lower_limit=pd.DataFrame({"x": [0.01]}, index=[0.5])
        ),
    )
    with pytest.raises(ValueError, match="per data point"):
        design.train_policy(_decay(), _prior(), limited, horizon=1)
    with pytest.warns(UserWarning, match="unstable"):
        design.train_policy(
            _decay(),
            _prior(),
            template,
            horizon=1,
            bound="sNMC",
            n_steps=1,
            batch_size=1,
            n_contrastive=1,
            seed=0,
        )


def test_stand_in_models_follow_the_base_models_values() -> None:
    """A cached stand-in model of the same structure takes the base's values."""
    from copy import deepcopy  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    base = _inflow()
    protocol = pd.DataFrame(
        {"kin": [1.0, 2.0]}, index=pd.to_timedelta([1.0, 3.0], unit="s")
    )
    candidate: Any = SimpleNamespace(protocol=protocol)
    first = ge._with_stand_ins(base, candidate, ["kin[0]"])
    other = deepcopy(base)
    other.update_variables({"x": 7.0})
    second = ge._with_stand_ins(other, candidate, ["kin[0]"])
    assert second.get_initial_conditions()["x"] == 7.0
    assert second.get_parameter_values()["_protocol_cell_kin_0"] == 1.0
    assert first.get_initial_conditions()["x"] != 7.0
