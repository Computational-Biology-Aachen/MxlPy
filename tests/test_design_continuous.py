# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Continuous designs: `design.Free` and `design.optimise` (#270)."""

from __future__ import annotations

import itertools as it
import math

import numpy as np
import pandas as pd
import pytest

from mxlpy import Model, design, fit
from mxlpy.design._continuous import (
    _blocks,
    _distinct_optima,
    _Evaluation,
    _fd_gradient,
    _multistart,
    _objective,
    _Optimum,
    _rescored,
    _Run,
    _values,
    _with_values,
)
from mxlpy.design._information import Allocation, _cell_hashes

K = 2.0


def _decay() -> Model:
    """x' = -k x, x(0) = 1: x = exp(-k t), dx/dk = -t exp(-k t)."""
    return (
        Model()
        .add_parameters({"k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    )


def _template(
    times: float | list[float] = 0.3,
    bounds: tuple[float, float] = (0.0, 5.0),
    **kwargs: object,
) -> design.Candidate:
    return design.Candidate(
        name="c",
        observables=["x"],
        times=design.Free(times, bounds),
        **kwargs,  # pyright: ignore[reportArgumentType]
    )


###############################################################################
# Free and the candidate checks
###############################################################################


def test_free_validation() -> None:
    assert design.Free(1, (0, 2)).value == 1.0
    assert design.Free(1.0, (0.0, 2.0)).size == 1
    assert design.Free([1, 2, 3], (0, 5)).size == 3
    assert design.Free([1, 2], (0, 5)).value == [1.0, 2.0]
    with pytest.raises(ValueError, match="finite with lower < upper"):
        design.Free(1.0, (2.0, 2.0))
    with pytest.raises(ValueError, match="finite with lower < upper"):
        design.Free(1.0, (0.0, math.inf))
    with pytest.raises(ValueError, match="within the bounds"):
        design.Free(3.0, (0.0, 2.0))
    with pytest.raises(ValueError, match="within the bounds"):
        design.Free(math.nan, (0.0, 2.0))
    with pytest.raises(ValueError, match="must not be empty"):
        design.Free([], (0.0, 2.0))
    with pytest.raises(ValueError, match="strictly increasing"):
        design.Free([1.0, 1.0], (0.0, 2.0))


def test_candidate_free_checks() -> None:
    c = _template([1.0, 2.0], min_spacing=0.5)
    assert isinstance(c.times, design.Free)
    # a list only in times (#271 contract)
    with pytest.raises(ValueError, match="takes a scalar Free"):
        _template(y0={"x": design.Free([1.0, 2.0], (0.0, 3.0))})
    with pytest.raises(ValueError, match="takes a scalar Free"):
        _template(parameters={"k": design.Free([1.0, 2.0], (0.0, 3.0))})
    with pytest.raises(ValueError, match="lower bound >= 0"):
        _template(-0.5, (-1.0, 1.0))
    with pytest.raises(ValueError, match="don't fit"):
        _template([1.0, 2.0, 3.0], (0.0, 3.0), min_spacing=2.0)
    protocol = pd.DataFrame(
        {"k": [1.0, design.Free(2.0, (1.0, 3.0))]},
        index=pd.to_timedelta([1.0, 2.0], unit="s"),
    )
    _template(1.5, protocol=protocol)  # a Free protocol cell with free times
    data = pd.DataFrame({"x": [1.0]}, index=[1.0])
    with pytest.raises(ValueError, match=r"not design.Free \(\['y0.x'\]\)"):
        fit.Condition(data, y0={"x": design.Free(1.0, (0.0, 2.0))})  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="A setting takes fixed values"):
        fit.Setting(parameters={"k": design.Free(1.0, (0.0, 2.0))})  # pyright: ignore[reportArgumentType]


def test_free_candidates_are_rejected() -> None:
    free = _template(y0={"x": design.Free(1.0, (0.5, 2.0))})
    fixed = design.Candidate(name="f", observables=["x"], times=[1.0])
    match = r"has Free design variables \['times', 'y0.x'\]: optimise them first"
    with pytest.raises(ValueError, match=match):
        design.information(_decay(), {"k": K}, [fixed, free])
    with pytest.raises(ValueError, match=match):
        design.batch(_decay(), {"k": K}, [free], k=1, criterion=design.DOptimal())
    with pytest.raises(ValueError, match=match):
        free.to_condition(pd.DataFrame({"x": [1.0]}, index=[1.0]))
    with pytest.raises(ValueError, match=match):
        design.Allocation.whole([free])


def test_with_values_rebuilds_a_fixed_candidate() -> None:
    protocol = pd.DataFrame(
        {"k": [1.0, design.Free(2.0, (1.0, 3.0))]},
        index=pd.to_timedelta([1.0, 2.0], unit="s"),
    )
    template = _template(
        [1.0, 2.0],
        y0={"x": design.Free(1.0, (0.5, 2.0))},
        parameters={"k": 1.5},
        protocol=protocol,
    )
    fixed = _with_values(template, np.array([0.5, 3.0, 1.5, 2.5]))
    np.testing.assert_allclose(np.asarray(fixed.times), [0.5, 3.0])
    assert fixed.y0 == {"x": 1.5}
    assert fixed.parameters == {"k": 1.5}
    assert fixed.protocol is not None
    assert fixed.protocol["k"].tolist() == [1.0, 2.5]
    assert fixed.protocol["k"].dtype == float
    assert fixed._crn_times == (1.0, 2.0)
    # the template is unchanged
    assert isinstance(template.protocol.iloc[1, 0], design.Free)  # pyright: ignore[reportOptionalMemberAccess]
    with pytest.raises(ValueError, match="4 free values, 3 were given"):
        _with_values(template, np.array([0.5, 3.0, 1.5]))


###############################################################################
# Scaled box
###############################################################################


def test_stick_breaking_keeps_the_spacing() -> None:
    template = _template([0.5, 1.5, 4.0], (0.0, 5.0), min_spacing=0.7)
    (block,) = _blocks(template)
    for u in np.random.default_rng(0).random((200, 3)):
        t = block.values(u)
        assert t[0] >= 0.0
        assert t[-1] <= 5.0 + 1e-12
        assert (np.diff(t) >= 0.7).all()
        np.testing.assert_allclose(block.values(block.unit(t)), t, atol=1e-12)
    start = block.unit(np.array([0.5, 1.5, 4.0]))
    np.testing.assert_allclose(block.values(start), [0.5, 1.5, 4.0])
    # derivative of the times w.r.t. u
    u = np.array([0.3, 0.6, 0.8])
    h = 1e-7
    fd = np.column_stack(
        [
            (block.values(u + h * e) - block.values(u - h * e)) / (2 * h)
            for e in np.eye(3)
        ]
    )
    np.testing.assert_allclose(block.jacobian(u), fd, rtol=1e-6, atol=1e-9)
    with pytest.raises(ValueError, match="violate the min_spacing"):
        block.unit(np.array([0.5, 1.0, 1.2]))


def test_scaling_of_values() -> None:
    template = design.Candidate(
        name="c",
        observables=["x"],
        times=[1.0],
        y0={"x": design.Free(1.0, (0.1, 10.0))},
        parameters={
            "a": design.Free(1.0, (0.0, 10.0)),
            "b": design.Free(5.0, (2, 100)),
        },
    )
    kinds = [b.kind for b in _blocks(template)]
    assert kinds == ["log", "linear", "linear"]  # b spans < 2 decades
    np.testing.assert_allclose(
        _values(_blocks(template), np.array([0.5, 0.5, 0.0])), [1.0, 5.0, 2.0]
    )


def test_multistart_is_a_latin_hypercube() -> None:
    template = _template([1.0, 2.0], y0={"x": design.Free(1.0, (0.5, 2.0))})
    starts = _multistart(
        [[(p, f) for p, f in _free_variables(template)]], 10, np.random.default_rng(0)
    )
    assert len(starts) == 10
    u = np.array(starts)
    assert ((u >= 0) & (u <= 1)).all()
    # one start per stratum of the scalar variable
    assert sorted(np.floor(u[:, 2] * 10).astype(int).tolist()) == list(range(10))
    assert _multistart([_free_variables(template)], 0, np.random.default_rng(0)) == []


def _free_variables(c: design.Candidate) -> list[tuple[str, design.Free]]:
    from mxlpy.design._continuous import _free_variables as free  # noqa: PLC0415

    return free(c)


###############################################################################
# Optimisation
###############################################################################


@pytest.mark.parametrize("transform", ["linear", "log"])
def test_one_free_time_d_optimal(transform: str) -> None:
    # information about k (or log10 k) ∝ (t exp(-k t))², maximal at t = 1/k
    d = design.optimise(
        _decay(),
        {"k": K},
        _template(),
        criterion=design.DOptimal(),
        n_starts=4,
        seed=0,
        transform=transform,  # pyright: ignore[reportArgumentType]
    )
    t = float(np.asarray(d.best.times)[0])
    assert abs(t - 1 / K) / (1 / K) < 1e-3
    assert isinstance(d.best, design.Candidate)
    assert d.best.name == "c"
    assert d.allocation.samples["c"].shape == (1, 1)
    assert list(d.history.columns) == ["template", "start", "iteration", "criterion"]  # pyright: ignore[reportOptionalMemberAccess]
    assert set(d.history["start"]) == set(range(4))  # pyright: ignore[reportOptionalSubscript]
    row = d.table.loc["c"]
    assert row["converged"]
    assert row["failed_starts"] == 0
    assert row["times[0]"] == pytest.approx(t)
    # the optimum is usable downstream
    design.batch(
        _decay(), {"k": K}, [d.best], k=1, criterion=design.DOptimal(), ridge=1e-9
    )


def test_optimum_in_the_lower_decile() -> None:
    k = 20.0  # t* = 0.05, 1 % of the window
    d = design.optimise(
        _decay(),
        {"k": k},
        _template(2.0),
        criterion=design.DOptimal(),
        n_starts=3,
        seed=1,
    )
    t = float(np.asarray(d.best.times)[0])
    assert abs(t - 1 / k) / (1 / k) < 1e-3


def _criterion(times: np.ndarray, k: float = K) -> np.ndarray:
    """log Σ (t exp(-k t))² over the last axis (noise 1, linear units)."""
    return np.log(np.sum((times * np.exp(-k * times)) ** 2, axis=-1))


def test_more_free_times_than_support_points() -> None:
    # one parameter: the D-optimal design puts every sample at 1/k; with a
    # min_spacing the times cluster around it
    spacing = 0.1
    d = design.optimise(
        _decay(),
        {"k": K},
        _template([1.0, 2.0, 3.0], min_spacing=spacing),
        criterion=design.DOptimal(),
        transform="linear",
        n_starts=4,
        seed=0,
    )
    t = np.asarray(d.best.times)
    assert (np.diff(t) >= spacing).all()  # exactly, else batch drops a time
    kept = design.batch(
        _decay(), {"k": K}, [d.best], k=1, criterion=design.DOptimal(), ridge=1e-9
    ).allocation.samples["c"]
    assert (kept.to_numpy() > 0).all()
    grid = np.arange(0.0, 1.5, 0.005)
    combos = np.array(
        [
            c
            for c in it.combinations(grid, 3)
            if c[1] - c[0] >= spacing and c[2] - c[1] >= spacing
        ]
    )
    brute = float(_criterion(combos).max())
    assert d.table.loc["c", "score"] >= brute - 1e-6
    assert d.table.loc["c", "score"] == pytest.approx(float(_criterion(t)), rel=1e-6)


@pytest.mark.parametrize("criterion", [design.DOptimal(), design.AOptimal()])
def test_time_gradient_matches_finite_differences(
    criterion: design.DOptimal | design.AOptimal,
) -> None:
    # relative noise with its variance term: the weights depend on y(t)
    model = (
        _decay()
        .add_parameters({"b": 0.5})
        .add_reaction("w", lambda b: b, args=["b"], stoichiometry={"x": 1})
    )
    template = _template([0.2, 1.0, 2.5])
    evaluation = _Evaluation(noise=fit.Noise(0.02, 0.1), variance_term=True)
    x = np.array([0.4, 0.7, 0.5])
    pars = {"k": K, "b": 0.5}
    value, grad = _objective(
        model, pars, [template], x, criterion=criterion, evaluation=evaluation
    )
    fd = _fd_gradient(
        model, pars, [template], x, criterion=criterion, evaluation=evaluation
    )
    assert math.isfinite(value)
    np.testing.assert_allclose(grad, fd, rtol=1e-3, atol=1e-6 * np.abs(fd).max())


def test_free_initial_value() -> None:
    # absolute noise: information ∝ x0², so x0 goes to its upper bound
    template = _template(y0={"x": design.Free(1.0, (0.1, 10.0))})
    d = design.optimise(
        _decay(), {"k": K}, template, criterion=design.DOptimal(), n_starts=3, seed=0
    )
    assert d.best.y0 == {"x": pytest.approx(10.0)}
    assert d.table.loc["c", "y0.x"] == pytest.approx(10.0)
    assert float(np.asarray(d.best.times)[0]) == pytest.approx(1 / K, rel=1e-3)


def test_several_templates_and_distinct_optima() -> None:
    a = _template(0.3)
    b = design.Candidate(
        name="b", observables=["x"], times=design.Free(4.0, (3.0, 5.0))
    )
    d = design.optimise(
        _decay(), {"k": K}, [a, b], criterion=design.DOptimal(), n_starts=2, seed=0
    )
    assert d.candidates[0].name == "c"
    assert d.best is d.candidates[0]
    assert set(d.table["template"]) == {"c", "b"}
    assert list(d.table.index) == [c.name for c in d.candidates]
    assert d.table["score"].is_monotonic_decreasing
    # b's optimum sits on its lower bound
    assert float(np.asarray(d.table.loc["b", "times[0]"])) == pytest.approx(3.0)


def test_distinct_optima_are_merged_and_suffixed() -> None:
    template = _template([1.0, 2.0])
    blocks = _blocks(template)
    runs = [
        _Run(x=np.array([0.2, 0.5]), value=-1.0),
        _Run(x=np.array([0.205, 0.5]), value=-0.9),  # same optimum as the first
        _Run(x=np.array([0.9, 0.5]), value=-2.0),
        _Run(x=np.array([0.5, 0.5]), value=-math.inf, failed=True),
    ]
    out = _distinct_optima([(template, blocks)], runs, n_failed=1)
    assert [o.candidates[0].name for o in out] == ["c", "c#1"]
    assert [o.rows[0]["start"] for o in out] == [1, 2]
    assert [o.rows[0]["failed_starts"] for o in out] == [1, 1]
    assert all(o.candidates[0]._crn_times is None for o in out)
    np.testing.assert_allclose(
        np.asarray(out[0].candidates[0].times),
        _values(blocks, np.array([0.205, 0.5])),
    )


def test_eig_with_free_times_is_deterministic() -> None:
    samples = pd.DataFrame(
        {"k": np.random.default_rng(0).lognormal(np.log(K), 0.3, 16)}
    )
    kwargs = {
        "criterion": design.Eig(n_outer=16, seed=3),
        "n_starts": 2,
        "n_steps": 2,
        "seed": 0,
        "noise": 0.05,
    }
    a = design.optimise(_decay(), samples, _template([0.3, 1.0]), **kwargs)  # pyright: ignore[reportArgumentType]
    b = design.optimise(_decay(), samples, _template([0.3, 1.0]), **kwargs)  # pyright: ignore[reportArgumentType]
    pd.testing.assert_frame_equal(a.table, b.table)
    pd.testing.assert_frame_equal(a.history, b.history)  # pyright: ignore[reportArgumentType]


def test_common_random_numbers_follow_the_time_index() -> None:
    template = _template([0.3, 1.0])
    one = _with_values(template, np.array([0.4, 1.2]))
    two = _with_values(template, np.array([0.5, 2.0]))
    h1 = _cell_hashes(one, np.asarray(one.times), ["x"])
    h2 = _cell_hashes(two, np.asarray(two.times), ["x"])
    assert h1 == h2
    plain = design.Candidate(name="c", observables=["x"], times=[0.4, 1.2])
    assert _cell_hashes(plain, [0.4, 1.2], ["x"]) != h1


def test_optimise_checks() -> None:
    model = _decay()
    with pytest.raises(ValueError, match="Unknown optimiser"):
        design.optimise(
            model,
            {"k": K},
            _template(),
            criterion=design.DOptimal(),
            optimiser="nelder-mead",
        )
    with pytest.raises(ValueError, match="compares several models"):
        design.optimise(model, {"k": K}, _template(), criterion=design.HunterReiner())
    with pytest.raises(ValueError, match=r"no design\.Free"):
        design.optimise(
            model,
            {"k": K},
            design.Candidate(name="f", observables=["x"], times=[1.0]),
            criterion=design.DOptimal(),
        )
    with pytest.raises(ValueError, match="violate the min_spacing"):
        design.optimise(
            model,
            {"k": K},
            _template([1.0, 1.1], min_spacing=0.5),
            criterion=design.DOptimal(),
        )
    with pytest.raises(ValueError, match=r"frees the estimated parameters \['k'\]"):
        design.optimise(
            model,
            {"k": K},
            _template(parameters={"k": design.Free(1.0, (0.5, 3.0))}),
            criterion=design.DOptimal(),
        )
    with pytest.raises(ValueError, match="n_starts must be at least 1"):
        design.optimise(
            model, {"k": K}, _template(), criterion=design.DOptimal(), n_starts=0
        )


def test_all_starts_failing_raises() -> None:
    # x doesn't depend on k: the information is zero, log det -inf everywhere
    model = (
        Model()
        .add_parameters({"k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("v", lambda k: 0.0 * k, args=["k"], stoichiometry={"x": -1})
    )
    with pytest.raises(
        ValueError, match="No start of candidate 'c' could be evaluated"
    ):
        design.optimise(
            model,
            {"k": K},
            _template(),
            criterion=design.DOptimal(),
            n_starts=2,
            seed=0,
        )


###############################################################################
# Prior information and joint templates
###############################################################################


def _two_rates() -> Model:
    """x' = b - k x: two parameters, so one sample time can't identify both."""
    return (
        _decay()
        .add_parameters({"b": 0.5})
        .add_reaction("w", lambda b: b, args=["b"], stoichiometry={"x": 1})
    )


def _fim(
    model: Model, pars: dict[str, float], candidates: list[design.Candidate]
) -> tuple[list[str], np.ndarray]:
    info = design.information(model, pars, candidates, noise=0.05)
    return info.wrt, info._fisher(Allocation.whole(candidates))


def test_prior_information_enters_the_score() -> None:
    prior = pd.DataFrame([[4.0]], index=["k"], columns=["k"])
    d = design.optimise(
        _decay(),
        {"k": K},
        _template(),
        criterion=design.DOptimal(),
        n_starts=2,
        seed=0,
        noise=0.05,
        prior_information=prior,
    )
    _, f = _fim(_decay(), {"k": K}, [d.best])
    assert d.table.loc["c", "score"] == pytest.approx(
        0.5 * math.log1p(float(f[0, 0]) / 4.0), rel=1e-9
    )
    assert d.ridge == 0.0
    # one time, one parameter: the prior doesn't move the optimum t = 1/k
    assert float(np.asarray(d.best.times)[0]) == pytest.approx(1 / K, rel=1e-3)
    ridged = design.optimise(
        _decay(),
        {"k": K},
        _template(),
        criterion=design.DOptimal(),
        n_starts=2,
        seed=0,
        noise=0.05,
        ridge=4.0,
    )
    pd.testing.assert_frame_equal(ridged.table, d.table)
    assert ridged.ridge == 4.0


def test_singular_prior_gets_the_vague_ridge() -> None:
    prior = pd.DataFrame(np.zeros((2, 2)), index=["k", "b"], columns=["k", "b"])
    template = _template([0.3, 2.0])
    with pytest.warns(UserWarning, match="vague ridge"):
        d = design.optimise(
            _two_rates(),
            {"k": K, "b": 0.5},
            template,
            criterion=design.DOptimal(),
            n_starts=1,
            n_steps=2,
            noise=0.05,
            prior_information=prior,
        )
    assert d.ridge > 0
    wrt, f = _fim(_two_rates(), {"k": K, "b": 0.5}, [d.best])
    assert wrt == ["k", "b"]
    sign, total = np.linalg.slogdet(f + d.ridge * np.eye(2))
    assert sign > 0
    assert d.table.loc["c", "score"] == pytest.approx(
        0.5 * (total - 2 * math.log(d.ridge)), rel=1e-9
    )


@pytest.mark.parametrize("criterion", [design.DOptimal(), design.AOptimal()])
def test_joint_time_gradient_with_a_prior(
    criterion: design.DOptimal | design.AOptimal,
) -> None:
    a = _template([0.2, 1.0])
    b = design.Candidate(
        name="b", observables=["x"], times=design.Free([3.0], (2.0, 5.0))
    )
    prior = pd.DataFrame([[3.0, 0.5], [0.5, 2.0]], index=["k", "b"], columns=["k", "b"])
    evaluation = _Evaluation(noise=fit.Noise(0.02, 0.1), prior=prior)
    x = np.array([0.4, 0.7, 0.5])
    pars = {"k": K, "b": 0.5}
    value, grad = _objective(
        _two_rates(), pars, [a, b], x, criterion=criterion, evaluation=evaluation
    )
    fd = _fd_gradient(
        _two_rates(), pars, [a, b], x, criterion=criterion, evaluation=evaluation
    )
    assert math.isfinite(value)
    np.testing.assert_allclose(grad, fd, rtol=1e-3, atol=1e-6 * np.abs(fd).max())


def test_joint_pce_gradient_is_the_finite_difference() -> None:
    samples = pd.DataFrame({"k": np.random.default_rng(0).lognormal(np.log(K), 0.3, 8)})
    a = _template([0.4])
    b = design.Candidate(
        name="b", observables=["x"], times=design.Free([3.0], (2.0, 5.0))
    )
    pce = design.Pce(n_outer=16, n_contrastive=7, seed=1)
    evaluation = _Evaluation(noise=0.05)
    x = np.array([0.3, 0.5])
    value, grad = _objective(
        _decay(), samples, [a, b], x, criterion=pce, evaluation=evaluation
    )
    fd = _fd_gradient(
        _decay(), samples, [a, b], x, criterion=pce, evaluation=evaluation
    )
    assert math.isfinite(value)
    np.testing.assert_allclose(grad, fd, rtol=1e-12)


def test_joint_templates_identify_what_neither_can_alone() -> None:
    # one sample time each: either alone has a rank-1 information (log det -inf)
    a = _template([0.4], bounds=(0.0, 2.0))
    b = design.Candidate(
        name="b", observables=["x"], times=design.Free([3.0], (2.0, 6.0))
    )
    pars = {"k": K, "b": 0.5}
    with pytest.raises(ValueError, match="No start of candidate 'c'"):
        design.optimise(
            _two_rates(), pars, [a, b], criterion=design.DOptimal(), n_starts=1
        )
    d = design.optimise(
        _two_rates(),
        pars,
        [a, b],
        criterion=design.DOptimal(),
        n_starts=3,
        seed=0,
        noise=0.05,
        joint=True,
    )
    assert d.best.name == "c"
    assert d.allocation.samples.keys() == {"c", "b"}
    first = d.candidates[:2]
    assert [c.name for c in first] == ["c", "b"]
    assert list(d.table.index) == [c.name for c in d.candidates]
    assert (d.table["optimum"].iloc[:2] == 0).all()
    assert d.table["optimum"].is_monotonic_increasing
    # rows of an optimum share its score; costs are their own
    assert d.table.loc["c", "score"] == d.table.loc["b", "score"]
    _, f = _fim(_two_rates(), pars, first)
    assert d.table.loc["c", "score"] == pytest.approx(np.linalg.slogdet(f)[1], rel=1e-9)
    assert d.history is not None
    assert set(d.history["template"]) == {"c+b"}
    # b's last time goes to the end of its window (the steady state pins b / k)
    assert float(np.asarray(d.table.loc["b", "times[0]"])) == pytest.approx(6.0)


def test_prior_moves_the_optimum() -> None:
    # one time can't identify k and b; an informative prior on b makes it the
    # time that is best for k given b: the maximum of log det(F(t) + P)
    pars = {"k": K, "b": 0.5}
    prior = pd.DataFrame(
        [[1.0, 0.0], [0.0, 400.0]], index=["k", "b"], columns=["k", "b"]
    )
    d = design.optimise(
        _two_rates(),
        pars,
        _template([1.0], bounds=(0.0, 5.0)),
        criterion=design.DOptimal(),
        n_starts=3,
        seed=0,
        noise=0.05,
        prior_information=prior,
    )
    grid = np.linspace(0.05, 5.0, 100)
    p = prior.to_numpy()
    scores = []
    for t in grid:
        c = design.Candidate(name="g", observables=["x"], times=[float(t)])
        _, f = _fim(_two_rates(), pars, [c])
        scores.append(0.5 * (np.linalg.slogdet(f + p)[1] - np.linalg.slogdet(p)[1]))
    assert d.table.loc["c", "score"] >= max(scores) - 1e-9
    best = float(grid[int(np.argmax(scores))])
    assert float(np.asarray(d.best.times)[0]) == pytest.approx(best, abs=0.06)


def test_rescoring_scores_an_optimum_as_a_whole() -> None:
    samples = pd.DataFrame(
        {"k": np.random.default_rng(0).lognormal(np.log(K), 0.3, 16)}
    )
    a = design.Candidate(name="c", observables=["x"], times=[0.4])
    b = design.Candidate(name="b", observables=["x"], times=[3.0])
    rows = [{"template": "c", "score": 1.0}, {"template": "b", "score": 1.0}]
    eig = design.Eig(n_outer=16, seed=5)
    evaluation = _Evaluation(noise=0.05)
    out, terms = _rescored(
        _decay(),
        samples,
        [_Optimum(score=1.0, candidates=[a, b], rows=rows)],
        eig,
        evaluation=evaluation,
        templates=[a, b],
    )
    info = evaluation.information(_decay(), samples, [a, b])
    joint, se = eig.score_se(info, Allocation.whole([a, b]))
    alone, _ = eig.score_se(info, Allocation.whole([a]))
    assert out[0].score == pytest.approx(joint, rel=1e-12)
    assert joint != pytest.approx(alone)
    assert [r["se"] for r in out[0].rows] == [se, se]
    assert [r["in_sample"] for r in out[0].rows] == [1.0, 1.0]
    assert [c.name for c in out[0].candidates] == ["c", "b"]
    assert set(terms) == {"c"}


def test_joint_rescoring_scores_each_optimum_as_a_whole() -> None:
    samples = pd.DataFrame(
        {"k": np.random.default_rng(0).lognormal(np.log(K), 0.3, 16)}
    )
    a = _template([0.4])
    b = design.Candidate(
        name="b", observables=["x"], times=design.Free([3.0], (2.0, 5.0))
    )
    d = design.optimise(
        _decay(),
        samples,
        [a, b],
        criterion=design.Eig(n_outer=16, seed=3),
        n_starts=3,
        n_steps=2,
        seed=0,
        noise=0.05,
        joint=True,
    )
    assert {"se", "in_sample", "tied"} <= set(d.table.columns)
    for _, rows in d.table.groupby("optimum"):
        assert bool((rows["score"] == rows["score"].iloc[0]).all())
        assert bool((rows["tied"] == rows["tied"].iloc[0]).all())
        assert bool((rows["in_sample"] == rows["in_sample"].iloc[0]).all())
    assert not d.table.loc["c", "tied"]
    assert d.table["optimum"].to_numpy().max() >= 1  # several optima are compared
    assert d.table.groupby("optimum")["score"].first().is_monotonic_decreasing
