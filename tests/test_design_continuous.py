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
    _Run,
    _values,
    _with_values,
)
from mxlpy.design._information import _cell_hashes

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
    out = _distinct_optima(template, blocks, runs, n_failed=1)
    assert [c.name for _, c, _ in out] == ["c", "c#1"]
    assert [row["start"] for _, _, row in out] == [1, 2]
    assert [row["failed_starts"] for _, _, row in out] == [1, 1]
    assert all(c._crn_times is None for _, c, _ in out)
    np.testing.assert_allclose(
        np.asarray(out[0][1].times), _values(blocks, np.array([0.205, 0.5]))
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
