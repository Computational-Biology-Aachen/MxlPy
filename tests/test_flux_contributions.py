# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from mxlpy import KineticModelBuilder, Simulator, fns, make_protocol, plot
from mxlpy.compare import TrajectorySimilarity, trajectory_similarity
from mxlpy.types import Derived


def _reversible(s: float, x: float, k: float, km: float) -> float:
    return k * s - km * x


def _stoich(s: float) -> float:
    return -1.0 - s


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_variables({"S": 1.0, "X": 0.0, "P": 0.0})
        .add_parameters({"k1": 1.0, "km1": 3.0, "k2": 0.3, "kin": 0.2, "kd": 0.1})
        .add_reaction("vin", fns.constant, args=["kin"], stoichiometry={"S": 1})
        .add_reaction(
            "v1",
            _reversible,
            args=["S", "X", "k1", "km1"],
            stoichiometry={"S": -1, "X": 1},
        )
        .add_reaction(
            "v2",
            fns.mass_action_1s,
            args=["X", "k2"],
            stoichiometry={"X": Derived(fn=_stoich, args=["S"]), "P": 1},
        )
        .add_term(
            "t_add",
            fns.mass_action_1s,
            args=["S", "kd"],
            target="X",
            mechanism="additive",
        )
        .add_term("t_rel", fns.constant, args=["kd"], target="v1", mechanism="relative")
    )


def _simulate(model: KineticModelBuilder, t_end: float = 20) -> object:
    return Simulator(model).simulate(t_end).get_result().unwrap_or_err()


@pytest.mark.parametrize("variable", ["S", "X", "P"])
def test_contributions_sum_to_right_hand_side(variable: str) -> None:
    res = _simulate(_model())
    contributions = res.get_flux_contributions(variable)  # type: ignore[attr-defined]
    rhs = res.get_right_hand_side()[variable]  # type: ignore[attr-defined]
    np.testing.assert_allclose(contributions.sum(axis=1), rhs, rtol=1e-12, atol=1e-15)


def test_contributions_columns_and_dynamic_stoichiometry() -> None:
    res = _simulate(_model())
    contributions = res.get_flux_contributions("X")  # type: ignore[attr-defined]
    assert set(contributions.columns) == {"v1", "v2", "t_add", "t_rel"}
    s = res.variables["S"]  # type: ignore[attr-defined]
    v2 = res.fluxes["v2"]  # type: ignore[attr-defined]
    np.testing.assert_allclose(contributions["v2"], (-1.0 - s) * v2)


def test_contributions_follow_protocol_parameters() -> None:
    model = _model().add_derived("n_in", fns.twice, args=["kin"])
    model.update_reaction(
        "vin", stoichiometry={"S": Derived(fn=fns.proportional, args=["n_in", "kd"])}
    )
    protocol = make_protocol([(5, {"kin": 0.2}), (5, {"kin": 1.0})])
    res = Simulator(model).simulate_protocol(protocol).get_result().unwrap_or_err()
    contributions = res.get_flux_contributions("S", concatenated=False)
    assert len(contributions) == 2
    np.testing.assert_allclose(
        res.get_flux_contributions("S").sum(axis=1),
        res.get_right_hand_side()["S"],
        rtol=1e-12,
    )
    vin = res.get_fluxes(concatenated=False)
    np.testing.assert_allclose(contributions[0]["vin"], 2 * 0.2 * 0.1 * vin[0]["vin"])
    np.testing.assert_allclose(contributions[1]["vin"], 2 * 1.0 * 0.1 * vin[1]["vin"])


def test_contributions_unknown_variable() -> None:
    res = _simulate(_model())
    with pytest.raises(KeyError, match="not a variable"):
        res.get_flux_contributions("v1")  # type: ignore[attr-defined]


def test_plot_flux_contributions() -> None:
    res = _simulate(_model())
    fig, ax = plot.flux_contributions(res, "X")  # type: ignore[arg-type]
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["v1", "v2", "t_add", "t_rel", "net"]
    plt.close(fig)


def test_plot_flux_contributions_relative_and_threshold() -> None:
    res = _simulate(_model())
    fig, ax = plot.flux_contributions(res, "X", relative=True, threshold=0.3)  # type: ignore[arg-type]
    assert ax.get_legend_handles_labels()[1] == ["v1", "v2", "other (2)"]
    # stacks of the production side reach 1 wherever something is produced
    top = max(
        float(np.asarray(c.get_paths()[0].vertices)[:, 1].max()) for c in ax.collections
    )
    assert top == pytest.approx(1.0)
    plt.close(fig)


def test_plot_flux_contributions_protocol() -> None:
    protocol = make_protocol([(5, {"kin": 0.2}), (5, {"kin": 1.0})])
    res = Simulator(_model()).simulate_protocol(protocol).get_result().unwrap_or_err()
    fig, _ = plot.flux_contributions(
        res, "S", protocol=cast(pd.Series, protocol["kin"])
    )
    plt.close(fig)


def _frame(t: np.ndarray, scale: float) -> pd.DataFrame:
    a = np.exp(-t)
    return pd.DataFrame(
        {
            "A": a,
            "B": 2 * a + 1,
            "C": np.sin(scale * t),
            "D": np.ones_like(t),
        },
        index=t,
    )


def test_trajectory_similarity_values() -> None:
    t = np.linspace(0, 5, 50)
    sim = trajectory_similarity(_frame(t, 1.0))
    assert sim.r2.loc["A", "B"] == pytest.approx(1.0)
    assert np.isnan(sim.r2.loc["A", "D"])
    assert sim.r2.loc["D", "D"] == 1.0
    assert sim.groups(0.99) == [["A", "B"]] or sim.groups(0.99) == [["B", "A"]]
    assert abs(sim.order.index("A") - sim.order.index("B")) == 1


def test_trajectory_similarity_takes_minimum() -> None:
    t = np.linspace(0, 5, 50)
    one = trajectory_similarity(_frame(t, 0.3))
    two = trajectory_similarity(_frame(t, 2.0))
    both = trajectory_similarity([_frame(t, 0.3), _frame(t, 2.0)])
    expected = np.fmin(one.r2.loc["A", "C"], two.r2.loc["A", "C"])
    assert both.r2.loc["A", "C"] == pytest.approx(expected)


def test_trajectory_similarity_results() -> None:
    model = _model()
    res = _simulate(model)
    sim = trajectory_similarity(res, variables=["S", "X"])  # type: ignore[arg-type]
    assert list(sim.r2.index) == ["S", "X"]
    default = trajectory_similarity(res)  # type: ignore[arg-type]
    assert set(default.r2.index) == {"S", "X", "P"}
    with pytest.raises(KeyError, match="missing"):
        trajectory_similarity(res, variables=["S", "nope"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="No results"):
        trajectory_similarity([])
    with pytest.raises(ValueError, match="No results"):
        trajectory_similarity([], variables=["S"])


def test_plot_trajectory_similarity() -> None:
    t = np.linspace(0, 5, 50)
    sim = trajectory_similarity(_frame(t, 1.0))
    assert isinstance(sim, TrajectorySimilarity)
    fig, ax, _ = plot.trajectory_similarity(sim, threshold=0.99)
    assert len(ax.patches) == 2  # (A, B) and (B, A)
    plt.close(fig)
    fig, _, _ = plot.trajectory_similarity([_frame(t, 1.0)], variables=["A", "C"])
    plt.close(fig)
    with pytest.raises(ValueError, match="only be given with results"):
        plot.trajectory_similarity(sim, variables=["A"])


def test_contributions_normalise_and_time_dependent_stoichiometry() -> None:
    model = _model()
    model.update_reaction(
        "vin", stoichiometry={"S": Derived(fn=fns.proportional, args=["time", "kd"])}
    )
    res = _simulate(model)
    contributions = res.get_flux_contributions("S")  # type: ignore[attr-defined]
    time = contributions.index.to_numpy(dtype=float)
    np.testing.assert_allclose(contributions["vin"], 0.1 * time * 0.2)
    np.testing.assert_allclose(
        contributions.sum(axis=1),
        res.get_right_hand_side()["S"],  # type: ignore[attr-defined]
        rtol=1e-12,
    )
    halved = res.get_flux_contributions("S", normalise=2.0)  # type: ignore[attr-defined]
    np.testing.assert_allclose(halved, contributions / 2.0)


def test_scaled_producers_and_consumers_follow_dynamic_stoichiometry() -> None:
    res = _simulate(_model())
    contributions = res.get_flux_contributions("X")  # type: ignore[attr-defined]
    consumers = res.get_consumers("X", scaled=True)  # type: ignore[attr-defined]
    np.testing.assert_allclose(consumers["v2"], -contributions["v2"])
    producers = res.get_producers("X", scaled=True)  # type: ignore[attr-defined]
    np.testing.assert_allclose(producers["v1"], contributions["v1"])


def test_trajectory_similarity_skips_missing_values_pairwise() -> None:
    t = np.linspace(0, 5, 50)
    first = pd.DataFrame({"A": np.exp(-t), "C": np.sin(t)}, index=t)
    first.iloc[3, 0] = np.nan
    second = pd.DataFrame({"A": np.exp(-t), "C": 3 * np.exp(-t)}, index=t)
    single = trajectory_similarity(first)
    assert np.isfinite(single.r2.loc["A", "C"])
    both = trajectory_similarity([first, second])
    assert both.r2.loc["A", "C"] == pytest.approx(single.r2.loc["A", "C"])
    assert both.r2.loc["A", "C"] < 0.9
    failed = first.assign(A=np.nan)
    with pytest.raises(ValueError, match="without any finite value"):
        trajectory_similarity(failed)
