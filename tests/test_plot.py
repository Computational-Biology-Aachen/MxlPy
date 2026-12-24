# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mxlpy.fit import AugmentedFit
from mxlpy.plot import (
    add_grid,
    bars,
    correction,
    grid_layout,
    heatmap,
    heatmap_from_2d_idx,
    heatmaps_from_2d_idx,
    line_autogrouped,
    line_mean_std,
    lines,
    lines_grouped,
    lines_mean_std_from_2d_idx,
    network,
    rotate_xlabels,
    two_axes,
    violins,
    violins_from_2d_idx,
)
from tests.models import m_2v_1p_1d_1r, m_2v_2p_2d_2r


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "A": [1.0, 2.0, 3.0, 4.0, 5.0],
            "B": [2.0, 3.0, 4.0, 5.0, 6.0],
            "C": [3.0, 4.0, 5.0, 6.0, 7.0],
        },
        index=pd.Index([0.0, 1.0, 2.0, 3.0, 4.0], name="time"),
    )


@pytest.fixture
def sample_series() -> pd.Series:
    return pd.Series(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        index=pd.Index([0.0, 1.0, 2.0, 3.0, 4.0], name="time"),
        name="value",
    )


@pytest.fixture
def multiindex_dataframe() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [
            [0.1, 0.2, 0.3],  # First level
            [0.0, 1.0, 2.0, 3.0],  # Second level
        ],
        names=["parameter", "time"],
    )
    rng = np.random.default_rng()
    return pd.DataFrame(
        {
            "A": rng.random(12),
            "B": rng.random(12),
            "C": rng.random(12),
        },
        index=index,
    )


def test_add_grid() -> None:
    fig, ax = plt.subplots()
    result = add_grid(ax)
    assert isinstance(result, Axes)
    # Check if grid lines are visible instead of using internal attributes
    assert ax.xaxis.get_gridlines()[0].get_visible()
    plt.close(fig)


def test_bars(sample_dataframe: pd.DataFrame) -> None:
    fig, ax = bars(sample_dataframe)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    # SeabornBarPlot no longer creates one patch per data point, just check some patches exist
    assert len(ax.patches) > 0
    plt.close(fig)


def test_bars_autogrouped() -> None:
    # FIXME: implement this
    assert True


def test_bars_grouped() -> None:
    # FIXME: implement this
    assert True


def test_context() -> None:
    # FIXME: implement this
    assert True


def test_grid_labels() -> None:
    # FIXME: implement this
    assert True


def test_grid_layout() -> None:
    fig, axs = grid_layout(5)
    assert isinstance(fig, Figure)
    assert len(axs) >= 5
    for ax in axs:
        assert isinstance(ax, Axes)
    plt.close(fig)


def test_heatmap(sample_dataframe: pd.DataFrame) -> None:
    fig, ax, hm = heatmap(sample_dataframe)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert ax.collections[0] == hm
    plt.close(fig)


def test_heatmap_annotated(sample_dataframe: pd.DataFrame) -> None:
    fig, ax, hm = heatmap(sample_dataframe, annotate=True)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert ax.collections[0] == hm
    assert len(ax.texts) == len(sample_dataframe.index) * len(sample_dataframe.columns)
    plt.close(fig)


def test_heatmap_from_2d_idx(multiindex_dataframe: pd.DataFrame) -> None:
    fig, ax, qm = heatmap_from_2d_idx(multiindex_dataframe, "A")
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(ax.collections) >= 1  # For the heatmap
    plt.close(fig)


def test_heatmap_from_2d_idx_labels_match_ticks() -> None:
    idx = pd.MultiIndex.from_product([[1.0, 2.0], [3.0, 4.0, 5.0]], names=["a", "b"])
    _, ax, _ = heatmap_from_2d_idx(pd.DataFrame({"v": range(6)}, index=idx), "v")
    assert ax.get_xlabel() == "a"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1.00", "2.00"]
    assert ax.get_ylabel() == "b"


def test_heatmaps_from_2d_idx(multiindex_dataframe: pd.DataFrame) -> None:
    fig, axs = heatmaps_from_2d_idx(multiindex_dataframe)
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_line_autogrouped(sample_dataframe: pd.DataFrame) -> None:
    fig, axs = line_autogrouped(sample_dataframe)
    assert isinstance(fig, Figure)
    for ax in axs:
        assert isinstance(ax, Axes)
    plt.close(fig)


def test_line_mean_std(sample_dataframe: pd.DataFrame) -> None:
    fig, ax = line_mean_std(sample_dataframe)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(ax.lines) == 1
    assert len(ax.collections) == 1  # For the fill_between
    plt.close(fig)


def test_lines() -> None:
    # FIXME: implement this
    assert True


def test_lines_grouped(sample_dataframe: pd.DataFrame) -> None:
    dfs = [sample_dataframe[col] for col in sample_dataframe.columns]
    fig, axs = lines_grouped(dfs)
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_lines_mean_std_from_2d_idx(multiindex_dataframe: pd.DataFrame) -> None:
    fig, ax = lines_mean_std_from_2d_idx(multiindex_dataframe)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(ax.lines) == len(multiindex_dataframe.columns)
    assert len(ax.collections) == len(
        multiindex_dataframe.columns
    )  # For the fill_between
    plt.close(fig)


def test_lines_with_dataframe(sample_dataframe: pd.DataFrame) -> None:
    fig, ax = lines(sample_dataframe)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(ax.lines) == len(sample_dataframe.columns)
    plt.close(fig)


def test_lines_with_series(sample_series: pd.Series) -> None:
    fig, ax = lines(sample_series)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(ax.lines) == 1
    plt.close(fig)


def test_one_axes() -> None:
    # FIXME: implement this
    assert True


def test_relative_label_distribution() -> None:
    # FIXME: implement this
    assert True


def test_reset_prop_cycle() -> None:
    # FIXME: implement this
    assert True


def test_rotate_xlabels() -> None:
    fig, ax = plt.subplots()
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["A", "B", "C"])
    result = rotate_xlabels(ax, rotation=45, ha="right")
    assert isinstance(result, Axes)
    for label in ax.get_xticklabels():
        assert label.get_rotation() == 45
        assert label.get_horizontalalignment() == "right"
    plt.close(fig)


def test_shade_protocol() -> None:
    # FIXME: implement this
    assert True


def test_show() -> None:
    # FIXME: implement this
    assert True


def test_trajectories_2d() -> None:
    # FIXME: implement this
    assert True


def test_two_axes() -> None:
    fig, axs = two_axes()
    assert len(axs) == 2
    for ax in axs:
        assert isinstance(ax, Axes)
    plt.close(fig)


def test_violins(sample_dataframe: pd.DataFrame) -> None:
    fig, ax = violins(sample_dataframe)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert len(ax.collections) > 0  # For the violins
    plt.close(fig)


def test_violins_from_2d_idx(multiindex_dataframe: pd.DataFrame) -> None:
    fig, axs = violins_from_2d_idx(multiindex_dataframe)
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_network() -> None:
    fig, ax = network(m_2v_2p_2d_2r())
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    plt.close(fig)


def test_network_with_cofactors() -> None:
    fig, ax = network(m_2v_2p_2d_2r(), cofactors=["v1"])
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    plt.close(fig)


def test_network_with_existing_ax() -> None:
    _fig0, ax0 = plt.subplots()
    fig, ax = network(m_2v_1p_1d_1r(), ax=ax0)
    assert ax is ax0
    plt.close(fig)


def test_profile_likelihood() -> None:
    from mxlpy import KineticModelBuilder, fit, fns, identify  # noqa: PLC0415
    from mxlpy.plot import profile_likelihood  # noqa: PLC0415

    model = (
        KineticModelBuilder()
        .add_parameters({"p": 3.0, "k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("vin", fns.constant, args=["p"], stoichiometry={"x": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
        )
    )
    profiles = identify.profile_likelihood(
        model,
        pd.Series({"x": 2.0}),
        {"p": 2.0, "k": 1.0},
        loss_fn=fit.GaussianNll(1.0),
        transform={"k": "log"},
        bounds={"p": (0.1, 10.0)},  # flat, so k spans six decades
        parallel=False,
    )
    fig, axs = profile_likelihood(profiles)
    assert isinstance(fig, Figure)
    axes = list(axs)
    assert axes[0].get_xlabel() == "p"
    assert axes[1].get_xscale() == "log"
    plt.close(fig)


def test_identifiability_test() -> None:
    from mxlpy import KineticModelBuilder, fit, fns, identify  # noqa: PLC0415
    from mxlpy.plot import identifiability_test  # noqa: PLC0415

    model = (
        KineticModelBuilder()
        .add_parameters({"p": 3.0, "k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("vin", fns.constant, args=["p"], stoichiometry={"x": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
        )
    )
    test = identify.identifiability_test(
        model,
        pd.Series({"x": 2.0}),
        {"p": 2.5, "k": 1.0},
        loss_fn=fit.GaussianNll(1.0),
        n_starts=3,
        parallel=False,
    )
    fig, axs = identifiability_test(test)
    assert len(axs) == 2
    assert list(axs)[1].get_title() == "flat direction found"
    plt.close(fig)


def test_optima_path() -> None:
    from mxlpy import KineticModelBuilder, fit, fns, identify  # noqa: PLC0415
    from mxlpy.plot import optima_path  # noqa: PLC0415

    model = (
        KineticModelBuilder()
        .add_parameters({"p": 3.0, "k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("vin", fns.constant, args=["p"], stoichiometry={"x": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
        )
    )
    path = identify.optima_path(
        model,
        pd.Series({"x": 2.0}),
        {"p": 1.0, "k": 0.5},
        {"p": 4.0, "k": 2.0},
        loss_fn=fit.GaussianNll(1.0),
        n_images=5,
        transform={"p": "log"},
        parallel=False,
    )
    fig, axs = optima_path(path)
    ax1, ax2 = list(axs)
    assert ax1.get_title().startswith("connected, barrier")
    _, labels = ax2.get_legend_handles_labels()
    assert labels == ["log10(p)", "k (relative)"]
    plt.close(fig)


def test_correction_legend_with_several_data_sets_on_a_grid() -> None:
    # Regression: with more than one row of axes, `axs[0]` was a row of axes,
    # so the legend call raised for every result with several data sets
    terms = ["a", "b", "c", "d"]
    index = pd.MultiIndex.from_product([["ds1", "ds2"], [0.0, 1.0, 2.0]])
    res = SimpleNamespace(
        correction=pd.DataFrame(
            np.arange(len(index) * len(terms), dtype=float).reshape(len(index), -1),
            index=index,
            columns=terms,
        ),
        scales=dict.fromkeys(terms, 2.0),
    )
    fig, axs = correction(cast(AugmentedFit, res), n_cols=3)
    legend = next(iter(axs)).get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["ds1", "ds2"]
    plt.close(fig)
