# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Plotting Utilities Module.

This module provides functions and classes for creating various plots and visualizations
for metabolic models. It includes functionality for plotting heatmaps, time courses,
and parameter scans.

Functions:
    plot_heatmap: Plot a heatmap of the given data.
    plot_time_course: Plot a time course of the given data.
    plot_parameter_scan: Plot a parameter scan of the given data.
    plot_3d_surface: Plot a 3D surface of the given data.
    plot_3d_scatter: Plot a 3D scatter plot of the given data.
    plot_label_distribution: Plot the distribution of labels in the given data.
    plot_linear_label_distribution: Plot the distribution of linear labels in the given
        data.
    plot_label_correlation: Plot the correlation between labels in the given data.
"""

from __future__ import annotations

import contextlib
import itertools as it
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import networkx as nx
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import (
    LogNorm,
    Normalize,
    SymLogNorm,
    colorConverter,  # type: ignore
)
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d import Axes3D
from wadler_lindig import pformat

from mxlpy.label_map import LabelMapper
from mxlpy.types import Derived

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Sequence

    from matplotlib.collections import QuadMesh
    from numpy.typing import NDArray

    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy.compare import TrajectorySimilarity
    from mxlpy.design import Design
    from mxlpy.fit import AugmentedFit
    from mxlpy.identify import (
        IdentifiabilityTest,
        OptimaPath,
        PredictionBand,
        PredictionProfile,
        ProfileLikelihood,
        ProfileLikelihood2D,
        ProfileWisePrediction,
        ValidationProfile,
    )
    from mxlpy.linear_label_map import LinearLabelMapper
    from mxlpy.select import (
        Adequacy,
        ConditionSpecific,
        InformationCriterion,
        Selection,
    )
    from mxlpy.simulation import OdeSimulation, Simulation
    from mxlpy.types import Array, ArrayLike


__all__ = [
    "Axs",
    "Color",
    "FigAx",
    "FigAxs",
    "Linestyle",
    "RGB",
    "RGBA",
    "add_grid",
    "adequacy",
    "bars",
    "bars_autogrouped",
    "bars_grouped",
    "condition_specific_path",
    "confidence_sets",
    "context",
    "correction",
    "design_scores",
    "flux_contributions",
    "grid_labels",
    "grid_layout",
    "heatmap",
    "heatmap_from_2d_idx",
    "heatmaps_from_2d_idx",
    "identifiability_test",
    "line_autogrouped",
    "line_mean_std",
    "lines",
    "lines_grouped",
    "lines_mean_std_from_2d_idx",
    "model_selection",
    "network",
    "one_axes",
    "optima_path",
    "prediction_band",
    "prediction_profile",
    "profile_likelihood",
    "profile_likelihood_2d",
    "relative_label_distribution",
    "reset_prop_cycle",
    "rotate_xlabels",
    "shade_protocol",
    "show",
    "trajectories_2d",
    "trajectory_similarity",
    "two_axes",
    "violins",
    "violins_from_2d_idx",
]


@dataclass
class Axs:
    """Convenience container  axes."""

    axs: NDArray[np.object_]

    def __iter__(self) -> Iterator[Axes]:
        """Get flat axes."""
        yield from cast(list[Axes], self.axs.flatten())

    def __len__(self) -> int:
        """Length of axes."""
        return len(self.axs.flatten())

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    @overload
    def __getitem__(self, row_col: int) -> Axes: ...

    @overload
    def __getitem__(self, row_col: slice) -> NDArray[np.object_]: ...

    @overload
    def __getitem__(self, row_col: tuple[int, int]) -> Axes: ...

    @overload
    def __getitem__(self, row_col: tuple[slice, int]) -> NDArray[np.object_]: ...

    @overload
    def __getitem__(self, row_col: tuple[int, slice]) -> NDArray[np.object_]: ...

    def __getitem__(
        self, row_col: int | slice | tuple[int | slice, int | slice]
    ) -> Axes | NDArray[np.object_]:
        """Get Axes or Array of Axes."""
        return cast(Axes, self.axs[row_col])


type FigAx = tuple[Figure, Axes]
type FigAxs = tuple[Figure, Axs]

type Linestyle = Literal[
    "solid",
    "dotted",
    "dashed",
    "dashdot",
]


type RGB = tuple[float, float, float]
type RGBA = tuple[float, float, float, float]
type Color = str | RGB | RGBA


##########################################################################
# Helpers
##########################################################################


def _relative_luminance(color: Array) -> float:
    """Calculate the relative luminance of a color."""
    rgb = colorConverter.to_rgba_array(color)[:, :3]

    # If RsRGB <= 0.03928 then R = RsRGB/12.92 else R = ((RsRGB+0.055)/1.055) ^ 2.4
    rsrgb = np.where(
        rgb <= 0.03928,  # noqa: PLR2004
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )

    # L = 0.2126 * R + 0.7152 * G + 0.0722 * B
    return np.matmul(rsrgb, [0.2126, 0.7152, 0.0722])[0]


def _get_norm(vmin: float, vmax: float) -> Normalize:
    """Get a suitable normalization object for the given data.

    Uses a logarithmic scale for values greater than 1000 or less than -1000,
    a symmetrical logarithmic scale for values less than or equal to 0,
    and a linear scale for all other values.

    Parameters
    ----------
    vmin
        Minimum value of the data.
    vmax
        Maximum value of the data.

    Returns
    -------
    Normalize
        A normalization object for the given data.

    """
    if vmax < 1000 and vmin > -1000:  # noqa: PLR2004
        norm = Normalize(vmin=vmin, vmax=vmax)
    elif vmin <= 0:
        norm = SymLogNorm(linthresh=1, vmin=vmin, vmax=vmax, base=10)
    else:
        norm = LogNorm(vmin=vmin, vmax=vmax)
    return norm


def _norm(df: pd.DataFrame) -> Normalize:
    """Get a normalization object for the given data."""
    vmin = df.min().min()
    vmax = df.max().max()
    return _get_norm(vmin, vmax)


def _norm_with_zero_center(df: pd.DataFrame) -> Normalize:
    """Get a normalization object with zero-centered values for the given data."""
    v = max(abs(df.min().min()), abs(df.max().max()))
    return _get_norm(vmin=-v, vmax=v)


def _partition_by_order_of_magnitude(s: pd.Series) -> list[list[str]]:
    """Partition a series into groups based on the order of magnitude of the values."""
    return [
        i.to_list()
        for i in s.abs()
        .apply(np.log10)
        .apply(np.floor)
        .to_frame(name=0)
        .groupby(0)[0]
        .groups.values()  # type: ignore
    ]


def _combine_small_groups(
    groups: list[list[str]], min_group_size: int
) -> list[list[str]]:
    """Combine smaller groups."""
    result = []
    current_group = groups[0]

    for next_group in groups[1:]:
        if len(current_group) < min_group_size:
            current_group.extend(next_group)
        else:
            result.append(current_group)
            current_group = next_group

    # Last group
    if len(current_group) < min_group_size:
        result[-1].extend(current_group)
    else:
        result.append(current_group)
    return result


def _split_large_groups[T](groups: list[list[T]], max_size: int) -> list[list[T]]:
    """Split groups larger than the given size into smaller groups."""
    return list(
        it.chain(
            *(
                (
                    [group]
                    if len(group) < max_size
                    else [  # type: ignore
                        list(i)
                        for i in np.array_split(group, math.ceil(len(group) / max_size))  # type: ignore
                    ]
                )
                for group in groups
            )
        )
    )  # type: ignore


def _default_color(ax: Axes, color: Color | None) -> Color:
    """Get a default color for the given axis."""
    return f"C{len(ax.lines)}" if color is None else color


def _default_labels(
    ax: Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zlabel: str | None = None,
) -> None:
    """Set default labels for the given axis.

    Parameters
    ----------
    ax
        matplotlib Axes
    xlabel
        Label for the x-axis.
    ylabel
        Label for the y-axis.
    zlabel
        Label for the z-axis.

    """
    ax.set_xlabel("Add a label / unit" if xlabel is None else xlabel)
    ax.set_ylabel("Add a label / unit" if ylabel is None else ylabel)
    if isinstance(ax, Axes3D):
        ax.set_zlabel("Add a label / unit" if zlabel is None else zlabel)


def _annotate_colormap(
    df: pd.DataFrame,
    ax: Axes,
    sci_annotation_bounds: tuple[float, float],
    annotation_style: str,
    hm: QuadMesh,
) -> None:
    """Annotate a heatmap with the values of the data.

    Parameters
    ----------
    df
        Dataframe to annotate.
    ax
        Axes to annotate.
    sci_annotation_bounds
        Bounds for scientific notation.
    annotation_style
        Style for the annotations.
    hm
        QuadMesh object of the heatmap.

    """
    hm.update_scalarmappable()  # So that get_facecolor is an array
    xpos, ypos = np.meshgrid(
        np.arange(len(df.columns)),
        np.arange(len(df.index)),
    )
    for x, y, val, color in zip(
        xpos.flat,
        ypos.flat,
        hm.get_array().flat,  # type: ignore
        hm.get_facecolor(),
        strict=True,
    ):
        val_text = (
            f"{val:.{annotation_style}}"
            if sci_annotation_bounds[0] < abs(val) <= sci_annotation_bounds[1]
            else f"{val:.0e}"
        )
        ax.text(
            x + 0.5,
            y + 0.5,
            val_text,
            ha="center",
            va="center",
            color="black" if _relative_luminance(color) > 0.45 else "white",  # type: ignore  # noqa: PLR2004
        )


def add_grid(ax: Axes) -> Axes:
    """Add a grid to the given axis.

    Parameters
    ----------
    ax
        Axis to add the grid to.

    Returns
    -------
    Axes
        The axis with the grid added.

    """
    ax.grid(visible=True)
    ax.set_axisbelow(b=True)
    return ax


def grid_labels(
    axs: Axs,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    """Apply labels to left and bottom axes.

    Parameters
    ----------
    axs
        Grid of axes to label.
    xlabel
        Label for the x-axis on the bottom row.
    ylabel
        Label for the y-axis on the left column.

    """
    for ax in axs[-1, :]:
        ax.set_xlabel(xlabel)
    for ax in axs[:, 0]:
        ax.set_ylabel(ylabel)


def rotate_xlabels(
    ax: Axes,
    rotation: float = 45,
    ha: Literal["left", "center", "right"] = "right",
) -> Axes:
    """Rotate the x-axis labels of the given axis.

    Parameters
    ----------
    ax
        Axis to rotate the labels of.
    rotation
        Rotation angle in degrees (default: 45).
    ha
        Horizontal alignment of the labels (default

    Returns
    -------
        Axes object for object chaining

    """
    for label in ax.get_xticklabels():
        label.set_rotation(rotation)
        label.set_horizontalalignment(ha)
    return ax


def show(fig: Figure | None = None) -> None:
    """Show the given figure or the current figure.

    Parameters
    ----------
    fig
        Figure to show.

    """
    if fig is None:
        plt.show()
    else:
        fig.show()


def reset_prop_cycle(ax: Axes) -> None:
    """Reset the property cycle of the given axis.

    Parameters
    ----------
    ax
        Axis to reset the property cycle of.

    """
    ax.set_prop_cycle(plt.rcParams["axes.prop_cycle"])


@contextlib.contextmanager
def context(
    colors: list[str] | None = None,
    linewidth: float | None = None,
    linestyle: Linestyle | None = None,
    rc: dict[str, Any] | None = None,
) -> Generator[None, None, None]:
    """Context manager to set the defaults for plots.

    Parameters
    ----------
    colors
        colors to use for the plot.
    linewidth
        line width to use for the plot.
    linestyle
        line style to use for the plot.
    rc
        additional keyword arguments to pass to the rc context.

    """
    rc = {} if rc is None else rc

    if colors is not None:
        rc["axes.prop_cycle"] = cycler(color=colors)

    if linewidth is not None:
        rc["lines.linewidth"] = linewidth

    if linestyle is not None:
        rc["lines.linestyle"] = linestyle

    with plt.rc_context(rc):
        yield


##########################################################################
# General plot layout
##########################################################################


def _default_fig_ax(
    *,
    ax: Axes | None,
    grid: bool,
    figsize: tuple[float, float] | None = None,
) -> FigAx:
    """Create a figure and axes if none are provided.

    Parameters
    ----------
    ax
        Axis to use for the plot.
    grid
        Whether to add a grid to the plot.
    figsize
        Size of the figure (default: None).

    Returns
    -------
        Figure and Axes objects for the plot.

    """
    if ax is None:
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)
    else:
        fig = cast(Figure, ax.get_figure())

    if grid:
        add_grid(ax)
    return fig, ax


def _default_fig_axs(
    *,
    ncols: int,
    nrows: int,
    figsize: tuple[float, float] | None,
    grid: bool,
    sharex: bool,
    sharey: bool,
) -> FigAxs:
    """Create a figure and multiple axes if none are provided.

    Parameters
    ----------
    axs
        Axes to use for the plot.
    ncols
        Number of columns for the plot.
    nrows
        Number of rows for the plot.
    figsize
        Size of the figure (default: None).
    grid
        Whether to add a grid to the plot.
    sharex
        Whether to share the x-axis between the axes.
    sharey
        Whether to share the y-axis between the axes.

    Returns
    -------
        Figure and Axes objects for the plot.

    """
    fig, axs_array = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        sharex=sharex,
        sharey=sharey,
        figsize=figsize,
        squeeze=False,
        layout="constrained",
    )
    axs = Axs(axs_array)

    if grid:
        for ax in axs:
            add_grid(ax)
    return fig, axs


def one_axes(
    *,
    figsize: tuple[float, float] | None = None,
    grid: bool = False,
) -> FigAx:
    """Create a figure with one axis.

    Parameters
    ----------
    figsize
        Size of the figure.
    grid
        Whether to add a grid.

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    return _default_fig_ax(
        ax=None,
        grid=grid,
        figsize=figsize,
    )


def two_axes(
    *,
    figsize: tuple[float, float] | None = None,
    sharex: bool = True,
    sharey: bool = False,
    grid: bool = False,
) -> FigAxs:
    """Create a figure with two axes.

    Parameters
    ----------
    figsize
        Size of the figure.
    sharex
        Whether to share the x-axis between axes.
    sharey
        Whether to share the y-axis between axes.
    grid
        Whether to add a grid.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    return _default_fig_axs(
        ncols=2,
        nrows=1,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        grid=grid,
    )


def grid_layout(
    n_groups: int,
    *,
    n_cols: int = 2,
    col_width: float = 3,
    row_height: float = 2.5,
    sharex: bool = True,
    sharey: bool = False,
    grid: bool = True,
) -> FigAxs:
    """Create a grid layout for the given number of groups.

    Parameters
    ----------
    n_groups
        Number of subplot groups.
    n_cols
        Number of columns in the grid.
    col_width
        Width of each column in inches.
    row_height
        Height of each row in inches.
    sharex
        Whether to share the x-axis between axes.
    sharey
        Whether to share the y-axis between axes.
    grid
        Whether to add a grid to each axis.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    n_cols = min(n_groups, n_cols)
    n_rows = math.ceil(n_groups / n_cols)
    figsize = (n_cols * col_width, n_rows * row_height)

    fig, axs = _default_fig_axs(
        ncols=n_cols,
        nrows=n_rows,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        grid=grid,
    )

    # Disable unused plots by default
    axsl = list(axs)
    for i in range(n_groups, len(axs)):
        axsl[i].set_visible(False)
    return fig, axs


##########################################################################
# Plots
##########################################################################


def bars(
    x: pd.Series | pd.DataFrame,
    *,
    ax: Axes | None = None,
    grid: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> FigAx:
    """Plot bars from a Series or DataFrame.

    Parameters
    ----------
    x
        Data to plot.
    ax
        Axis to plot on. Created if None.
    grid
        Whether to add a grid.
    xlabel
        Label for the x-axis.
    ylabel
        Label for the y-axis.

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    import seaborn as sns  # noqa: PLC0415  # ~100 MB, only needed here and in violins

    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    sns.barplot(data=cast(pd.DataFrame, x), ax=ax)

    if xlabel is None:
        xlabel = x.index.name if x.index.name is not None else ""  # type: ignore
    _default_labels(ax, xlabel=xlabel, ylabel=ylabel)
    if isinstance(x, pd.DataFrame):
        ax.legend(x.columns)
    return fig, ax


def bars_grouped(
    groups: list[pd.DataFrame] | list[pd.Series],
    *,
    n_cols: int = 2,
    col_width: float = 3,
    row_height: float = 4,
    sharey: bool = False,
    grid: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> FigAxs:
    """Plot multiple groups of bars on separate axes.

    Parameters
    ----------
    groups
        List of DataFrames or Series, one per subplot.
    n_cols
        Number of columns in the grid.
    col_width
        Width of each column in inches.
    row_height
        Height of each row in inches.
    sharey
        Whether to share the y-axis between axes.
    grid
        Whether to add a grid.
    xlabel
        Label for the x-axis.
    ylabel
        Label for the y-axis.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    fig, axs = grid_layout(
        len(groups),
        n_cols=n_cols,
        col_width=col_width,
        row_height=row_height,
        sharex=False,
        sharey=sharey,
        grid=grid,
    )

    for group, ax in zip(
        groups,
        axs,
        strict=False,
    ):
        bars(
            group,
            ax=ax,
            grid=grid,
            xlabel=xlabel,
            ylabel=ylabel,
        )

    return fig, axs


def bars_autogrouped(
    s: pd.Series | pd.DataFrame,
    *,
    n_cols: int = 2,
    col_width: float = 4,
    row_height: float = 3,
    min_group_size: int = 1,
    max_group_size: int = 6,
    grid: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> FigAxs:
    """Plot bars from a Series or DataFrame grouped by order of magnitude.

    Parameters
    ----------
    s
        Data to plot.
    n_cols
        Number of columns in the grid.
    col_width
        Width of each column in inches.
    row_height
        Height of each row in inches.
    min_group_size
        Minimum number of items per group.
    max_group_size
        Maximum number of items per group.
    grid
        Whether to add a grid.
    xlabel
        Label for the x-axis.
    ylabel
        Label for the y-axis.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    group_names = (
        _partition_by_order_of_magnitude(s)
        if isinstance(s, pd.Series)
        else _partition_by_order_of_magnitude(s.max())
    )
    group_names = _combine_small_groups(group_names, min_group_size=min_group_size)
    group_names = _split_large_groups(group_names, max_size=max_group_size)

    groups: list[pd.Series] | list[pd.DataFrame] = (
        [s.loc[group] for group in group_names]
        if isinstance(s, pd.Series)
        else [s.loc[:, group] for group in group_names]
    )

    return bars_grouped(
        groups,
        n_cols=n_cols,
        col_width=col_width,
        row_height=row_height,
        grid=grid,
        xlabel=xlabel,
        ylabel=ylabel,
    )


def lines(
    x: pd.DataFrame | pd.Series,
    *,
    ax: Axes | None = None,
    alpha: float = 1.0,
    color: Color | list[Color] | None = None,
    grid: bool = True,
    legend: bool = True,
    linewidth: float | None = None,
    linestyle: Linestyle | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> FigAx:
    """Plot multiple lines on the same axis.

    Parameters
    ----------
    x
        Data to plot.
    ax
        Axis to plot on. Created if None.
    alpha
        Opacity of the lines.
    color
        Color or list of colors for the lines.
    grid
        Whether to add a grid.
    legend
        Whether to show a legend.
    linewidth
        Width of the lines.
    linestyle
        Style of the lines.
    xlabel
        Label for the x-axis.
    ylabel
        Label for the y-axis.

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    _lines = ax.plot(
        x.index,
        x,
        alpha=alpha,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
    )
    _default_labels(
        ax,
        xlabel=x.index.name if xlabel is None else xlabel,  # type: ignore
        ylabel=ylabel,
    )
    if legend:
        names = x.columns if isinstance(x, pd.DataFrame) else [str(x.name)]
        for line, name in zip(_lines, names, strict=True):
            line.set_label(name)
        ax.legend()
    return fig, ax


def _repeat_color_if_necessary(
    color: list[list[Color]] | Color | None, n: int
) -> Iterable[list[Color] | Color | None]:
    return [color] * n if not isinstance(color, list) else color


def lines_grouped(
    groups: list[pd.DataFrame] | list[pd.Series],
    *,
    n_cols: int = 2,
    col_width: float = 3,
    row_height: float = 4,
    sharex: bool = True,
    sharey: bool = False,
    grid: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
    color: Color | list[list[Color]] | None = None,
    linewidth: float | None = None,
    linestyle: Linestyle | None = None,
) -> FigAxs:
    """Plot multiple groups of lines on separate axes.

    Parameters
    ----------
    groups
        List of DataFrames or Series, one per subplot.
    n_cols
        Number of columns in the grid.
    col_width
        Width of each column in inches.
    row_height
        Height of each row in inches.
    sharex
        Whether to share the x-axis between axes.
    sharey
        Whether to share the y-axis between axes.
    grid
        Whether to add a grid.
    xlabel
        Label for the x-axis.
    ylabel
        Label for the y-axis.
    color
        Color or nested list of colors per group.
    linewidth
        Width of the lines.
    linestyle
        Style of the lines.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    fig, axs = grid_layout(
        len(groups),
        n_cols=n_cols,
        col_width=col_width,
        row_height=row_height,
        sharex=sharex,
        sharey=sharey,
        grid=grid,
    )

    for group, ax, color_ in zip(
        groups,
        axs,
        _repeat_color_if_necessary(color, n=len(groups)),
        strict=False,
    ):
        lines(
            group,
            ax=ax,
            grid=grid,
            color=color_,
            linewidth=linewidth,
            linestyle=linestyle,
            xlabel=xlabel,
            ylabel=ylabel,
        )

    return fig, axs


def line_autogrouped(
    s: pd.Series | pd.DataFrame,
    *,
    n_cols: int = 2,
    col_width: float = 4,
    row_height: float = 3,
    min_group_size: int = 1,
    max_group_size: int = 6,
    grid: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
    color: Color | list[list[Color]] | None = None,
    linewidth: float | None = None,
    linestyle: Linestyle | None = None,
) -> FigAxs:
    """Plot lines from a Series or DataFrame grouped by order of magnitude.

    Parameters
    ----------
    s
        Data to plot.
    n_cols
        Number of columns in the grid.
    col_width
        Width of each column in inches.
    row_height
        Height of each row in inches.
    min_group_size
        Minimum number of items per group.
    max_group_size
        Maximum number of items per group.
    grid
        Whether to add a grid.
    xlabel
        Label for the x-axis.
    ylabel
        Label for the y-axis.
    color
        Color or nested list of colors per group.
    linewidth
        Width of the lines.
    linestyle
        Style of the lines.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    group_names = (
        _partition_by_order_of_magnitude(s)
        if isinstance(s, pd.Series)
        else _partition_by_order_of_magnitude(s.max())
    )
    group_names = _combine_small_groups(group_names, min_group_size=min_group_size)
    group_names = _split_large_groups(group_names, max_size=max_group_size)

    groups: list[pd.Series] | list[pd.DataFrame] = (
        [s.loc[group] for group in group_names]
        if isinstance(s, pd.Series)
        else [s.loc[:, group] for group in group_names]
    )

    return lines_grouped(
        groups,
        n_cols=n_cols,
        col_width=col_width,
        row_height=row_height,
        grid=grid,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        xlabel=xlabel,
        ylabel=ylabel,
    )


def line_mean_std(
    df: pd.DataFrame,
    *,
    label: str | None = None,
    ax: Axes | None = None,
    color: Color | None = None,
    linewidth: float | None = None,
    linestyle: Linestyle | None = None,
    alpha: float = 0.2,
    grid: bool = True,
) -> FigAx:
    """Plot the mean and standard deviation using a line and fill.

    Parameters
    ----------
    df
        DataFrame where rows are time points and columns are replicates.
    label
        Label for the line in the legend.
    ax
        Axis to plot on. Created if None.
    color
        Color of the line and fill.
    linewidth
        Width of the mean line.
    linestyle
        Style of the mean line.
    alpha
        Opacity of the standard deviation fill.
    grid
        Whether to add a grid.

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    color = _default_color(ax=ax, color=color)

    mean = df.mean(axis=1)
    std = df.std(axis=1)
    ax.plot(
        mean.index,
        mean,
        color=color,
        label=label,
        linewidth=linewidth,
        linestyle=linestyle,
    )
    ax.fill_between(
        df.index,
        mean - std,
        mean + std,
        color=color,
        alpha=alpha,
    )
    _default_labels(
        ax,
        xlabel=df.index.name,  # type: ignore
        ylabel=None,
    )
    return fig, ax


def lines_mean_std_from_2d_idx(
    df: pd.DataFrame,
    *,
    names: list[str] | None = None,
    ax: Axes | None = None,
    alpha: float = 0.2,
    grid: bool = True,
    color: Color | None = None,
    linewidth: float | None = None,
    linestyle: Linestyle | None = None,
) -> FigAx:
    """Plot the mean and standard deviation of a 2D indexed dataframe.

    Parameters
    ----------
    df
        DataFrame with a two-level MultiIndex.
    names
        Column names to plot. Defaults to all columns.
    ax
        Axis to plot on. Created if None.
    alpha
        Opacity of the standard deviation fill.
    grid
        Whether to add a grid.
    color
        Color of the lines.
    linewidth
        Width of the lines.
    linestyle
        Style of the lines.

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    if len(cast(pd.MultiIndex, df.index).levels) != 2:  # noqa: PLR2004
        msg = "MultiIndex must have exactly two levels"
        raise ValueError(msg)

    fig, ax = _default_fig_ax(ax=ax, grid=grid)

    for name in df.columns if names is None else names:
        line_mean_std(
            df[name].unstack().T,
            label=name,
            alpha=alpha,
            ax=ax,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
        )
    ax.legend()
    return fig, ax


def _create_heatmap(
    *,
    ax: Axes | None,
    df: pd.DataFrame,
    title: str | None = None,
    xlabel: str,
    ylabel: str,
    xticklabels: list[str],
    yticklabels: list[str],
    norm: Normalize,
    annotate: bool = False,
    colorbar: bool = True,
    invert_yaxis: bool = True,
    cmap: str = "RdBu_r",
    cax: Axes | None = None,
    sci_annotation_bounds: tuple[float, float] = (0.01, 100),
    annotation_style: str = "2g",
) -> tuple[Figure, Axes, QuadMesh]:
    fig, ax = _default_fig_ax(
        ax=ax,
        figsize=(
            max(4, 0.5 * len(df.columns)),
            max(4, 0.5 * len(df.index)),
        ),
        grid=False,
    )

    # Note: pcolormesh swaps index/columns
    hm = ax.pcolormesh(df, norm=norm, cmap=cmap)

    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.set_xticks(
        np.arange(0, len(df.columns), 1, dtype=float) + 0.5,  # type: ignore
        labels=xticklabels,
    )
    ax.set_yticks(
        np.arange(0, len(df.index), 1, dtype=float) + 0.5,  # type: ignore
        labels=yticklabels,
    )

    if annotate:
        _annotate_colormap(df, ax, sci_annotation_bounds, annotation_style, hm)

    if colorbar:
        # Add a colorbar
        cb = fig.colorbar(hm, cax, ax)
        cb.outline.set_linewidth(0)  # type: ignore

    if invert_yaxis:
        ax.invert_yaxis()
    rotate_xlabels(ax, rotation=45, ha="right")
    return fig, ax, hm


def heatmap(
    df: pd.DataFrame,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    annotate: bool = False,
    colorbar: bool = True,
    invert_yaxis: bool = True,
    cmap: str = "RdBu_r",
    norm: Normalize | None = None,
    cax: Axes | None = None,
    sci_annotation_bounds: tuple[float, float] = (0.01, 100),
    annotation_style: str = "2g",
) -> tuple[Figure, Axes, QuadMesh]:
    """Plot a heatmap of the given data.

    Parameters
    ----------
    df
        DataFrame to plot as a heatmap.
    ax
        Axis to plot on. Created if None.
    title
        Title of the heatmap.
    annotate
        Whether to annotate cells with values.
    colorbar
        Whether to add a colorbar.
    invert_yaxis
        Whether to invert the y-axis.
    cmap
        Colormap name.
    norm
        Normalization for the colormap.
    cax
        Axis for the colorbar.
    sci_annotation_bounds
        Bounds for switching to scientific notation in annotations.
    annotation_style
        Format string for cell annotations.

    Returns
    -------
    tuple[Figure, Axes, QuadMesh]
        Figure, Axes, and QuadMesh objects.

    """
    return _create_heatmap(
        ax=ax,
        df=df,
        title=title,
        xlabel=df.index.name,  # type: ignore
        ylabel=df.columns.name,  # type: ignore
        xticklabels=cast(list, df.columns),
        yticklabels=cast(list, df.index),
        annotate=annotate,
        colorbar=colorbar,
        invert_yaxis=invert_yaxis,
        cmap=cmap,
        norm=_norm_with_zero_center(df) if norm is None else norm,
        cax=cax,
        sci_annotation_bounds=sci_annotation_bounds,
        annotation_style=annotation_style,
    )


def heatmap_from_2d_idx(
    df: pd.DataFrame,
    variable: str,
    *,
    ax: Axes | None = None,
    annotate: bool = False,
    colorbar: bool = True,
    invert_yaxis: bool = False,
    cmap: str = "viridis",
    norm: Normalize | None = None,
    cax: Axes | None = None,
    sci_annotation_bounds: tuple[float, float] = (0.01, 100),
    annotation_style: str = "2g",
) -> tuple[Figure, Axes, QuadMesh]:
    """Plot a heatmap of a 2D indexed dataframe.

    Parameters
    ----------
    df
        DataFrame with a two-level MultiIndex.
    variable
        Column name to plot.
    ax
        Axis to plot on. Created if None.
    annotate
        Whether to annotate cells with values.
    colorbar
        Whether to add a colorbar.
    invert_yaxis
        Whether to invert the y-axis.
    cmap
        Colormap name.
    norm
        Normalization for the colormap.
    cax
        Axis for the colorbar.
    sci_annotation_bounds
        Bounds for switching to scientific notation in annotations.
    annotation_style
        Format string for cell annotations.

    Returns
    -------
    tuple[Figure, Axes, QuadMesh]
        Figure, Axes, and QuadMesh objects.

    """
    if len(cast(pd.MultiIndex, df.index).levels) != 2:  # noqa: PLR2004
        msg = "MultiIndex must have exactly two levels"
        raise ValueError(msg)
    df2d = df[variable].unstack().T

    return _create_heatmap(
        df=df2d,
        xlabel=df2d.index.name,  # type: ignore
        ylabel=df2d.columns.name,  # type: ignore
        xticklabels=[f"{i:.2f}" for i in df2d.columns],
        yticklabels=[f"{i:.2f}" for i in df2d.index],
        ax=ax,
        cax=cax,
        annotate=annotate,
        colorbar=colorbar,
        invert_yaxis=invert_yaxis,
        cmap=cmap,
        norm=_norm(df2d) if norm is None else norm,
        sci_annotation_bounds=sci_annotation_bounds,
        annotation_style=annotation_style,
    )


def heatmaps_from_2d_idx(
    df: pd.DataFrame,
    *,
    n_cols: int = 3,
    col_width_factor: float = 1,
    row_height_factor: float = 0.6,
    sharex: bool = True,
    sharey: bool = False,
    annotate: bool = False,
    colorbar: bool = True,
    invert_yaxis: bool = False,
    cmap: str = "viridis",
    norm: Normalize | None = None,
    sci_annotation_bounds: tuple[float, float] = (0.01, 100),
    annotation_style: str = "2g",
) -> FigAxs:
    """Plot multiple heatmaps of a 2D indexed dataframe.

    Parameters
    ----------
    df
        DataFrame with a two-level MultiIndex.
    n_cols
        Number of columns in the grid.
    col_width_factor
        Multiplier for column width based on index level size.
    row_height_factor
        Multiplier for row height based on index level size.
    sharex
        Whether to share the x-axis between axes.
    sharey
        Whether to share the y-axis between axes.
    annotate
        Whether to annotate cells with values.
    colorbar
        Whether to add a colorbar.
    invert_yaxis
        Whether to invert the y-axis.
    cmap
        Colormap name.
    norm
        Normalization for the colormap.
    sci_annotation_bounds
        Bounds for switching to scientific notation in annotations.
    annotation_style
        Format string for cell annotations.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    idx = cast(pd.MultiIndex, df.index)

    fig, axs = grid_layout(
        n_groups=len(df.columns),
        n_cols=min(n_cols, len(df)),
        col_width=len(idx.levels[0]) * col_width_factor,
        row_height=len(idx.levels[1]) * row_height_factor,
        sharex=sharex,
        sharey=sharey,
        grid=False,
    )
    for ax, var in zip(axs, df.columns, strict=False):
        heatmap_from_2d_idx(
            df,
            var,
            ax=ax,
            annotate=annotate,
            colorbar=colorbar,
            invert_yaxis=invert_yaxis,
            cmap=cmap,
            norm=norm,
            sci_annotation_bounds=sci_annotation_bounds,
            annotation_style=annotation_style,
        )
    return fig, axs


def violins(
    df: pd.DataFrame,
    *,
    ax: Axes | None = None,
    grid: bool = True,
) -> FigAx:
    """Plot multiple violins on the same axis.

    Parameters
    ----------
    df
        DataFrame to plot.
    ax
        Axis to plot on. Created if None.
    grid
        Whether to add a grid.

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    import seaborn as sns  # noqa: PLC0415  # ~100 MB, only needed here and in bars

    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    sns.violinplot(df, ax=ax)
    _default_labels(ax=ax, xlabel="", ylabel=None)
    return fig, ax


def violins_from_2d_idx(
    df: pd.DataFrame,
    *,
    n_cols: int = 4,
    row_height: int = 2,
    sharex: bool = True,
    sharey: bool = False,
    grid: bool = True,
) -> FigAxs:
    """Plot multiple violins of a 2D indexed dataframe.

    Parameters
    ----------
    df
        DataFrame with a two-level MultiIndex.
    n_cols
        Number of columns in the grid.
    row_height
        Height of each row in inches.
    sharex
        Whether to share the x-axis between axes.
    sharey
        Whether to share the y-axis between axes.
    grid
        Whether to add a grid.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    if len(cast(pd.MultiIndex, df.index).levels) != 2:  # noqa: PLR2004
        msg = "MultiIndex must have exactly two levels"
        raise ValueError(msg)

    fig, axs = grid_layout(
        len(df.columns),
        n_cols=n_cols,
        row_height=row_height,
        sharex=sharex,
        sharey=sharey,
        grid=grid,
    )

    for ax, col in zip(axs[: len(df.columns)].flatten(), df.columns, strict=True):
        ax.set_title(col)
        violins(df[col].unstack(), ax=ax)

    for ax in axs[len(df.columns) :]:
        for axis in ["top", "bottom", "left", "right"]:
            ax.spines[axis].set_linewidth(0)
        ax.yaxis.set_ticks([])

    for ax in axs:
        rotate_xlabels(ax)
    return fig, axs


def shade_protocol(
    protocol: pd.Series,
    *,
    ax: Axes,
    cmap_name: str = "Greys_r",
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float = 0.5,
    add_legend: bool = True,
) -> None:
    """Shade the given protocol on the given axis.

    Parameters
    ----------
    protocol
        Series with time deltas as index and protocol values.
    ax
        Axis to shade on.
    cmap_name
        Name of the colormap to use.
    vmin
        Minimum value for colormap normalization.
    vmax
        Maximum value for colormap normalization.
    alpha
        Opacity of the shading.
    add_legend
        Whether to add a legend.

    """
    cmap = colormaps[cmap_name]
    norm = Normalize(
        vmin=protocol.min() if vmin is None else vmin,
        vmax=protocol.max() if vmax is None else vmax,
    )

    t0 = pd.Timedelta(seconds=0)
    for t_end, val in protocol.items():
        t_end = cast(pd.Timedelta, t_end)
        ax.axvspan(
            t0.total_seconds(),
            t_end.total_seconds(),
            facecolor=cmap(norm(val)),
            edgecolor=None,
            alpha=alpha,
        )
        t0 = t_end  # type: ignore

    if add_legend:
        ax.add_artist(
            Legend(
                ax,
                handles=[
                    Patch(
                        facecolor=cmap(norm(val)),
                        alpha=alpha,
                        label=val,
                    )  # type: ignore
                    for val in protocol
                ],
                labels=protocol,
                loc="lower right",
                bbox_to_anchor=(1.0, 0.0),
                title="protocol" if protocol.name is None else cast(str, protocol.name),
            )
        )


def correction(
    res: AugmentedFit,
    *,
    relative: bool = True,
    n_cols: int = 3,
    col_width: float = 3,
    row_height: float = 2.5,
    grid: bool = True,
) -> FigAxs:
    """Plot the corrections of trained hidden-state blocks over time.

    One axes per corrected target, one line per data set: the contribution
    of the block to the target, by default relative to the target's scale
    (its RMS mechanistic value), so the panels are comparable. Large values
    show where and when the mechanism misses dynamics.

    Parameters
    ----------
    res
        Result of `mxlpy.fit.augmented_time_course`
    relative
        Whether to divide each contribution by its target's scale
    n_cols
        Number of columns of the grid
    col_width
        Width of each column in inches
    row_height
        Height of each row in inches
    grid
        Whether to add a grid to each axis

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    terms = list(res.correction.columns)
    fig, axs = grid_layout(
        len(terms),
        n_cols=n_cols,
        col_width=col_width,
        row_height=row_height,
        sharex=True,
        sharey=False,
        grid=grid,
    )
    data_sets = res.correction.index.get_level_values(0).unique()
    for ax, term in zip(axs, terms, strict=False):
        scale = res.scales.get(term, 1.0) if relative else 1.0
        for data_set in data_sets:
            values = res.correction.loc[data_set, term]
            ax.plot(
                values.index.to_numpy(dtype=float),
                values.to_numpy(dtype=float) / scale,
                label=str(data_set),
            )
        ax.axhline(0, color="0.4", linestyle="dotted")
        ax.set(title=term, xlabel="time", ylabel="Δ / scale" if relative else "Δ")
    if len(data_sets) > 1:
        next(iter(axs)).legend()
    return fig, axs


def flux_contributions(
    res: Simulation,
    variable: str,
    *,
    relative: bool = False,
    threshold: float = 0.0,
    protocol: pd.Series | None = None,
    ax: Axes | None = None,
    grid: bool = True,
) -> FigAx:
    """Plot how every rate contributes to the change of a variable over time.

    Production (stoichiometry times flux > 0) is stacked above zero, consumption
    below, one colour per reaction, surrogate flux or term. A reversible
    reaction appears on whichever side its contribution has at each time.
    The net rate of change is drawn as a line on top.

    Parameters
    ----------
    res
        Simulation result, e.g. of a time course or protocol time course
    variable
        Name of the variable
    relative
        Whether to show fractions of the total production and consumption
        at each time point (stacks to ±1, no net line) instead of rates
    threshold
        Merge contributors whose share of the total turnover never reaches
        this fraction into "other (n)"
    protocol
        Protocol values to shade, e.g. one column of the protocol DataFrame
    ax
        Axis to plot on. Created if None.
    grid
        Whether to add a grid

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    contributions = res.get_flux_contributions(variable)
    # colours by position among all rates, so a rate keeps its colour
    # across plots of different variables
    rates = res.model.get_arg_names(
        include_time=False,
        include_variables=False,
        include_parameters=False,
        include_derived_parameters=False,
        include_derived_variables=False,
        include_reactions=True,
        include_surrogate_variables=False,
        include_surrogate_fluxes=True,
        include_readouts=False,
        include_terms=True,
    )
    color_of = {k: f"C{i % 10}" for i, k in enumerate(rates)}
    contributions = contributions.loc[:, (contributions != 0).any(axis=0)]
    turnover = contributions.abs().sum(axis=1)
    share = contributions.abs().div(turnover.where(turnover > 0), axis=0)
    small = [k for k in contributions.columns if not share[k].max() >= threshold]
    if len(small) > 1:
        other = contributions.loc[:, small].sum(axis=1)
        contributions = contributions.drop(columns=small)
        contributions[f"other ({len(small)})"] = other
        color_of[f"other ({len(small)})"] = "0.6"

    production = contributions.clip(lower=0)
    consumption = contributions.clip(upper=0)
    if relative:
        total = production.sum(axis=1)
        production = production.div(total.where(total > 0), axis=0).fillna(0)
        total = -consumption.sum(axis=1)
        consumption = consumption.div(total.where(total > 0), axis=0).fillna(0)

    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    time = contributions.index.to_numpy(dtype=float)
    names = [str(k) for k in contributions.columns]
    colors = [color_of.get(k, "0.3") for k in names]
    if len(names) > 0:
        ax.stackplot(time, production.to_numpy().T, colors=colors, labels=names)
        ax.stackplot(time, consumption.to_numpy().T, colors=colors)
    ax.axhline(0, color="0.2", linewidth=0.8)
    if not relative:
        ax.plot(time, contributions.sum(axis=1), color="black", label="net")
    if protocol is not None:
        shade_protocol(protocol, ax=ax, add_legend=False)
    ax.set(
        xlabel="time",
        ylabel="fraction of production / consumption"
        if relative
        else f"contribution to d{variable}/dt",
        title=variable,
    )
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="best")
    return fig, ax


def trajectory_similarity(
    similarity: TrajectorySimilarity
    | Simulation
    | OdeSimulation
    | pd.DataFrame
    | Iterable[Simulation | OdeSimulation | pd.DataFrame],
    *,
    threshold: float = 0.99,
    variables: list[str] | None = None,
    annotate: bool = False,
    ax: Axes | None = None,
    cmap: str = "viridis",
) -> tuple[Figure, Axes, QuadMesh]:
    """Plot the pairwise linear similarity of trajectories as a heatmap.

    Cells show the R² of regressing one trajectory onto another (minimum
    over all results), ordered by hierarchical clustering so similar
    trajectories form blocks. Pairs with R² ≥ `threshold`, candidates for
    lumping, are outlined. NaN (constant in every result) is left blank.

    Parameters
    ----------
    similarity
        Result of `mxlpy.compare.trajectory_similarity`, or one or several
        simulation results to compute it from
    threshold
        Minimal R² to outline a pair
    variables
        Names of the trajectories to compare, if `similarity` are results
    annotate
        Whether to annotate cells with values
    ax
        Axis to plot on. Created if None.
    cmap
        Colormap name

    Returns
    -------
    tuple[Figure, Axes, QuadMesh]
        Figure, Axes, and QuadMesh objects.

    """
    from mxlpy.compare import (  # noqa: PLC0415
        TrajectorySimilarity,
        trajectory_similarity,
    )

    if not isinstance(similarity, TrajectorySimilarity):
        similarity = trajectory_similarity(similarity, variables=variables)
    elif variables is not None:
        msg = "variables can only be given with results"
        raise ValueError(msg)
    order = similarity.order
    df = similarity.r2.loc[order, order]
    fig, ax, hm = _create_heatmap(
        ax=ax,
        df=df,
        title="trajectory similarity (R²)",
        xlabel="",
        ylabel="",
        xticklabels=order,
        yticklabels=order,
        norm=Normalize(vmin=0, vmax=1),
        annotate=annotate,
        cmap=cmap,
    )
    values = df.to_numpy()
    for i, j in zip(
        *np.nonzero(np.nan_to_num(values, nan=0.0) >= threshold), strict=True
    ):
        if i != j:
            ax.add_patch(
                Rectangle((j, i), 1, 1, fill=False, edgecolor="C3", linewidth=1.5)
            )
    return fig, ax, hm


def profile_likelihood(
    profiles: ProfileLikelihood,
    *,
    names: Sequence[str] | None = None,
    n_cols: int = 3,
    col_width: float = 3,
    row_height: float = 2.5,
    grid: bool = True,
) -> FigAxs:
    """Plot profile likelihoods with their confidence intervals.

    One axes per parameter shows the increase of the objective along the
    profile, the threshold (dashed), the optimum (dotted) and the confidence
    interval (shaded). Parameters profiled in log10 steps get a log x-axis if
    their profile spans more than a decade.

    Parameters
    ----------
    profiles
        Result of `mxlpy.identify.profile_likelihood`
    names
        Parameters to plot, all by default
    n_cols
        Number of columns of the grid
    col_width
        Width of each column in inches
    row_height
        Height of each row in inches
    grid
        Whether to add a grid to each axis

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    names = list(profiles.profiles) if names is None else list(names)
    fig, axs = grid_layout(
        len(names),
        n_cols=n_cols,
        col_width=col_width,
        row_height=row_height,
        sharex=False,
        sharey=True,
        grid=grid,
    )
    for i, (ax, name) in enumerate(zip(axs, names, strict=False)):
        profile = profiles[name]
        x = profile.delta.index.to_numpy(dtype=float)
        ax.plot(x, profile.delta.to_numpy(), marker=".", color="C0")
        ax.axhline(profile.threshold, color="C3", linestyle="dashed")
        ax.axvline(profile.value, color="0.4", linestyle="dotted")
        lower = max(profile.ci_lower, float(x.min()))
        upper = min(profile.ci_upper, float(x.max()))
        ax.axvspan(lower, upper, color="C0", alpha=0.15, linewidth=0)
        if profile.log and x.max() > 10 * x.min():
            ax.set_xscale("log")
        ax.set(xlabel=name, title=profile.identifiability.replace("_", " "))
        if i % n_cols == 0:
            ax.set_ylabel("Δ objective")
    return fig, axs


def prediction_profile(
    profile: PredictionProfile | ValidationProfile,
    *,
    ax: Axes | None = None,
    color: Color | None = None,
    grid: bool = True,
) -> FigAx:
    """Plot a prediction or validation profile with its confidence interval.

    Shows the increase of the objective against the prediction (for a
    validation profile: against the value of the new data point), the
    threshold (dashed), the optimum's prediction (dotted) and the interval
    (shaded): the prediction's confidence interval, or the data points
    consistent with the model.

    Parameters
    ----------
    profile
        Result of `mxlpy.identify.prediction_profile` or `validation_profile`
    ax
        Axes to plot on, a new figure by default
    color
        Color of the profile
    grid
        Whether to add a grid

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    from mxlpy.identify import ValidationProfile  # noqa: PLC0415

    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    color = _default_color(ax, color)
    x = profile.delta.index.to_numpy(dtype=float)
    ax.plot(x, profile.delta.to_numpy(), marker=".", color=color)
    ax.axhline(profile.threshold, color="C3", linestyle="dashed")
    ax.axvline(profile.value, color="0.4", linestyle="dotted")
    if isinstance(profile, ValidationProfile):
        lower, upper = profile.validation_ci
        xlabel = f"new data point of {profile.prediction.target}"
    else:
        lower, upper = profile.ci
        xlabel = profile.prediction.target
    lower, upper = max(lower, float(x.min())), min(upper, float(x.max()))
    ax.axvspan(lower, upper, color=color, alpha=0.15, linewidth=0)
    ax.set(xlabel=xlabel, ylabel="Δ objective")
    return fig, ax


def prediction_band(
    band: PredictionBand,
    *,
    ax: Axes | None = None,
    color: Color | None = None,
    label: str | None = None,
    grid: bool = True,
) -> FigAx:
    """Plot a prediction band: the optimum's prediction and the shaded band.

    Infinite bounds (the band wasn't found there) are left out of the band.

    Parameters
    ----------
    band
        Result of `mxlpy.identify.prediction_band`
    ax
        Axes to plot on, a new figure by default
    color
        Color of the prediction and band
    label
        Label of the prediction, its target by default
    grid
        Whether to add a grid

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    color = _default_color(ax, color)
    t = band.value.index.to_numpy(dtype=float)
    lower = band.lower.to_numpy(dtype=float)
    upper = band.upper.to_numpy(dtype=float)
    finite = np.isfinite(lower) & np.isfinite(upper)
    ax.fill_between(t, lower, upper, where=finite, color=color, alpha=0.25, linewidth=0)
    ax.plot(
        t,
        band.value.to_numpy(),
        color=color,
        label=band.prediction.target if label is None else label,
    )
    ax.set(xlabel="time", ylabel=band.prediction.target)
    return fig, ax


def profile_likelihood_2d(
    profile: ProfileLikelihood2D,
    *,
    ax: Axes | None = None,
    cmap: str = "viridis",
    show_points: bool = False,
    grid: bool = False,
) -> FigAx:
    """Plot a two-dimensional profile likelihood with its confidence region.

    Filled contours of the increase of the objective (capped at twice the
    threshold), the boundary of the joint confidence region (black) and the
    optimum (cross). Log-profiled axes are log-scaled.

    Parameters
    ----------
    profile
        Result of `mxlpy.identify.profile_likelihood_2d`
    ax
        Axes to plot on, a new figure by default
    cmap
        Colormap of the contours
    show_points
        Whether to mark the refitted points
    grid
        Whether to add a grid

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    from mxlpy.identify import Prediction  # noqa: PLC0415

    fig, ax = _default_fig_ax(ax=ax, grid=grid)
    points = profile.points
    x = points["x"].to_numpy(dtype=float)
    y = points["y"].to_numpy(dtype=float)
    u = np.log10(x) if profile.log_x else x
    v = np.log10(y) if profile.log_y else y
    delta = np.clip(points["delta"].to_numpy(dtype=float), 0, 2 * profile.threshold)
    levels = np.linspace(0, 2 * profile.threshold, 11)
    contours = ax.tricontourf(u, v, delta, levels=levels, cmap=cmap, extend="max")
    ax.tricontour(
        u, v, delta, levels=[profile.threshold], colors="black", linewidths=1.5
    )
    fig.colorbar(contours, ax=ax, label="Δ objective")
    if show_points:
        ax.scatter(u, v, s=4, color="0.3")
    ox = profile.optimum[profile.x]
    oy = (
        float(y[int(np.argmin(points["delta"].to_numpy()))])
        if isinstance(profile.y, Prediction)
        else profile.optimum[profile.y]
    )
    ax.scatter(
        math.log10(ox) if profile.log_x else ox,
        math.log10(oy) if profile.log_y else oy,
        marker="x",
        color="C3",
        zorder=3,
    )
    ax.set(
        xlabel=f"log10 {profile.x}" if profile.log_x else profile.x,
        ylabel=f"log10 {profile.y_name}" if profile.log_y else profile.y_name,
    )
    return fig, ax


def identifiability_test(
    test: IdentifiabilityTest,
    *,
    round_index: int = 0,
    figsize: tuple[float, float] | None = None,
    grid: bool = True,
) -> FigAxs:
    """Plot the pulled fits of an identifiability test.

    The left axes shows the largest displacement per parameter (over the
    flat fits if there are any, else over all), non-identifiable ones in
    red, with the displacement needed to count as moved (dashed). The right
    axes shows each fit's increase of the objective against its distance
    from the optimum, flat fits in red and blocked ones (short of the radius
    within the threshold, e.g. by bounds) in orange, with the threshold and
    the distance needed to count as reaching the radius (dashed).

    Parameters
    ----------
    test
        Result of `mxlpy.identify.identifiability_test`
    round_index
        Round to plot, with `recursive` there can be several
    figsize
        Size of the figure
    grid
        Whether to add a grid to each axis

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    from mxlpy.identify._pulling import _REACHED  # noqa: PLC0415

    rnd = test.rounds[round_index]
    fig, axs = _default_fig_axs(
        ncols=2,
        nrows=1,
        figsize=(8, 3) if figsize is None else figsize,
        grid=grid,
        sharex=False,
        sharey=False,
    )
    ax1, ax2 = list(axs)

    disp = rnd.max_displacement
    colors = ["C3" if k in rnd.non_identifiable else "C0" for k in disp.index]
    ax1.bar(list(disp.index), disp.to_numpy(), color=colors)
    ax1.axhline(test.min_displacement * test.radius, color="0.4", linestyle="dashed")
    ax1.set(ylabel="|Δ| (max)", title="displacement")
    ax1.tick_params(axis="x", labelrotation=90)

    fits = rnd.fits.dropna(subset=["delta"])
    flat = fits["flat"].to_numpy(dtype=bool)
    blocked = ~fits["reached"].to_numpy(dtype=bool) & (
        fits["delta"].to_numpy(dtype=float) < test.threshold
    )
    colors = np.where(flat, "C3", np.where(blocked, "C1", "C0"))
    ax2.scatter(fits["distance"], fits["delta"], color=list(colors))
    ax2.axhline(test.threshold, color="0.4", linestyle="dashed")
    ax2.axvline(_REACHED * test.radius, color="0.4", linestyle="dashed")
    ax2.set_yscale("symlog", linthresh=test.threshold)
    ax2.set_xlim(0, 1.05 * max(test.radius, float(fits["distance"].max())))
    ax2.set(
        xlabel="distance",
        ylabel="Δ objective",
        title="identifiable" if rnd.is_identifiable else "flat direction found",
    )
    return fig, axs


def optima_path(
    path: OptimaPath,
    *,
    figsize: tuple[float, float] | None = None,
    grid: bool = True,
) -> FigAxs:
    """Plot the path between two optima.

    The left axes shows the increase of the objective over the better end
    along the path, with the threshold (dashed). The barrier in its title
    includes the points checked between the images, so it can exceed the
    images shown. The right axes shows the parameters along the path, in
    log10 for log parameters, else relative to the larger absolute value of
    both ends.

    Parameters
    ----------
    path
        Result of `mxlpy.identify.optima_path`
    figsize
        Size of the figure
    grid
        Whether to add a grid to each axis

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    fig, axs = two_axes(
        figsize=(8, 3) if figsize is None else figsize, sharex=True, grid=grid
    )
    ax1, ax2 = list(axs)

    x = path.delta.index.to_numpy(dtype=float)
    ax1.plot(x, path.delta.to_numpy(dtype=float), marker=".", color="C0")
    ax1.axhline(path.threshold, color="C3", linestyle="dashed")
    ax1.set(
        xlabel="position along the path",
        ylabel="Δ objective",
        title=f"{path.status.replace('_', ' ')}, barrier {path.barrier:.3g}",
    )

    for name in path.images.columns:
        values = path.images[name].to_numpy(dtype=float)
        if name in path.log_parameters:
            y, label = np.log10(values), f"log10({name})"
        else:
            scale = max(abs(values[0]), abs(values[-1])) or 1.0
            y, label = values / scale, f"{name} (relative)"
        ax2.plot(x, y, marker=".", label=label)
    ax2.set(xlabel="position along the path", title="parameters")
    ax2.legend()
    return fig, axs


def model_selection(
    selection: Selection,
    *,
    criterion: InformationCriterion | None = None,
    n_max: int | None = 20,
    ax: Axes | None = None,
    grid: bool = True,
) -> FigAx:
    """Plot the criterion differences of the candidates of a model selection.

    One horizontal bar per candidate shows its difference to the best
    candidate's criterion (best at the top), annotated with its weight. The
    selected model's label is bold. Differences above 2 count as some, above
    10 as strong evidence against a model (dotted lines). The x-axis is
    logarithmic above 10 if a difference exceeds 100.

    Parameters
    ----------
    selection
        Result of `mxlpy.select.run` or `mxlpy.select.compare`
    criterion
        Information criterion to plot, by default the selection's (AICc for
        likelihood-ratio tests)
    n_max
        Maximum number of candidates to show, the best ones
    ax
        Axes to draw on, a new figure by default
    grid
        Whether to add a grid

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    from mxlpy.select import model_weights  # noqa: PLC0415

    if criterion is None:
        criterion = "aicc" if selection.criterion == "lrt" else selection.criterion
    values = pd.Series(
        {k: c.criterion(criterion) for k, c in selection.candidates.items()}
    )
    values = values.loc[np.isfinite(values.to_numpy(dtype=float))]
    values = values.sort_values(kind="stable")
    names = [str(k) for k in values.index]
    x = values.to_numpy(dtype=float)
    delta = x - x.min() if len(x) else x
    # Weights among all candidates, before truncating to n_max
    weights = model_weights(values).to_numpy(dtype=float)
    if n_max is not None:
        names, delta, weights = names[:n_max], delta[:n_max], weights[:n_max]
    new_figure = ax is None
    fig, ax = _default_fig_ax(
        ax=ax,
        grid=grid,
        figsize=(6, max(2.0, 0.35 * len(delta) + 1)),
    )
    y = np.arange(len(delta))
    ax.barh(y, delta, color="C0")
    for yi, (d, w) in enumerate(zip(delta, weights, strict=True)):
        ax.annotate(
            f"{w:.2f}",
            (d, yi),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize="small",
        )
    for level in (2, 10):
        ax.axvline(level, color="0.4", linestyle="dotted", linewidth=1)
    ax.set_yticks(y, names)
    for label in ax.get_yticklabels():
        if label.get_text() == selection.best_id:
            label.set_fontweight("bold")
    if len(delta) and delta.max() > 100:  # noqa: PLR2004
        ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(left=0)
    ax.invert_yaxis()
    ax.set(xlabel=f"Δ {criterion.upper()} (labels: weights)")
    if new_figure:
        fig.tight_layout()
    return fig, ax


def condition_specific_path(
    result: ConditionSpecific,
    *,
    ax: Axes | None = None,
    grid: bool = True,
) -> FigAx:
    """Plot the regularisation path of a condition-specific selection.

    One line per candidate and non-reference condition shows its log
    fold-change over the penalty strength, from strong (left) to weak
    penalty (right). The penalty strengths whose path solution has the
    selected structure are shaded.

    Parameters
    ----------
    result
        Result of `mxlpy.select.condition_specific`
    ax
        Axes to draw on, a new figure by default
    grid
        Whether to add a grid

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    new_figure = ax is None
    fig, ax = _default_fig_ax(ax=ax, grid=grid, figsize=(7, 4))
    path = result.path
    lambdas = path.index.to_numpy(dtype=float)
    for column, values in path.items():
        parameter, condition = cast("tuple[str, str]", column)
        ax.plot(
            lambdas, values.to_numpy(dtype=float), label=f"{parameter} [{condition}]"
        )
    if selected := result.best.lambdas:
        ax.axvspan(min(selected), max(selected), color="0.85", zorder=0)
    ax.axhline(0, color="0.4", linewidth=1)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set(xlabel="penalty strength λ", ylabel="log fold-change")
    ax.set_title(f"selected: {result.best_id}", fontsize="medium")
    ax.legend(fontsize="small")
    if new_figure:
        fig.tight_layout()
    return fig, ax


##########################################################################
# Plots that actually require a model :/
##########################################################################


def trajectories_2d(
    model: KineticModelBuilder,
    x1: tuple[str, ArrayLike],
    x2: tuple[str, ArrayLike],
    y0: dict[str, float] | None = None,
    ax: Axes | None = None,
) -> FigAx:
    """Plot trajectories of two variables in a 2D phase space.

    Examples
    --------
        >>> trajectories_2d(
        ...     model,
        ...     ("S", np.linspace(0, 1, 10)),
        ...     ("P", np.linspace(0, 1, 10)),
        ... )

    Parameters
    ----------
    model
        Model to use for the plot.
    x1
        Tuple of the first variable name and its values.
    x2
        Tuple of the second variable name and its values.
    y0
        Initial conditions for the model.
    ax
        Axes to use for the plot.

    """
    name1, values1 = x1
    name2, values2 = x2
    n1 = len(values1)
    n2 = len(values2)
    u = np.zeros((n1, n2))
    v = np.zeros((n1, n2))
    y0 = model.get_initial_conditions() if y0 is None else y0
    for i, ii in enumerate(values1):
        for j, jj in enumerate(values2):
            rhs = model.get_right_hand_side(y0 | {name1: ii, name2: jj})
            u[i, j] = rhs[name1]
            v[i, j] = rhs[name2]

    fig, ax = _default_fig_ax(ax=ax, grid=False)
    ax.quiver(values1, values2, u.T, v.T)
    return fig, ax


##########################################################################
# Label Plots
##########################################################################


def relative_label_distribution(
    mapper: LabelMapper | LinearLabelMapper,
    concs: pd.DataFrame,
    *,
    subset: list[str] | None = None,
    n_cols: int = 2,
    col_width: float = 3,
    row_height: float = 3,
    sharey: bool = False,
    grid: bool = True,
    color: Color | None = None,
    linewidth: float | None = None,
    linestyle: Linestyle | None = None,
) -> FigAxs:
    """Plot the relative distribution of labels in the given data.

    Parameters
    ----------
    mapper
        Label mapper defining isotopomer structure.
    concs
        DataFrame of concentration time courses.
    subset
        Subset of label variables to plot. Defaults to all.
    n_cols
        Number of columns in the grid.
    col_width
        Width of each column in inches.
    row_height
        Height of each row in inches.
    sharey
        Whether to share the y-axis between axes.
    grid
        Whether to add a grid.
    color
        Color of the lines.
    linewidth
        Width of the lines.
    linestyle
        Style of the lines.

    Returns
    -------
    FigAxs
        Figure and Axs objects.

    """
    variables = list(mapper.label_variables) if subset is None else subset
    fig, axs = grid_layout(
        n_groups=len(variables),
        n_cols=n_cols,
        col_width=col_width,
        row_height=row_height,
        sharey=sharey,
        grid=grid,
    )
    # FIXME: rewrite as building a dict of dataframes
    # and passing it to lines_grouped
    if isinstance(mapper, LabelMapper):
        for ax, name in zip(axs, variables, strict=False):
            for i in range(mapper.label_variables[name]):
                isos = mapper.get_isotopomers_of_at_position(name, i)
                labels = cast(pd.DataFrame, concs.loc[:, isos])
                total = concs.loc[:, f"{name}__total"]
                ax.plot(
                    labels.index,
                    (labels.sum(axis=1) / total),
                    label=f"C{i + 1}",
                    linewidth=linewidth,
                    linestyle=linestyle,
                    color=color,
                )
            ax.set_title(name)
            ax.legend()
    else:
        for ax, (name, isos) in zip(
            axs,
            mapper.get_isotopomers(variables).items(),
            strict=False,
        ):
            ax.plot(
                concs.index,
                concs.loc[:, isos],
                linewidth=linewidth,
                linestyle=linestyle,
                color=color,
            )
            ax.set_title(name)
            ax.legend([f"C{i + 1}" for i in range(len(isos))])

    return fig, axs


def network(
    model: KineticModelBuilder,
    *,
    node_size: float = 500,
    cofactors: list[str] | None = None,
    layout: str = "kamada_kawai",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot reaction network topology as a directed graph.

    Species are shown as circles, reactions as squares. Stoichiometric
    edges are solid arrows; modifier edges (args not in stoichiometry)
    are dashed. Cofactor species are rendered as per-reaction copies
    to avoid visual clutter from high-degree hub nodes.

    Parameters
    ----------
    model
        Model whose topology to visualise.
    cofactors
        Species to render as per-reaction copies rather than as a
        shared hub. Useful for ubiquitous metabolites like ATP or NADH.
    layout
        networkx layout algorithm name, e.g. ``"kamada_kawai"``,
        ``"spring"``, ``"circular"``.
    ax
        Axes to draw on. If None, a new figure is created.

    Returns
    -------
    tuple[Figure, Axes]
        Figure and Axes containing the network diagram.

    """
    cofactor_set = set(cofactors or [])
    args: dict[str, float] = {
        **model.get_parameter_values(),
        **model.get_initial_conditions(),
    }

    G: nx.DiGraph = nx.DiGraph()
    species_nodes: list[str] = []
    reaction_nodes: list[str] = []
    regular_edges: list[tuple[str, str]] = []
    modifier_edges: list[tuple[str, str]] = []
    labels: dict[str, str] = {}

    for name in model.get_variable_names():
        if name not in cofactor_set:
            G.add_node(name)
            species_nodes.append(name)
            labels[name] = name

    for rxn_name, rxn in model.get_raw_reactions().items():
        G.add_node(rxn_name)
        reaction_nodes.append(rxn_name)
        labels[rxn_name] = rxn_name

        for species, stoich in rxn.stoichiometry.items():
            try:
                coeff: float = (
                    stoich.calculate(args)
                    if isinstance(stoich, Derived)
                    else float(stoich)
                )
            except (KeyError, TypeError):
                coeff = 1.0

            if species in cofactor_set:
                node_id = f"{species}__{rxn_name}"
                if node_id not in G:
                    G.add_node(node_id)
                    species_nodes.append(node_id)
                    labels[node_id] = species
            else:
                node_id = species

            if coeff < 0:
                regular_edges.append((node_id, rxn_name))
            else:
                regular_edges.append((rxn_name, node_id))

        for mod in rxn.get_modifiers(model):
            if mod in cofactor_set:
                node_id = f"{mod}__{rxn_name}"
                if node_id not in G:
                    G.add_node(node_id)
                    species_nodes.append(node_id)
                    labels[node_id] = mod
            else:
                node_id = mod
            modifier_edges.append((node_id, rxn_name))

    G.add_edges_from(regular_edges)
    G.add_edges_from(modifier_edges)

    layout_fn = getattr(nx, f"{layout}_layout")
    pos = layout_fn(G)

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = cast(Figure, ax.get_figure())

    ax.set_axis_off()

    if species_nodes:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=species_nodes,
            node_shape="o",
            node_color="white",
            edgecolors="black",
            ax=ax,
            node_size=node_size,
        )
    if reaction_nodes:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=reaction_nodes,
            node_shape="s",
            node_color="lightgray",
            edgecolors="black",
            ax=ax,
            node_size=node_size,
        )
    if regular_edges:
        nx.draw_networkx_edges(G, pos, edgelist=regular_edges, ax=ax, arrows=True)
    if modifier_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=modifier_edges, style="dashed", ax=ax, arrows=True
        )
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax)

    return fig, ax


##########################################################################
# Experimental design (planned)
##########################################################################


def design_scores(
    design: Design,
    *,
    ax: Axes | None = None,
    grid: bool = True,
) -> FigAx:
    """Plot criterion value, gain and cost per candidate of a design.

    One horizontal bar per candidate (best at the top) shows its gain, the
    chosen and scheduled candidates are highlighted and the cost is
    annotated; stochastic criteria get their Monte Carlo standard error as
    error bars.

    Parameters
    ----------
    design
        Result of `design.next_experiment` / `batch` / `discriminate`
    ax
        Axes to draw on, a new figure by default
    grid
        Whether to add a grid

    Returns
    -------
    FigAx
        Figure and Axes objects.

    """
    table = design.table
    table = table.loc[~table["failed"].astype(bool)] if "failed" in table else table
    gain = table["gain"].to_numpy(dtype=float)
    # Without gains (e.g. only scheduled rows) show the score
    use_gain = bool(np.isfinite(gain).any())
    values = gain if use_gain else table["score"].to_numpy(dtype=float)
    keep = np.isfinite(values)
    table, values = table.loc[keep], values[keep]
    new_figure = ax is None
    fig, ax = _default_fig_ax(
        ax=ax, grid=grid, figsize=(6, max(2.0, 0.35 * len(values) + 1))
    )
    y = np.arange(len(values))
    chosen = table["chosen"].to_numpy(dtype=float) > 0
    scheduled = table["scheduled"].to_numpy(dtype=bool)
    colors = [
        "C1" if c else ("0.6" if s else "C0")
        for c, s in zip(chosen, scheduled, strict=True)
    ]
    se = table["se"].to_numpy(dtype=float) if "se" in table else None
    ax.barh(y, values, color=colors, xerr=se)
    for yi, (v, cost, n) in enumerate(
        zip(values, table["cost"].to_numpy(dtype=float), table["chosen"], strict=True)
    ):
        label = f"cost {cost:.3g}" + (f", chosen x{int(n)}" if n > 1 else "")
        ax.annotate(
            label,
            (v, yi),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize="small",
        )
    ax.set_yticks(y, [str(i) for i in table.index])
    ax.invert_yaxis()
    ax.axvline(0, color="0.4", linewidth=1)
    name = type(design.criterion).__name__
    ax.set(xlabel=f"{'gain' if use_gain else 'score'} of {name}")
    ax.legend(
        handles=[
            Patch(color="C1", label="chosen"),
            Patch(color="C0", label="not chosen"),
            Patch(color="0.6", label="scheduled"),
        ],
        fontsize="small",
        loc="lower right",
    )
    if new_figure:
        fig.tight_layout()
    return fig, ax


def confidence_sets(
    sets: Sequence[ProfileWisePrediction],
    *,
    labels: Sequence[str] | None = None,
) -> FigAxs:
    """Plot pairwise confidence-set boundaries, overlaid per design round.

    One panel per parameter pair; each round's boundary points
    (`ProfileWisePrediction.parameter_set`) are drawn in its own color, so
    the shrinkage after each experiment is visible. Open points (their
    slice stopped before the boundary) are hollow; a pair a round doesn't
    have is left out of that round.

    Parameters
    ----------
    sets
        Profile-wise prediction sets, one per design round
    labels
        Legend label per round (default `round 0`, `round 1`, ...)

    Returns
    -------
    FigAxs
        Figure and Axes objects.

    """
    if labels is None:
        labels = [f"round {i}" for i in range(len(sets))]
    elif len(labels) != len(sets):
        msg = f"Got {len(labels)} labels for {len(sets)} sets"
        raise ValueError(msg)
    pairs = sorted({pair for s in sets for pair in s.per_pair})
    if not pairs:
        msg = "No parameter pairs to plot"
        raise ValueError(msg)
    ncols = min(len(pairs), 3)
    fig, axs = _default_fig_axs(
        ncols=ncols,
        nrows=-(-len(pairs) // 3),
        figsize=None,
        grid=True,
        sharex=False,
        sharey=False,
    )
    flat = list(axs)
    for ax, (x, y) in zip(flat, pairs, strict=False):
        for i, (s, label) in enumerate(zip(sets, labels, strict=True)):
            ps = s.parameter_set
            if (x, y) not in s.per_pair or ps.empty:
                continue
            mine = ps[[p == (x, y) for p in ps["pair"]]]
            is_open = mine["open"].to_numpy(dtype=bool)
            color = f"C{i % 10}"
            ax.scatter(
                mine.loc[~is_open, x],
                mine.loc[~is_open, y],
                color=color,
                s=12,
                label=label,
            )
            if is_open.any():
                ax.scatter(
                    mine.loc[is_open, x],
                    mine.loc[is_open, y],
                    facecolors="none",
                    edgecolors=color,
                    s=12,
                    label=f"{label} (open)",
                )
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.legend(fontsize="small")
    for ax in flat[len(pairs) :]:
        ax.set_visible(False)
    return fig, axs


def adequacy(
    adequacy: Adequacy,
    *,
    figsize: tuple[float, float] | None = None,
) -> FigAxs:
    """Plot an adequacy check: residual triggers, correction ranking and the best correction.

    Parameters
    ----------
    adequacy
        Result of `select.adequacy`
    figsize
        Size of the figure

    Returns
    -------
    FigAxs
        Figure and Axes objects.

    """
    fig, axs = _default_fig_axs(
        ncols=3,
        nrows=1,
        figsize=figsize,
        grid=True,
        sharex=False,
        sharey=False,
    )
    trig_ax, rank_ax, corr_ax = list(axs)

    # 1. residual triggers of the base fit
    checks = adequacy._checks  # noqa: SLF001
    if checks is not None:
        residuals, gof = checks
        table = residuals.table
        p_values = pd.Series(
            {
                "whiteness": float(np.min(table["ljung_box_p"].to_numpy(dtype=float))),
                "runs": float(np.min(table["runs_p"].to_numpy(dtype=float))),
                "chi2": gof.p_value,
            }
        )
        thresholds = [residuals.threshold, residuals.threshold, 0.05]
        floor = np.finfo(float).tiny
        trig_ax.bar(
            p_values.index,
            p_values.clip(lower=floor),
            color=[f"C{3 if t else 0}" for t in adequacy.triggered[p_values.index]],
        )
        for i, t in enumerate(thresholds):
            trig_ax.hlines(t, i - 0.4, i + 0.4, colors="k", linestyles="--")
        trig_ax.set_yscale("log")
    trig_ax.set_ylabel("p-value (smallest)")
    trig_ax.set_title("Residual triggers")

    # 2. corrections ranked by held-out NLL
    table = adequacy.table.drop(index="base")
    ranked = table.sort_values(["delta_nll", "nll"], na_position="last")
    delta = ranked["delta_nll"]
    if bool(np.isfinite(delta.to_numpy(dtype=float)).any()):
        values, label = delta, "held-out ΔNLL vs base"
    else:
        values, label = (
            ranked["nll"] - adequacy.table.loc["base", "nll"],
            "ΔNLL vs base",
        )
    positions = np.arange(len(ranked))
    rank_ax.barh(
        positions,
        values.fillna(0.0),
        xerr=ranked["delta_nll_se"].fillna(0.0) if values is delta else None,
        color=[f"C{1 if n == adequacy.best else 0}" for n in ranked.index],
    )
    for y, (value, p) in enumerate(zip(values, ranked["lrt_p"], strict=True)):
        if math.isfinite(p):
            rank_ax.annotate(
                f"p={p:.2g}",
                (0.0 if not math.isfinite(value) else value, y),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize="small",
            )
    rank_ax.axvline(0.0, color="k", linewidth=0.8)
    rank_ax.set_yticks(positions, list(ranked.index))
    rank_ax.invert_yaxis()
    rank_ax.set_xlabel(label)
    rank_ax.set_title(f"Corrections (best: {adequacy.best})")

    # 3. the best (or top-ranked) correction over time
    # the re-profiled correction: `best`, or the top-ranked one
    shown = adequacy.best if adequacy.best != "base" else adequacy._profiled  # noqa: SLF001
    if shown is not None:
        correction = adequacy.correction(shown)
        for data_set in correction.index.unique(level=0):
            part = correction.xs(data_set, level=0)
            for term in part.columns:
                corr_ax.plot(
                    np.asarray(part.index, dtype=float),
                    part[term],
                    label=f"{data_set}: {term}",
                )
        corr_ax.legend(fontsize="small")
        corr_ax.set_title(f"Correction {shown}")
    corr_ax.set_xlabel("time")
    corr_ax.set_ylabel("contribution")
    return fig, axs
