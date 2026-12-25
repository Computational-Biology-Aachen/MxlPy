# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Compare simulations of two or more models.

References
----------
- Leaf order of the clustered trajectories: Bar-Joseph, Gifford & Jaakkola (2001). Fast
  optimal leaf ordering for hierarchical clustering. Bioinformatics 17(suppl. 1).
  https://doi.org/10.1093/bioinformatics/17.suppl_1.S22
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from wadler_lindig import pformat

from mxlpy import plot
from mxlpy.simulation import OdeSimulation, Simulation
from mxlpy.simulator import Simulator

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy.types import ArrayLike

__all__ = [
    "ProtocolComparison",
    "SteadyStateComparison",
    "TimeCourseComparison",
    "TrajectorySimilarity",
    "protocol_time_courses",
    "steady_states",
    "time_courses",
    "trajectory_similarity",
]


@dataclass
class SteadyStateComparison:
    """Compare two steady states."""

    res1: Simulation
    res2: Simulation

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    @property
    def variables(self) -> pd.DataFrame:
        """Compare the steady state variables."""
        ss1 = self.res1.get_variables().iloc[-1]
        ss2 = self.res2.get_variables().iloc[-1]
        diff = ss2 - ss1
        return pd.DataFrame(
            {"m1": ss1, "m2": ss2, "diff": diff, "rel_diff": diff / ss1}
        )

    @property
    def fluxes(self) -> pd.DataFrame:
        """Compare the steady state fluxes."""
        ss1 = self.res1.get_fluxes().iloc[-1]
        ss2 = self.res2.get_fluxes().iloc[-1]
        diff = ss2 - ss1
        return pd.DataFrame(
            {"m1": ss1, "m2": ss2, "diff": diff, "rel_diff": diff / ss1}
        )

    @property
    def all(self) -> pd.DataFrame:
        """Compare both steady-state variables and fluxes."""
        ss1 = self.res1.get_combined().iloc[-1]
        ss2 = self.res2.get_combined().iloc[-1]
        diff = ss2 - ss1
        return pd.DataFrame(
            {"m1": ss1, "m2": ss2, "diff": diff, "rel_diff": diff / ss1}
        )

    def plot_variables(self, title: str = "Variables") -> plot.FigAxs:
        """Plot the relative difference of steady-state variables.

        Parameters
        ----------
        title
            Title for the plot.

        """
        fig, axs = plot.bars_autogrouped(self.variables["rel_diff"], ylabel="")
        plot.grid_labels(axs, ylabel="Relative difference")
        fig.suptitle(title)
        return fig, axs

    def plot_fluxes(self, title: str = "Fluxes") -> plot.FigAxs:
        """Plot the relative difference of steady-state fluxes.

        Parameters
        ----------
        title
            Title for the plot.

        """
        fig, axs = plot.bars_autogrouped(self.fluxes["rel_diff"], ylabel="")
        plot.grid_labels(axs, ylabel="Relative difference")
        fig.suptitle(title)
        return fig, axs

    def plot_all(self, title: str = "Variables and Fluxes") -> plot.FigAxs:
        """Plot the relative difference of steady-state variables and fluxes.

        Parameters
        ----------
        title
            Title for the plot.

        """
        combined = self.all

        fig, axs = plot.bars_autogrouped(combined["rel_diff"], ylabel="")
        plot.grid_labels(axs, ylabel="Relative difference")
        fig.suptitle(title)
        return fig, axs


@dataclass
class TimeCourseComparison:
    """Compare two time courses."""

    res1: Simulation
    res2: Simulation

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    # @property
    # def variables(self) -> pd.DataFrame:
    #     """Compare the steady state variables."""
    #     ss1 = self.res1.get_variables()
    #     ss2 = self.res2.get_variables()
    #     diff = ss2 - ss1
    #     return pd.DataFrame(
    #         {"m1": ss1, "m2": ss2, "diff": diff, "rel_diff": diff / ss1}
    #     )

    # @property
    # def fluxes(self) -> pd.DataFrame:
    #     """Compare the steady state fluxes."""
    #     ss1 = self.res1.get_fluxes()
    #     ss2 = self.res2.get_fluxes()
    #     diff = ss2 - ss1
    #     return pd.DataFrame(
    #         {"m1": ss1, "m2": ss2, "diff": diff, "rel_diff": diff / ss1}
    #     )

    def plot_variables_relative_difference(self) -> plot.FigAxs:
        """Plot the relative difference of time course variables."""
        c1 = self.res1.variables
        c2 = self.res2.variables

        rel_diff = ((c2.loc[:, cast(list[str], c1.columns)] - c1) / c1).fillna(0)
        fig, axs = plot.line_autogrouped(rel_diff, ylabel="")
        plot.grid_labels(axs, ylabel="Relative difference")
        fig.suptitle("Variables")
        return fig, axs

    def plot_fluxes_relative_difference(self) -> plot.FigAxs:
        """Plot the relative difference of time course fluxes."""
        v1 = self.res1.fluxes
        v2 = self.res2.fluxes

        rel_diff = ((v2.loc[:, cast(list[str], v1.columns)] - v1) / v1).fillna(0)
        fig, axs = plot.line_autogrouped(rel_diff, ylabel="")
        plot.grid_labels(axs, ylabel="Relative difference")
        fig.suptitle("Fluxes")
        return fig, axs


@dataclass
class ProtocolComparison:
    """Compare two protocol time courses."""

    res1: Simulation
    res2: Simulation
    protocol: pd.DataFrame

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    # @property
    # def variables(self) -> pd.DataFrame:
    #     """Compare the steady state variables."""
    #     ss1 = self.res1.get_variables()
    #     ss2 = self.res2.get_variables()
    #     diff = ss2 - ss1
    #     return pd.DataFrame(
    #         {"m1": ss1, "m2": ss2, "diff": diff, "rel_diff": diff / ss1}
    #     )

    # @property
    # def fluxes(self) -> pd.DataFrame:
    #     """Compare the steady state fluxes."""
    #     ss1 = self.res1.get_fluxes()
    #     ss2 = self.res2.get_fluxes()
    #     diff = ss2 - ss1
    #     return pd.DataFrame(
    #         {"m1": ss1, "m2": ss2, "diff": diff, "rel_diff": diff / ss1}
    #     )

    def plot_variables_relative_difference(
        self,
        shade_protocol_variable: str | None = None,
    ) -> plot.FigAxs:
        """Plot the relative difference of time course variables.

        Parameters
        ----------
        shade_protocol_variable
            Protocol variable name to shade on the plot. If None, no shading.

        """
        c1 = self.res1.variables
        c2 = self.res2.variables

        rel_diff = ((c2.loc[:, cast(list[str], c1.columns)] - c1) / c1).fillna(0)
        fig, axs = plot.line_autogrouped(rel_diff, ylabel="")
        plot.grid_labels(axs, ylabel="Relative difference")
        fig.suptitle("Variables")

        if shade_protocol_variable is not None:
            protocol = self.protocol[shade_protocol_variable]
            for ax in axs:
                plot.shade_protocol(protocol=protocol, ax=ax)
        return fig, axs

    def plot_fluxes_relative_difference(
        self,
        shade_protocol_variable: str | None = None,
    ) -> plot.FigAxs:
        """Plot the relative difference of time course fluxes.

        Parameters
        ----------
        shade_protocol_variable
            Protocol variable name to shade on the plot. If None, no shading.

        """
        v1 = self.res1.fluxes
        v2 = self.res2.fluxes

        rel_diff = ((v2.loc[:, cast(list[str], v1.columns)] - v1) / v1).fillna(0)
        fig, axs = plot.line_autogrouped(rel_diff, ylabel="")
        plot.grid_labels(axs, ylabel="Relative difference")
        fig.suptitle("Fluxes")

        if shade_protocol_variable is not None:
            protocol = self.protocol[shade_protocol_variable]
            for ax in axs:
                plot.shade_protocol(protocol=protocol, ax=ax)
        return fig, axs


def steady_states(
    m1: KineticModelBuilder, m2: KineticModelBuilder
) -> SteadyStateComparison:
    """Compare the steady states of two models.

    Parameters
    ----------
    m1
        First model.
    m2
        Second model.

    """
    return SteadyStateComparison(
        res1=Simulator(m1).simulate_to_steady_state().get_result().unwrap_or_err(),
        res2=Simulator(m2).simulate_to_steady_state().get_result().unwrap_or_err(),
    )


def time_courses(
    m1: KineticModelBuilder, m2: KineticModelBuilder, time_points: ArrayLike
) -> TimeCourseComparison:
    """Compare the time courses of two models.

    Parameters
    ----------
    m1
        First model.
    m2
        Second model.
    time_points
        Array of time points to simulate.

    """
    return TimeCourseComparison(
        res1=Simulator(m1)
        .simulate_time_course(time_points=time_points)
        .get_result()
        .unwrap_or_err(),
        res2=Simulator(m2)
        .simulate_time_course(time_points=time_points)
        .get_result()
        .unwrap_or_err(),
    )


def protocol_time_courses(
    m1: KineticModelBuilder,
    m2: KineticModelBuilder,
    protocol: pd.DataFrame,
) -> ProtocolComparison:
    """Compare the protocol time courses of two models.

    Parameters
    ----------
    m1
        First model.
    m2
        Second model.
    protocol
        DataFrame defining the protocol steps.

    """
    return ProtocolComparison(
        res1=Simulator(m1)
        .simulate_protocol(protocol=protocol)
        .get_result()
        .unwrap_or_err(),
        res2=Simulator(m2)
        .simulate_protocol(protocol=protocol)
        .get_result()
        .unwrap_or_err(),
        protocol=protocol,
    )


@dataclass
class TrajectorySimilarity:
    """Pairwise linear similarity of trajectories.

    Attributes
    ----------
    r2
        R² of the linear regression with intercept of every trajectory onto
        every other, the minimum over all results (variables by variables).
        NaN where a trajectory is constant in every result.
    order
        Variables ordered by hierarchical clustering on 1 - R², so similar
        trajectories are neighbours.

    """

    r2: pd.DataFrame
    order: list[str]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def groups(self, threshold: float = 0.99) -> list[list[str]]:
        """Groups of trajectories linked by R² ≥ `threshold`.

        Connected components of the graph with an edge for every pair above
        the threshold, in `order`; single variables are left out. Each group
        is a candidate for lumping into fewer states.

        Parameters
        ----------
        threshold
            Minimal R² for two trajectories to count as scaled copies

        """
        r2 = self.r2.loc[self.order, self.order].to_numpy()
        adjacency = np.nan_to_num(r2, nan=0.0) >= threshold
        _, labels = connected_components(adjacency, directed=False)
        groups: dict[int, list[str]] = {}
        for name, label in zip(self.order, labels, strict=True):
            groups.setdefault(int(label), []).append(name)
        return [g for g in groups.values() if len(g) > 1]


def _r2_finite(x: np.ndarray) -> np.ndarray:
    centred = x - x.mean(axis=0)
    norm = np.sqrt((centred**2).sum(axis=0))
    scale = np.abs(x).max(axis=0, initial=0.0)
    norm[norm <= 1e-12 * np.sqrt(len(x)) * (1.0 + scale)] = np.nan
    r = (centred.T @ centred) / np.outer(norm, norm)
    return np.clip(r**2, 0.0, 1.0)


def _r2(values: pd.DataFrame) -> np.ndarray:
    """R² of every pair of columns, over the rows where both are finite."""
    x = values.to_numpy(dtype=float)
    finite = np.isfinite(x)
    if finite.all():
        return _r2_finite(x)
    if empty := [
        k for k, f in zip(values.columns, finite.T, strict=True) if not f.any()
    ]:
        msg = f"Trajectories without any finite value (failed simulation?): {empty}"
        raise ValueError(msg)
    n = x.shape[1]
    r2 = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i, n):
            rows = finite[:, i] & finite[:, j]
            if rows.sum() < 2:  # noqa: PLR2004, a line needs two points
                continue
            r2[i, j] = r2[j, i] = _r2_finite(x[rows][:, [i, j]])[0, 1]
    return r2


def trajectory_similarity(
    results: Simulation
    | OdeSimulation
    | pd.DataFrame
    | Iterable[Simulation | OdeSimulation | pd.DataFrame],
    *,
    variables: list[str] | None = None,
) -> TrajectorySimilarity:
    """Pairwise linear similarity of trajectories, a hint for model reduction.

    For every pair of trajectories x_i, x_j the R² of x_j ≈ a·x_i + b,
    which for a linear regression with intercept is the squared correlation.
    With several results (e.g. conditions or mutants) the minimum is taken,
    since a reduction has to hold in every one of them. Pairs with R² ≈ 1
    behave as scaled copies of each other: fast equilibria, redundant
    intermediates or conserved pools, candidates for lumping states.

    Trajectories constant within a result (up to round-off) don't constrain
    the pair there; R² is NaN only if they are constant in every result.
    Missing values (NaN) are skipped pairwise.

    Examples
    --------
        >>> sim = trajectory_similarity([res_ctrl, res_mutant])
        >>> sim.groups(threshold=0.99)
        [["A", "A_bound"]]

    Parameters
    ----------
    results
        One or several simulation results, or DataFrames of trajectories
        (time by name)
    variables
        Names of the trajectories to compare, by default the model's
        variables (or all columns of a DataFrame). Derived variables and
        readouts can be given explicitly.

    Returns
    -------
    TrajectorySimilarity
        Minimal R² by pair and the clustering order

    """
    if isinstance(results, (pd.DataFrame, Simulation, OdeSimulation)):
        results = [results]
    tables: list[pd.DataFrame] = []
    for res in results:
        if isinstance(res, pd.DataFrame):
            tables.append(res)
            names = list(res.columns)
        else:
            tables.append(res.variables)
            names = res.model.get_variable_names()
        if variables is None:
            variables = names
    if not tables or variables is None:
        msg = "No results given"
        raise ValueError(msg)
    for table in tables:
        if missing := [k for k in variables if k not in table.columns]:
            msg = f"Trajectories missing from a result: {missing}"
            raise KeyError(msg)

    r2 = np.fmin.reduce([_r2(t.loc[:, variables]) for t in tables])
    np.fill_diagonal(r2, 1.0)

    if len(variables) > 1:
        distance = 1.0 - np.nan_to_num(r2, nan=0.0)
        np.fill_diagonal(distance, 0.0)
        tree = linkage(
            squareform(distance, checks=False), method="average", optimal_ordering=True
        )
        order = [variables[i] for i in leaves_list(tree)]
    else:
        order = list(variables)
    return TrajectorySimilarity(
        r2=pd.DataFrame(r2, index=variables, columns=variables), order=order
    )
