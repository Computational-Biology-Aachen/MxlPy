# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Reaction carousel."""

from __future__ import annotations

import itertools as it
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import pandas as pd
from wadler_lindig import pformat

import mxlpy.fit.abstract
from mxlpy import fit, parallel, scan
from mxlpy.fit import losses
from mxlpy.fit._ensemble import _check_kind
from mxlpy.fit.residuals import (
    protocol_time_course_residual,
    steady_state_residual,
    time_course_residual,
)
from mxlpy.runners import DynamicRunner, KineticRunner, SteadyStateRunner

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy.distributions import Prior
    from mxlpy.fit.abstract import PostprocessFn
    from mxlpy.fit.callbacks import Callback
    from mxlpy.fit.penalties import Penalty
    from mxlpy.minimizers.abstract import Bounds, LossFn, MinimizerProtocol
    from mxlpy.simulation import Simulation
    from mxlpy.types import Array, RateFn

__all__ = [
    "Carousel",
    "CarouselSteadyState",
    "CarouselTimeCourse",
    "ReactionTemplate",
    "carousel_protocol_time_course",
    "carousel_steady_state",
    "carousel_time_course",
]


@dataclass
class ReactionTemplate:
    """Template for a reaction in a model."""

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    fn: RateFn
    args: list[str]
    additional_parameters: dict[str, float] = field(default_factory=dict)


@dataclass
class CarouselSteadyState:
    """Time course of a carousel simulation."""

    carousel: list[KineticModelBuilder]
    results: list[Simulation]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def get_variables_by_model(self) -> pd.DataFrame:
        """Get the variables of the time course results, indexed by model."""
        return pd.DataFrame(
            {i: r.variables.iloc[-1] for i, r in enumerate(self.results)}
        ).T


@dataclass
class CarouselTimeCourse:
    """Time course of a carousel simulation."""

    carousel: list[KineticModelBuilder]
    results: list[Simulation]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def get_variables_by_model(self) -> pd.DataFrame:
        """Get the variables of the time course results, indexed by model."""
        return pd.concat({i: r.variables for i, r in enumerate(self.results)})


def _dict_product[T1, T2](d: Mapping[T1, Iterable[T2]]) -> Iterable[dict[T1, T2]]:
    yield from (dict(zip(d.keys(), x, strict=True)) for x in it.product(*d.values()))


def _make_reaction_carousel(
    model: KineticModelBuilder, rxns: dict[str, list[ReactionTemplate]]
) -> Iterable[KineticModelBuilder]:
    for d in _dict_product(rxns):
        new = deepcopy(model)
        for rxn, template in d.items():
            new.add_parameters(template.additional_parameters)
            new.update_reaction(name=rxn, fn=template.fn, args=template.args)
        yield new


class Carousel:
    """A carousel of models with different reaction templates."""

    variants: list[KineticModelBuilder]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def __init__(
        self,
        model: KineticModelBuilder,
        variants: dict[str, list[ReactionTemplate]],
    ) -> None:
        """Initialize the carousel with a model and reaction templates."""
        self.variants = list(
            _make_reaction_carousel(
                model=model,
                rxns=variants,
            )
        )

    def time_course(
        self,
        time_points: Array,
        *,
        y0: dict[str, float] | None = None,
        runner: DynamicRunner[KineticModelBuilder, Simulation] | None = None,
        timeout: float | None = None,
    ) -> CarouselTimeCourse:
        """Simulate the carousel of models over a time course.

        Parameters
        ----------
        time_points
            Array of time points to simulate.
        y0
            Initial values for variables. If None, uses model defaults.
        runner
            How each variant is simulated, see `mxlpy.runners`.
            Defaults to `KineticRunner()`.
        timeout
            Timeout in seconds for each parallel worker.

        """
        results = [
            i[1]
            for i in parallel.parallelise(
                partial(
                    scan._time_course_worker,  # noqa: SLF001
                    time_points=time_points,
                    runner=KineticRunner() if runner is None else runner,
                ),
                list(enumerate(scan._copy_with_y0(i, y0) for i in self.variants)),  # noqa: SLF001
                timeout=timeout,
            )
        ]

        return CarouselTimeCourse(
            carousel=self.variants,
            results=results,
        )

    def protocol(
        self,
        protocol: pd.DataFrame,
        *,
        y0: dict[str, float] | None = None,
        runner: DynamicRunner[KineticModelBuilder, Simulation] | None = None,
        timeout: float | None = None,
    ) -> CarouselTimeCourse:
        """Simulate the carousel of models over a protocol time course.

        Parameters
        ----------
        protocol
            DataFrame defining the protocol steps.
        y0
            Initial values for variables. If None, uses model defaults.
        runner
            How each variant is simulated, see `mxlpy.runners`.
            Defaults to `KineticRunner()`.
        timeout
            Timeout in seconds for each parallel worker.

        """
        results = [
            i[1]
            for i in parallel.parallelise(
                partial(
                    scan._protocol_worker,  # noqa: SLF001
                    protocol=protocol,
                    time_points_per_step=10,
                    runner=KineticRunner() if runner is None else runner,
                ),
                list(enumerate(scan._copy_with_y0(i, y0) for i in self.variants)),  # noqa: SLF001
                timeout=timeout,
            )
        ]

        return CarouselTimeCourse(
            carousel=self.variants,
            results=results,
        )

    def protocol_time_course(
        self,
        protocol: pd.DataFrame,
        time_points: Array,
        *,
        y0: dict[str, float] | None = None,
        runner: DynamicRunner[KineticModelBuilder, Simulation] | None = None,
        timeout: float | None = None,
    ) -> CarouselTimeCourse:
        """Simulate the carousel of models over a protocol time course.

        Parameters
        ----------
        protocol
            DataFrame defining the protocol steps.
        time_points
            Array of time points to simulate within each protocol step.
        y0
            Initial values for variables. If None, uses model defaults.
        runner
            How each variant is simulated, see `mxlpy.runners`.
            Defaults to `KineticRunner()`.
        timeout
            Timeout in seconds for each parallel worker.

        """
        results = [
            i[1]
            for i in parallel.parallelise(
                partial(
                    scan._protocol_time_course_worker,  # noqa: SLF001
                    protocol=protocol,
                    time_points=time_points,
                    runner=KineticRunner() if runner is None else runner,
                ),
                list(enumerate(scan._copy_with_y0(i, y0) for i in self.variants)),  # noqa: SLF001
                timeout=timeout,
            )
        ]

        return CarouselTimeCourse(
            carousel=self.variants,
            results=results,
        )

    def steady_state(
        self,
        *,
        y0: dict[str, float] | None = None,
        runner: SteadyStateRunner[KineticModelBuilder, Simulation] | None = None,
        timeout: float | None = None,
    ) -> CarouselSteadyState:
        """Simulate the carousel of models to steady state.

        Parameters
        ----------
        y0
            Initial values for variables. If None, uses model defaults.
        runner
            How each variant is simulated, see `mxlpy.runners`.
            Defaults to `KineticRunner()`.
        timeout
            Timeout in seconds for each parallel worker.

        """
        results = [
            i[1]
            for i in parallel.parallelise(
                partial(
                    scan._steady_state_worker,  # noqa: SLF001
                    runner=KineticRunner() if runner is None else runner,
                ),
                list(enumerate(scan._copy_with_y0(i, y0) for i in self.variants)),  # noqa: SLF001
                timeout=timeout,
            )
        ]

        return CarouselSteadyState(
            carousel=self.variants,
            results=results,
        )


###############################################################################
# Ensemble / carousel
# This is multi-model, single data fitting, where the models share parameters
###############################################################################


def carousel_steady_state(
    carousel: Carousel,
    *,
    p0: dict[str, float],
    data: pd.Series | fit.Condition,
    minimizer: MinimizerProtocol,
    y0: dict[str, float] | None = None,
    residual_fn: mxlpy.fit.abstract.FitResidual = steady_state_residual,
    runner: SteadyStateRunner[KineticModelBuilder, Simulation] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> mxlpy.fit.abstract.EnsembleFit:
    """Fit model parameters to steady-state experimental data over a carousel.

    Examples
    --------
        >>> fit.carousel_steady_state(
        ...     carousel,
        ...     p0={
        ...         "beta": 0.1,
        ...         "gamma": 0.1,
        ...     },
        ...     data=data,
        ...     minimizer=fit.LocalScipyMinimizer(),
        ... )

    Parameters
    ----------
    carousel
        Model carousel to fit
    p0
        Initial parameter guesses as {parameter_name: value}
    data
        Experimental data, or a `fit.Condition` whose y0, protocol,
        parameters (set in every variant) and noise (`GaussianNll(noise)`
        loss) apply. With a scenario, each variant is fitted to the
        scenario's run (its root edits on a copy), with the scenario's own
        residual (no `residual_fn`, `y0` or `protocol`); the fit's model is
        the unedited variant with the condition's parameters and the
        fitted values
    y0
        Initial conditions as {species_name: value}
    minimizer
        Function to minimize fitting error
    residual_fn
        Function to calculate fitting error
    runner
        How the model is simulated, see `mxlpy.runners`.
        Defaults to the default runner of the model builder.
    loss_fn
        Loss function to use for residual calculation
    postprocess_fn
        Function applied to the combined simulation result before the loss is
        calculated, e.g. to compute quantities derived from the whole time
        series. Its output has to contain the data columns.
    time_points_per_step
        Number of time points per step in the protocol
    bounds
        Mapping of bounds per parameter
    prior
        Prior per fitted parameter (`mxlpy.distributions`), whose negative log
        densities are added to the loss (maximum a posteriori with a
        `GaussianNll` loss, regularisation with others). Parameters without
        one are unpenalised. Same mapping as for `mcmc`
    penalty
        Further penalties added to the loss, see `mxlpy.fit.Penalty`, e.g.
        `PriorPenalty(prior, weight=...)` to weight priors against a
        heuristic loss
    as_deepcopy
        Whether to copy the model to avoid overwriting the state
    parallel
        Whether to fit the variants in parallel (default: True)
    timeout
        Timeout in seconds for each parallel worker
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every variant's fit, whose `start` is the variant's index, see
        `mxlpy.fit.callbacks`. Has to be picklable with `parallel=True`,
        like `fit.JsonlCallback`

    Returns
    -------
        Ensemble fit object

    """
    _check_kind(data, prefix="carousel", kind="steadyState")
    return fit.ensemble_steady_state(
        carousel.variants,
        p0=p0,
        data=data,
        minimizer=minimizer,
        y0=y0,
        residual_fn=residual_fn,
        runner=runner,
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
        bounds=bounds,
        prior=prior,
        penalty=penalty,
        as_deepcopy=as_deepcopy,
        parallel=parallel,
        timeout=timeout,
        callback=callback,
    )


def carousel_time_course(
    carousel: Carousel,
    *,
    p0: dict[str, float],
    data: pd.DataFrame | fit.Condition,
    minimizer: MinimizerProtocol,
    y0: dict[str, float] | None = None,
    residual_fn: mxlpy.fit.abstract.FitResidual = time_course_residual,
    runner: DynamicRunner[KineticModelBuilder, Simulation] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> mxlpy.fit.abstract.EnsembleFit:
    """Fit model parameters to time course of experimental data over a carousel.

    Time points are taken from the data.

    Examples
    --------
        >>> fit.carousel_time_course(
        ...     carousel,
        ...     p0={
        ...         "beta": 0.1,
        ...         "gamma": 0.1,
        ...     },
        ...     data=data,
        ...     minimizer=fit.LocalScipyMinimizer(),
        ... )

    Parameters
    ----------
    carousel
        Model carousel to fit
    p0
        Initial parameter guesses as {parameter_name: value}
    data
        Experimental data, or a `fit.Condition` whose y0, protocol,
        parameters (set in every variant) and noise (`GaussianNll(noise)`
        loss) apply. With a scenario, each variant is fitted to the
        scenario's run (its root edits on a copy), with the scenario's own
        residual (no `residual_fn`, `y0` or `protocol`); the fit's model is
        the unedited variant with the condition's parameters and the
        fitted values
    y0
        Initial conditions as {species_name: value}
    minimizer
        Function to minimize fitting error
    residual_fn
        Function to calculate fitting error
    runner
        How the model is simulated, see `mxlpy.runners`.
        Defaults to the default runner of the model builder.
    loss_fn
        Loss function to use for residual calculation
    postprocess_fn
        Function applied to the combined simulation result before the loss is
        calculated, e.g. to compute quantities derived from the whole time
        series. Its output has to contain the data columns.
    time_points_per_step
        Number of time points per step in the protocol
    bounds
        Mapping of bounds per parameter
    prior
        Prior per fitted parameter (`mxlpy.distributions`), whose negative log
        densities are added to the loss (maximum a posteriori with a
        `GaussianNll` loss, regularisation with others). Parameters without
        one are unpenalised. Same mapping as for `mcmc`
    penalty
        Further penalties added to the loss, see `mxlpy.fit.Penalty`, e.g.
        `PriorPenalty(prior, weight=...)` to weight priors against a
        heuristic loss
    as_deepcopy
        Whether to copy the model to avoid overwriting the state
    parallel
        Whether to fit the variants in parallel (default: True)
    timeout
        Timeout in seconds for each parallel worker
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every variant's fit, whose `start` is the variant's index, see
        `mxlpy.fit.callbacks`. Has to be picklable with `parallel=True`,
        like `fit.JsonlCallback`

    Returns
    -------
        Ensemble fit object

    """
    _check_kind(data, prefix="carousel", kind="timeCourse")
    return fit.ensemble_time_course(
        carousel.variants,
        p0=p0,
        data=data,
        minimizer=minimizer,
        y0=y0,
        residual_fn=residual_fn,
        runner=runner,
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
        bounds=bounds,
        prior=prior,
        penalty=penalty,
        as_deepcopy=as_deepcopy,
        parallel=parallel,
        timeout=timeout,
        callback=callback,
    )


def carousel_protocol_time_course(
    carousel: Carousel,
    *,
    p0: dict[str, float],
    data: pd.DataFrame | fit.Condition,
    minimizer: MinimizerProtocol,
    protocol: pd.DataFrame | None = None,
    y0: dict[str, float] | None = None,
    residual_fn: mxlpy.fit.abstract.FitResidual = protocol_time_course_residual,
    runner: DynamicRunner[KineticModelBuilder, Simulation] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> mxlpy.fit.abstract.EnsembleFit:
    """Fit model parameters to time course of experimental data over a protocol.

    Time points of protocol time course are taken from the data.

    Examples
    --------
        >>> fit.carousel_protocol_time_course(
        ...     carousel,
        ...     p0={
        ...         "beta": 0.1,
        ...         "gamma": 0.1,
        ...     },
        ...     protocol=protocol,
        ...     data=data,
        ...     minimizer=fit.LocalScipyMinimizer(),
        ... )

    Parameters
    ----------
    carousel
        Model carousel to fit
    p0
        Initial parameter guesses as {parameter_name: value}
    data
        Experimental time course data, or a `fit.Condition`, see
        `carousel_steady_state` (a scenario has to record a protocol)
    protocol
        Experimental protocol, unless the condition has one (or a scenario)
    y0
        Initial conditions as {species_name: value}
    minimizer
        Function to minimize fitting error
    residual_fn
        Function to calculate fitting error
    runner
        How the model is simulated, see `mxlpy.runners`.
        Defaults to the default runner of the model builder.
    loss_fn
        Loss function to use for residual calculation
    postprocess_fn
        Function applied to the combined simulation result before the loss is
        calculated, e.g. to compute quantities derived from the whole time
        series. Its output has to contain the data columns.
    time_points_per_step
        Number of time points per step in the protocol
    bounds
        Mapping of bounds per parameter
    prior
        Prior per fitted parameter (`mxlpy.distributions`), whose negative log
        densities are added to the loss (maximum a posteriori with a
        `GaussianNll` loss, regularisation with others). Parameters without
        one are unpenalised. Same mapping as for `mcmc`
    penalty
        Further penalties added to the loss, see `mxlpy.fit.Penalty`, e.g.
        `PriorPenalty(prior, weight=...)` to weight priors against a
        heuristic loss
    as_deepcopy
        Whether to copy the model to avoid overwriting the state
    parallel
        Whether to fit the variants in parallel (default: True)
    timeout
        Timeout in seconds for each parallel worker
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every variant's fit, whose `start` is the variant's index, see
        `mxlpy.fit.callbacks`. Has to be picklable with `parallel=True`,
        like `fit.JsonlCallback`

    Returns
    -------
        Ensemble fit object

    """
    _check_kind(data, prefix="carousel", kind="protocol")
    return fit.ensemble_protocol_time_course(
        carousel.variants,
        p0=p0,
        data=data,
        minimizer=minimizer,
        protocol=protocol,
        y0=y0,
        residual_fn=residual_fn,
        runner=runner,
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
        bounds=bounds,
        prior=prior,
        penalty=penalty,
        as_deepcopy=as_deepcopy,
        parallel=parallel,
        timeout=timeout,
        callback=callback,
    )
