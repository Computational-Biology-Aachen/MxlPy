# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Model for Metabolic System Representation.

This module provides the core Model class and supporting functionality for representing
metabolic models, including reactions, variables, parameters and derived quantities.

"""

from __future__ import annotations

import copy
import inspect
import itertools as it
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Self, cast, overload

import numpy as np
import pandas as pd
import sympy
from wadler_lindig import pformat

from mxlpy import _topo
from mxlpy._hidden_states import HiddenStates, HiddenStatesMixin
from mxlpy._terms import TermNode, TermsMixin, corrected_fluxes, lower_terms
from mxlpy.dsl import from_dsl
from mxlpy.meta.source_tools import fn_to_sympy_expr
from mxlpy.meta.sympy_tools import (
    fn_and_args,
    list_of_symbols,
    stoichiometries_to_sympy,
    to_stoichiometry,
    updated_fn_and_args,
)
from mxlpy.surrogates.abstract import AbstractSurrogate, SurrogateProtocol
from mxlpy.types import (
    Annotation,
    Derived,
    Event,
    InitialAssignment,
    Parameter,
    Reaction,
    Readout,
    Slider,
    StructureToken,
    Term,
    Variable,
    _calculate_ieee,
)
from mxlpy.unit_inference import (
    MdText,
    UnitInference,
    _fmt_failed,
    _fmt_success,
    _latex_view,
    unit_of,
    unit_of_expr,
)
from mxlpy.unit_inference import (
    infer_units as _infer_units,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from sympy.physics.units.quantities import Quantity

    from mxlpy.types import Callable, Param, RateFn, RetType

LOGGER = logging.getLogger(__name__)

__all__ = [
    "ArityMismatchError",
    "Failure",
    "KineticModelBuilder",
    "LOGGER",
    "ModelCache",
    "TableView",
    "UnitCheck",
]


@dataclass
class Failure:
    """Unit test failure."""

    expected: sympy.Expr
    obtained: sympy.Expr

    @property
    def difference(self) -> sympy.Expr:
        """Difference between expected and obtained unit."""
        return self.expected / self.obtained  # type: ignore


@dataclass
class UnitCheck:
    """Container for unit check.

    Attributes
    ----------
    per_variable
        Check of every flux and term contribution by the variable it enters
    assumed_consistent
        Contributions of hidden-state blocks. Their scales are plain floats
        assumed to carry the units of the inputs and targets, so these are
        consistent by construction and marked as correct.

    """

    per_variable: dict[str, dict[str, bool | Failure | None]]
    assumed_consistent: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def correct_diff_eqs(self) -> dict[str, bool]:
        """Get all correctly annotated reactions by variable."""
        return {
            var: all(isinstance(i, bool) for i in checks.values())
            for var, checks in self.per_variable.items()
        }

    def report(self) -> MdText:
        """Export check as markdown report."""
        report = ["## Type check"]
        for diff_eq, res in self.correct_diff_eqs().items():
            txt = _fmt_success("Correct") if res else _fmt_failed("Failed")
            report.append(f"\n### d{diff_eq}dt: {txt}")

            if res:
                continue
            for k, v in self.per_variable[diff_eq].items():
                match v:
                    case bool():
                        continue
                    case None:
                        report.append(f"\n- {k}")
                        report.append("  - Failed to parse")
                    case Failure(expected, obtained):
                        report.append(f"\n- {k}")
                        report.append(f"  - expected: {_latex_view(expected)}")
                        report.append(f"  - obtained: {_latex_view(obtained)}")
                        report.append(f"  - difference: {_latex_view(v.difference)}")

        if self.assumed_consistent:
            report.append(
                "\nHidden-state block contributions assumed consistent "
                "(implicit units of their scales): "
                + ", ".join(self.assumed_consistent)
            )
        return MdText(report)


@dataclass(kw_only=True, slots=True)
class TableView:
    """Markdown view of pandas Dataframe.

    Mostly used to get nice LaTeX rendering of sympy expressions.
    """

    data: pd.DataFrame

    def __repr__(self) -> str:
        """Normal Python shell output."""
        return self.data.to_markdown()

    def _repr_markdown_(self) -> str:
        """Fancy IPython shell output.

        Looks the same as __repr__, but is handled by IPython to output
        `IPython.display.Markdown`, so looks nice
        """
        return self.data.to_markdown()


def _check_function_arity(function: Callable, arity: int) -> bool:
    """Check if the amount of arguments given fits the argument count of the function."""
    argspec = inspect.getfullargspec(function)
    # Give up on *args functions
    if argspec.varargs is not None:
        return True

    # The sane case
    if len(argspec.args) == arity:
        return True

    # It might be that the user has set some args to default values,
    # in which case they are also ok (might be kwonly as well)
    defaults = argspec.defaults
    if defaults is not None and len(argspec.args) + len(defaults) == arity:
        return True
    kwonly = argspec.kwonlyargs
    return bool(defaults is not None and len(argspec.args) + len(kwonly) == arity)


class ArityMismatchError(Exception):
    """Mismatch between python function and model arguments."""

    def __init__(self, name: str, fn: Callable, args: list[str]) -> None:
        """Format message."""
        argspec = inspect.getfullargspec(fn)

        message = f"Function arity mismatch for {name}.\n"
        message += "\n".join(
            (
                f"{i:<8.8} | {j:<10.10}"
                for i, j in [
                    ("Fn args", "Model args"),
                    ("-------", "----------"),
                    *it.zip_longest(argspec.args, args, fillvalue="---"),
                ]
            )
        )
        super().__init__(message)


def _invalidate_cache(method: Callable[Param, RetType]) -> Callable[Param, RetType]:
    """Decorator that invalidates model cache when decorated method is called.

    Parameters
    ----------
    method
        Method to wrap with cache invalidation

    Returns
    -------
        Wrapped method that clears cache before execution

    """

    def wrapper(
        *args: Param.args,
        **kwargs: Param.kwargs,
    ) -> RetType:
        self = cast(KineticModelBuilder, args[0])
        self._cache = None
        self._structure = StructureToken()
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def _invalidate_values(method: Callable[Param, RetType]) -> Callable[Param, RetType]:
    """Like `_invalidate_cache`, for methods only changing values.

    Keeps the structure token, so code generated from the structure stays
    valid. Methods that can also change the structure (e.g. setting an
    initial assignment) replace it themselves.
    """

    def wrapper(
        *args: Param.args,
        **kwargs: Param.kwargs,
    ) -> RetType:
        self = cast(KineticModelBuilder, args[0])
        self._cache = None
        return method(*args, **kwargs)

    return wrapper  # type: ignore


@dataclass(slots=True)
class ModelCache:
    """ModelCache is a class that stores various model-related data structures.

    Attributes
    ----------
    order
        Topological order of derived values, reactions / surrogates and initial assignments.
    readout_order
        Readout names in dependency order. Readouts may read each other, so
        they have to be calculated in this order, not in insertion order.
    var_names
        A list of variable names.
    parameter_values
        A dictionary mapping parameter names to their values.
    derived_parameters
        A dictionary mapping parameter names to their derived parameter objects.
    derived_variables
        A dictionary mapping variable names to their derived variable objects.
    stoich_by_cpds
        A dictionary mapping compound names to their stoichiometric coefficients.
    dyn_stoich_by_cpds
        A dictionary mapping compound names to their dynamic stoichiometric coefficients.
    dxdt
        A pandas Series representing the rate of change of variables.
    initial_conditions
        calculated initial conditions
    array_names
        Array-valued derived quantities (mxl-schemas ADR 0015): internal
        intermediates, left out of argument tables.
    term_nodes
        Contribution nodes of the terms, see `mxlpy._terms`.
    term_stoich_by_cpds
        Static coefficients the term contributions enter each derivative with.
    term_dyn_stoich_by_cpds
        Dynamic coefficients the term contributions enter each derivative with.

    """

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    order: list[str]  # mostly for debug purposes
    readout_order: list[str]
    var_names: list[str]
    dyn_order: list[str]
    base_parameter_values: dict[str, float]
    all_parameter_values: dict[str, float]
    stoich_by_cpds: dict[str, dict[str, float]]
    dyn_stoich_by_cpds: dict[str, dict[str, Derived]]
    initial_conditions: dict[str, float]
    array_names: frozenset[str] = frozenset()
    term_nodes: dict[str, TermNode] = field(default_factory=dict)
    term_stoich_by_cpds: dict[str, dict[str, float]] = field(default_factory=dict)
    term_dyn_stoich_by_cpds: dict[str, dict[str, Derived]] = field(default_factory=dict)
    hidden_nodes: dict[str, Derived] = field(default_factory=dict)


def _normalize_annotations(
    annotations: Annotation | Iterable[Annotation] | None,
) -> list[Annotation]:
    """Normalise an annotation argument into a list of annotations."""
    if annotations is None:
        return []
    if isinstance(annotations, Annotation):
        return [annotations]
    return list(annotations)


@dataclass(slots=True)
class KineticModelBuilder(TermsMixin, HiddenStatesMixin):
    """Represents a metabolic model.

    Attributes
    ----------
    _ids
        Dictionary mapping internal IDs to names.
    _variables
        Dictionary of model variables and their initial values.
    _parameters
        Dictionary of model parameters and their values.
    _derived
        Dictionary of derived quantities.
    _readouts
        Dictionary of readout functions.
    _reactions
        Dictionary of reactions in the model.
    _surrogates
        Dictionary of surrogate models.
    _terms
        Terms rewriting derivatives or reaction rates, in insertion order.
    _cache
        Cache for storing model-related data structures.
    _data
        Named references to data sets

    """

    _ids: dict[str, str] = field(default_factory=dict, repr=False)
    _cache: ModelCache | None = field(default=None, repr=False)
    _structure: StructureToken = field(
        default_factory=StructureToken, repr=False, compare=False
    )
    _variables: dict[str, Variable] = field(default_factory=dict)
    _parameters: dict[str, Parameter] = field(default_factory=dict)
    _derived: dict[str, Derived] = field(default_factory=dict)
    _readouts: dict[str, Readout] = field(default_factory=dict)
    _reactions: dict[str, Reaction] = field(default_factory=dict)
    _surrogates: dict[str, SurrogateProtocol] = field(default_factory=dict)
    _data: dict[str, pd.Series | pd.DataFrame] = field(default_factory=dict)
    _annotations: list[Annotation] = field(default_factory=list)
    _events: dict[str, Event] = field(default_factory=dict)
    _terms: dict[str, Term] = field(default_factory=dict)
    _hidden_states: dict[str, HiddenStates] = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def annotate_model(self, annotations: Annotation | Iterable[Annotation]) -> Self:
        """Attach MIRIAM model-level annotations to the model.

        Examples
        --------
            >>> model.annotate_model(
            ...     Annotation(
            ...         uri="https://identifiers.org/biomodels.db:BIOMD0000000048",
            ...         predicate="isDerivedFrom",
            ...     )
            ... )

        Parameters
        ----------
        annotations
            A single annotation or an iterable of annotations describing the
            model. Use ``bqmodel`` qualifiers as the predicate.

        Returns
        -------
        Self
            The instance of the model with the added model-level annotations.

        """
        self._annotations.extend(_normalize_annotations(annotations))
        return self

    def get_annotations(self) -> list[Annotation]:
        """Return the model-level annotations.

        Returns
        -------
        list[Annotation]
            The model-level annotations.

        """
        return self._annotations

    ###########################################################################
    # Cache
    ###########################################################################

    def _create_cache(self) -> ModelCache:
        """Creates and initializes the model cache.

        This method constructs a cache that includes parameter values, stoichiometry
        by compounds, dynamic stoichiometry by compounds, derived variables, and
        derived parameters. It processes the model's parameters, variables, derived
        elements, reactions, and surrogates to populate the cache.

        Returns
        -------
        ModelCache
            An instance of ModelCache containing the initialized cache data.

        """
        parameter_names = set(self._parameters)
        # Data is constant over a run, so whatever only reads data and
        # parameters is static. Later this also includes static derived.
        all_parameter_names = parameter_names | set(self._data)

        base_parameter_values: dict[str, float] = {
            k: val
            for k, v in self._parameters.items()
            if not isinstance(val := v.value, InitialAssignment)
        }
        base_variable_values: dict[str, float] = {
            k: float(init)
            for k, v in self._variables.items()
            if not isinstance(init := v.initial_value, InitialAssignment)
        } | self._hidden_state_initial_values()
        # Weights are constant over a run, like parameters
        weights = self.get_weight_values()
        all_parameter_names |= set(weights)
        hidden_nodes = self._hidden_state_nodes()
        initial_assignments: dict[str, InitialAssignment] = {
            k: init
            for k, v in self._variables.items()
            if isinstance(init := v.initial_value, InitialAssignment)
        } | {
            k: init
            for k, v in self._parameters.items()
            if isinstance(init := v.value, InitialAssignment)
        }
        hidden_assignments = self._hidden_state_initial_assignments()
        initial_assignments |= hidden_assignments

        # Sanity checks
        for name, el in it.chain(
            initial_assignments.items(),
            self._derived.items(),
            self._reactions.items(),
            self._readouts.items(),
            self._terms.items(),
        ):
            if not _check_function_arity(el.fn, len(el.args)):
                raise ArityMismatchError(name, el.fn, el.args)
        for event_name, event in self._events.items():
            if not _check_function_arity(event.trigger_fn, len(event.trigger_args)):
                raise ArityMismatchError(
                    event_name, event.trigger_fn, event.trigger_args
                )
            for target, assignment in event.assignments.items():
                if not _check_function_arity(assignment.fn, len(assignment.args)):
                    raise ArityMismatchError(target, assignment.fn, assignment.args)
            for derived in (event.condition, event.delay, event.priority):
                if isinstance(derived, Derived) and not _check_function_arity(
                    derived.fn, len(derived.args)
                ):
                    raise ArityMismatchError(event_name, derived.fn, derived.args)

        # Sort derived & reactions
        available = (
            set(base_parameter_values)
            | set(base_variable_values)
            | set(weights)
            | set(self._data)
            | {"time"}
        )
        term_nodes = self._term_nodes()
        derived = self._derived | hidden_nodes
        to_sort = (
            initial_assignments
            | derived
            | self._reactions
            | self._surrogates
            | term_nodes
        )
        order = _topo.sort_dependencies(
            available=available,
            elements=[
                _topo.Dependency(name=k, required=set(v.args), provided={k})
                if not isinstance(v, AbstractSurrogate)
                else _topo.Dependency(
                    name=k, required=set(v.args), provided=set(v.outputs)
                )
                for k, v in to_sort.items()
            ],
        )

        # Calculate all values once, including dynamic ones
        # That way, we can make initial conditions dependent on e.g. rates
        dependent = (
            base_parameter_values
            | weights
            | base_variable_values
            | self._data
            | {"time": 0.0}
        )
        for name in order:
            _calculate_ieee(to_sort[name], name, dependent)

        # Sort readouts. They may read everything computed above (parameters,
        # variables, derived values, fluxes, surrogate outputs) as well as
        # each other, so they go through the same topological sort as derived
        # values instead of being evaluated in insertion order.
        readout_order = _topo.sort_dependencies(
            available=set(dependent),
            elements=[
                _topo.Dependency(name=k, required=set(v.args), provided={k})
                for k, v in self._readouts.items()
            ],
        )

        # Split derived into static and dynamic variables
        static_order = []
        dyn_order = []
        for name in order:
            if (
                name in self._reactions
                or name in self._surrogates
                or name in term_nodes
            ):
                dyn_order.append(name)
            elif (
                name in self._variables
                or name in self._parameters
                or name in hidden_assignments
            ):
                static_order.append(name)
            elif all(i in all_parameter_names for i in derived[name].args):
                static_order.append(name)
                all_parameter_names.add(name)
            else:
                dyn_order.append(name)

        # Calculate dynamic and static stochiometries
        stoich_by_compounds: dict[str, dict[str, float]] = {}
        dyn_stoich_by_compounds: dict[str, dict[str, Derived]] = {}
        for rxn_name, rxn in self._reactions.items():
            for cpd_name, factor in rxn.stoichiometry.items():
                d_static = stoich_by_compounds.setdefault(cpd_name, {})
                if isinstance(factor, Derived):
                    if all(i in all_parameter_names for i in factor.args):
                        d_static[rxn_name] = factor.calculate(dependent)
                    else:
                        dyn_stoich_by_compounds.setdefault(cpd_name, {})[rxn_name] = (
                            factor
                        )
                else:
                    d_static[rxn_name] = factor

        for surrogate in self._surrogates.values():
            for rxn_name, rxn in surrogate.stoichiometries.items():
                for cpd_name, factor in rxn.items():
                    d_static = stoich_by_compounds.setdefault(cpd_name, {})
                    if isinstance(factor, Derived):
                        if all(i in all_parameter_names for i in factor.args):
                            d_static[rxn_name] = factor.calculate(dependent)
                        else:
                            dyn_stoich_by_compounds.setdefault(cpd_name, {})[
                                rxn_name
                            ] = factor
                    else:
                        d_static[rxn_name] = factor

        term_stoich_by_cpds: dict[str, dict[str, float]] = {}
        term_dyn_stoich_by_cpds: dict[str, dict[str, Derived]] = {}
        for term_name, node in term_nodes.items():
            for cpd_name, factor in node.fan_out.items():
                if isinstance(factor, Derived):
                    if all(i in all_parameter_names for i in factor.args):
                        term_stoich_by_cpds.setdefault(cpd_name, {})[term_name] = (
                            factor.calculate(dependent)
                        )
                    else:
                        term_dyn_stoich_by_cpds.setdefault(cpd_name, {})[term_name] = (
                            factor
                        )
                else:
                    term_stoich_by_cpds.setdefault(cpd_name, {})[term_name] = factor

        var_names = self.get_variable_names()
        initial_conditions: dict[str, float] = {
            k: cast(float, dependent[k]) for k in var_names
        }
        all_parameter_values = base_parameter_values | weights
        for name in static_order:
            if name in self._variables or name in hidden_assignments:
                continue  # handled in initial_conditions above
            if name in self._parameters or name in derived:
                all_parameter_values[name] = cast(float, dependent[name])
            else:
                msg = f"Internal error: '{name}' appears in static_order but is not a parameter, variable, or derived - this is a bug in dependency sorting"
                raise KeyError(msg)

        self._cache = ModelCache(
            order=order,
            readout_order=readout_order,
            var_names=var_names,
            dyn_order=dyn_order,
            base_parameter_values=base_parameter_values,
            all_parameter_values=all_parameter_values,
            stoich_by_cpds=stoich_by_compounds,
            dyn_stoich_by_cpds=dyn_stoich_by_compounds,
            initial_conditions=initial_conditions,
            # arrays come only from data, so a model without data has none
            array_names=frozenset(
                k for k in self._derived if np.ndim(dependent[k]) != 0
            )
            if self._data
            else frozenset(),
            term_nodes=term_nodes,
            term_stoich_by_cpds=term_stoich_by_cpds,
            term_dyn_stoich_by_cpds=term_dyn_stoich_by_cpds,
            hidden_nodes=hidden_nodes,
        )
        return self._cache

    def _term_nodes(self) -> dict[str, TermNode]:
        """Contribution nodes of all terms."""
        fluxes: dict[str, Mapping[str, float | Derived]] = {
            k: v.stoichiometry for k, v in self._reactions.items()
        }
        for surrogate in self._surrogates.values():
            fluxes.update(surrogate.stoichiometries)
        return lower_terms(self._all_terms(), fluxes, set(self._reactions))

    ###########################################################################
    # Ids
    ###########################################################################

    @property
    def ids(self) -> dict[str, str]:
        """Returns a copy of the _ids dictionary.

        The _ids dictionary contains key-value pairs where both keys and values are strings.

        Returns
        -------
        dict[str, str]
            A copy of the _ids dictionary.

        """
        return self._ids.copy()

    def _insert_id(self, *, name: str, ctx: str) -> None:
        """Inserts an identifier into the model's internal ID dictionary.

        Parameters
        ----------
        name
            The name of the identifier to insert.
        ctx
            The context associated with the identifier.

        Raises
        ------
        KeyError
            If the name is "time", which is a protected variable.
        NameError
            If the name already exists in the model's ID dictionary.

        """
        if name == "time":
            msg = "'time' is a reserved identifier - it represents the simulation time and cannot be used as a parameter, variable, derived, or reaction name"
            raise KeyError(msg)

        if name in self._ids:
            existing_ctx = self._ids[name]
            msg = f"Name '{name}' already exists as a {existing_ctx} - cannot add it as a {ctx}. Each name must be unique across all model components."
            raise NameError(msg)
        self._ids[name] = ctx

    def _remove_id(self, *, name: str) -> None:
        """Remove an ID from the internal dictionary.

        Parameters
        ----------
        name : str
            The name of the ID to be removed.

        Raises
        ------
        KeyError
            If the specified name does not exist in the dictionary.

        """
        del self._ids[name]

    ##########################################################################
    # Parameters - views
    ##########################################################################

    @property
    def parameters(self) -> TableView:
        """Return view of parameters."""
        index = list(self._parameters.keys())
        data = []
        for name, el in self._parameters.items():
            if isinstance(init := el.value, InitialAssignment):
                value_str = _latex_view(
                    fn_to_sympy_expr(
                        init.fn,
                        origin=name,
                        model_args=list_of_symbols(init.args),
                    )
                )
            else:
                value_str = str(init)
            data.append(
                {
                    "value": value_str,
                    "unit": _latex_view(unit) if (unit := el.unit) is not None else "",
                    # "source": ...,
                }
            )
        return TableView(data=pd.DataFrame(data, index=index))

    def get_raw_parameters(self, *, as_copy: bool = True) -> dict[str, Parameter]:
        """Returns the parameters of the model.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the parameters dictionary.
            If False, return the internal dictionary directly.

        Returns
        -------
        dict[str, Parameter]
            Dictionary mapping parameter names to Parameter objects.

        """
        if as_copy:
            return copy.deepcopy(self._parameters)
        return self._parameters

    def get_parameter_values(self) -> dict[str, float]:
        """Returns the parameters of the model.

        Examples
        --------
            >>> model.parameters
                {"k1": 0.1, "k2": 0.2}

        Returns
        -------
        parameters
            A dictionary where the keys are parameter names (as strings)
            and the values are parameter values (as floats).

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        return cache.base_parameter_values

    def get_parameter_names(self) -> list[str]:
        """Retrieve the names of the parameters.

        Examples
        --------
            >>> model.get_parameter_names()
                ['k1', 'k2']

        Returns
        -------
        parametes
            A list containing the names of the parameters.

        """
        return list(self._parameters)

    #####################################
    # Parameters - create
    #####################################

    @_invalidate_cache
    def add_parameter(
        self,
        name: str,
        value: float | InitialAssignment,
        unit: sympy.Expr | None = None,
        source: str | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        *,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self:
        """Adds a parameter to the model.

        Examples
        --------
            >>> model.add_parameter("k1", 0.1)

        Parameters
        ----------
        name
            The name of the parameter.
        value
            The value of the parameter.
        unit
            unit of the parameter
        source
            source of the information given
        annotations
            MIRIAM annotation(s) for the parameter (bqbiol qualifiers).
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.
        slider
            Interactive-slider configuration for mxlweb.

        Returns
        -------
        Self
            The instance of the model with the added parameter.

        """
        self._insert_id(name=name, ctx="parameter")
        self._parameters[name] = Parameter(
            value=value,
            unit=unit,
            source=source,
            annotations=_normalize_annotations(annotations),
            display_name=display_name,
            tex_name=tex_name,
            slider=slider,
        )
        return self

    def add_parameters(
        self, parameters: Mapping[str, float | Parameter | InitialAssignment]
    ) -> Self:
        """Adds multiple parameters to the model.

        Examples
        --------
            >>> model.add_parameters({"k1": 0.1, "k2": 0.2})

        Parameters
        ----------
        parameters : dict[str, float]
            A dictionary where the keys are parameter names
            and the values are the corresponding parameter values.

        Returns
        -------
        Self
            The instance of the model with the added parameters.

        """
        for k, v in parameters.items():
            if isinstance(v, Parameter):
                self.add_parameter(
                    k,
                    v.value,
                    unit=v.unit,
                    source=v.source,
                    annotations=v.annotations,
                    display_name=v.display_name,
                    tex_name=v.tex_name,
                    slider=v.slider,
                )
            else:
                self.add_parameter(k, v)
        return self

    #####################################
    # Parameters - delete
    #####################################

    @_invalidate_cache
    def remove_parameter(self, name: str) -> Self:
        """Remove a parameter from the model.

        Examples
        --------
            >>> model.remove_parameter("k1")

        Parameters
        ----------
        name
            The name of the parameter to remove.

        Returns
        -------
        Self
            The instance of the model with the parameter removed.

        """
        self._check_not_block_input(name)
        self._remove_id(name=name)
        self._parameters.pop(name)
        return self

    def remove_parameters(self, names: list[str]) -> Self:
        """Remove multiple parameters from the model.

        Examples
        --------
            >>> model.remove_parameters(["k1", "k2"])

        Parameters
        ----------
        names
            A list of parameter names to be removed.

        Returns
        -------
        Self
            The instance of the model with the specified parameters removed.

        """
        for name in names:
            self.remove_parameter(name)
        return self

    #####################################
    # Parameters - update
    #####################################

    @_invalidate_values
    def update_parameter(
        self,
        name: str,
        value: float | InitialAssignment | None = None,
        *,
        unit: sympy.Expr | None = None,
        source: str | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self:
        """Update the value of a parameter.

        Examples
        --------
            >>> model.update_parameter("k1", 0.2)

        Parameters
        ----------
        name
            The name of the parameter to update.
        value
            The new value for the parameter.
        unit
            Unit of the parameter
        source
            Source of the information
        annotations
            MIRIAM annotation(s) to replace the parameter's annotations.
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.
        slider
            Interactive-slider configuration for mxlweb.

        Returns
        -------
        Self
            The instance of the class with the updated parameter.

        Raises
        ------
        NameError
            If the parameter name is not found in the parameters.

        """
        if name not in self._parameters:
            msg = f"Parameter {name!r} not found. Available parameters: {sorted(self._parameters)}"
            raise KeyError(msg)

        parameter = self._parameters[name]
        if value is not None:
            if isinstance(value, InitialAssignment) or isinstance(
                parameter.value, InitialAssignment
            ):
                # Initial assignments are part of the structure
                self._structure = StructureToken()
            parameter.value = value
        if unit is not None:
            parameter.unit = unit
        if source is not None:
            parameter.source = source
        if annotations is not None:
            parameter.annotations = _normalize_annotations(annotations)
        if display_name is not None:
            parameter.display_name = display_name
        if tex_name is not None:
            parameter.tex_name = tex_name
        if slider is not None:
            parameter.slider = slider
        return self

    def update_parameters(
        self, parameters: Mapping[str, float | Parameter | InitialAssignment]
    ) -> Self:
        """Update multiple parameters of the model.

        Examples
        --------
            >>> model.update_parameters({"k1": 0.2, "k2": 0.3})

        Parameters
        ----------
        parameters
            A dictionary where keys are parameter names and values are the new parameter values.

        Returns
        -------
        Self
            The instance of the model with updated parameters.

        """
        for k, v in parameters.items():
            if isinstance(v, Parameter):
                self.update_parameter(
                    k,
                    value=v.value,
                    unit=v.unit,
                    source=v.source,
                    annotations=v.annotations,
                    display_name=v.display_name,
                    tex_name=v.tex_name,
                    slider=v.slider,
                )
            else:
                self.update_parameter(k, v)
        return self

    def scale_parameter(self, name: str, factor: float) -> Self:
        """Scales the value of a specified parameter by a given factor.

        Examples
        --------
            >>> model.scale_parameter("k1", 2.0)

        Parameters
        ----------
        name
            The name of the parameter to be scaled.
        factor
            The factor by which to scale the parameter's value.

        Returns
        -------
        Self
            The instance of the class with the updated parameter.

        """
        old = self._parameters[name].value
        if isinstance(old, InitialAssignment):
            LOGGER.warning("Overwriting initial assignment %s", name)
            if (cache := self._cache) is None:
                cache = self._create_cache()

            return self.update_parameter(
                name, cache.all_parameter_values[name] * factor
            )

        return self.update_parameter(name, old * factor)

    def scale_parameters(self, parameters: dict[str, float]) -> Self:
        """Scales the parameters of the model.

        Examples
        --------
            >>> model.scale_parameters({"k1": 2.0, "k2": 0.5})

        Parameters
        ----------
        parameters
            A dictionary where the keys are parameter names
            and the values are the scaling factors.

        Returns
        -------
        Self
            The instance of the model with scaled parameters.

        """
        for k, v in parameters.items():
            self.scale_parameter(k, v)
        return self

    @_invalidate_cache
    def make_parameter_dynamic(
        self,
        name: str,
        initial_value: float | None = None,
        stoichiometries: dict[str, float] | None = None,
    ) -> Self:
        """Converts a parameter to a dynamic variable in the model.

        Examples
        --------
            >>> model.make_parameter_dynamic("k1")
            >>> model.make_parameter_dynamic("k2", initial_value=0.5)

        This method removes the specified parameter from the model and adds it as a variable with an optional initial value.

        Parameters
        ----------
        name
            The name of the parameter to be converted.
        initial_value
            The initial value for the new variable. If None, the current value of the parameter is used. Defaults to None.
        stoichiometries
            A dictionary mapping reaction names to stoichiometries for the new variable. Defaults to None.

        Returns
        -------
        Self
            The instance of the model with the parameter converted to a variable.

        """
        value = self._parameters[name].value if initial_value is None else initial_value
        self.remove_parameter(name)
        self.add_variable(name, value)

        if stoichiometries is not None:
            for rxn_name, value in stoichiometries.items():
                target = False
                if (rxn := self._reactions.get(rxn_name)) is not None:
                    target = True
                    cast(dict, rxn.stoichiometry)[name] = value
                else:
                    for surrogate in self._surrogates.values():
                        if stoich := surrogate.stoichiometries.get(rxn_name):
                            target = True
                            stoich[name] = value
                if not target:
                    msg = f"Reaction '{rxn_name}' not found. Available reactions: {sorted(self._reactions)}, surrogates: {sorted(self._surrogates)}"
                    raise KeyError(msg)

        return self

    def get_unused_parameters(self) -> set[str]:
        """Get parameters which aren't used in the model."""
        args = set()
        for variable in self._variables.values():
            if isinstance(init := variable.initial_value, InitialAssignment):
                args.update(init.args)
        for parameter in self._parameters.values():
            if isinstance(init := parameter.value, InitialAssignment):
                args.update(init.args)
        for derived in self._derived.values():
            args.update(derived.args)
        for reaction in self._reactions.values():
            args.update(reaction.args)
            for factor in reaction.stoichiometry.values():
                if isinstance(factor, Derived):
                    args.update(factor.args)
        for surrogate in self._surrogates.values():
            args.update(surrogate.args)
            for stoichiometry in surrogate.stoichiometries.values():
                for factor in stoichiometry.values():
                    if isinstance(factor, Derived):
                        args.update(factor.args)
        for readout in self._readouts.values():
            args.update(readout.args)
        for term in self._terms.values():
            args.update(term.args)
        for event in self._events.values():
            args.update(event.iter_args())

        return set(self._parameters).difference(args)

    ##########################################################################
    # Variables
    ##########################################################################

    @property
    def variables(self) -> TableView:
        """Returns a copy of the variables dictionary.

        Examples
        --------
            >>> model.variables
                {"x1": 1.0, "x2": 2.0}

        This method returns a copy of the internal dictionary that maps variable
        names to their corresponding float values.

        Returns
        -------
        dict[str, float]
            A copy of the variables dictionary.

        """
        index = list(self._variables.keys())
        data = []
        for name, el in self._variables.items():
            if isinstance(init := el.initial_value, InitialAssignment):
                value_str = _latex_view(
                    fn_to_sympy_expr(
                        init.fn,
                        origin=name,
                        model_args=list_of_symbols(init.args),
                    )
                )
            else:
                value_str = str(init)
            data.append(
                {
                    "value": value_str,
                    "unit": _latex_view(unit) if (unit := el.unit) is not None else "",
                    # "source"
                }
            )
        return TableView(data=pd.DataFrame(data, index=index))

    def get_raw_variables(self, *, as_copy: bool = True) -> dict[str, Variable]:
        """Retrieve the initial conditions of the model.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the variables dictionary.
            If False, return the internal dictionary directly.

        Examples
        --------
            >>> model.get_initial_conditions()
                {"x1": 1.0, "x2": 2.0}

        Returns
        -------
        initial_conditions
            A dictionary where the keys are variable names and the values are their initial conditions.

        """
        if as_copy:
            return copy.deepcopy(self._variables)
        return self._variables

    def get_initial_conditions(self) -> dict[str, float]:
        """Retrieve the initial conditions of the model.

        Examples
        --------
            >>> model.get_initial_conditions()
                {"x1": 1.0, "x2": 2.0}

        Returns
        -------
        initial_conditions
            A dictionary where the keys are variable names and the values are their initial conditions.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        return cache.initial_conditions

    def get_variable_names(self) -> list[str]:
        """Retrieve the names of all variables.

        Examples
        --------
            >>> model.get_variable_names()
                ["x1", "x2"]

        Returns
        -------
        variable_names
            A list containing the names of all variables, including the
            states of hidden-state blocks.

        """
        return list(self._variables) + self.get_hidden_state_names()

    def _user_variable_names(self) -> list[str]:
        return list(self._variables)

    @_invalidate_cache
    def add_variable(
        self,
        name: str,
        initial_value: float | InitialAssignment,
        unit: sympy.Expr | None = None,
        source: str | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        *,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self:
        """Adds a variable to the model with the given name and initial condition.

        Examples
        --------
            >>> model.add_variable("x1", 1.0)

        Parameters
        ----------
        name
            The name of the variable to add.
        initial_value
            The initial condition value for the variable.
        unit
            unit of the variable
        source
            source of the information given
        annotations
            MIRIAM annotation(s) for the variable (bqbiol qualifiers).
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.
        slider
            Interactive-slider configuration for mxlweb.

        Returns
        -------
        Self
            The instance of the model with the added variable.

        """
        self._insert_id(name=name, ctx="variable")
        self._variables[name] = Variable(
            initial_value=initial_value,
            unit=unit,
            source=source,
            annotations=_normalize_annotations(annotations),
            display_name=display_name,
            tex_name=tex_name,
            slider=slider,
        )
        return self

    def add_variables(
        self, variables: Mapping[str, float | Variable | InitialAssignment]
    ) -> Self:
        """Adds multiple variables to the model with their initial conditions.

        Examples
        --------
            >>> model.add_variables({"x1": 1.0, "x2": 2.0})

        Parameters
        ----------
        variables
            A dictionary where the keys are variable names (str)
            and the values are their initial conditions (float).

        Returns
        -------
        Self
            The instance of the model with the added variables.

        """
        for name, v in variables.items():
            if isinstance(v, Variable):
                self.add_variable(
                    name=name,
                    initial_value=v.initial_value,
                    unit=v.unit,
                    source=v.source,
                    annotations=v.annotations,
                    display_name=v.display_name,
                    tex_name=v.tex_name,
                    slider=v.slider,
                )
            else:
                self.add_variable(name=name, initial_value=v)
        return self

    @_invalidate_cache
    def remove_variable(
        self,
        name: str,
        *,
        remove_stoichiometries: bool = True,
        remove_terms: bool = True,
    ) -> Self:
        """Remove a variable from the model.

        Examples
        --------
            >>> model.remove_variable("x1")

        Parameters
        ----------
        name
            The name of the variable to remove.
        remove_stoichiometries
            whether to remove the variable from all reactions
        remove_terms
            whether to remove the terms targeting the variable

        Returns
        -------
        Self
            The instance of the model with the variable removed.

        """
        self._check_not_hidden_state(name)
        self._remove_targeting_terms(name, remove=remove_terms)
        if remove_stoichiometries:
            for rxn in self._reactions.values():
                if name in rxn.stoichiometry:
                    cast(dict, rxn.stoichiometry).pop(name)
            for surrogate in self._surrogates.values():
                for stoich in surrogate.stoichiometries.values():
                    if name in stoich:
                        cast(dict, stoich).pop(name)

        self._remove_id(name=name)
        del self._variables[name]
        return self

    def remove_variables(
        self,
        variables: Iterable[str],
        *,
        remove_stoichiometries: bool = True,
    ) -> Self:
        """Remove multiple variables from the model.

        Examples
        --------
            >>> model.remove_variables(["x1", "x2"])

        Parameters
        ----------
        variables
            An iterable of variable names to be removed.
        remove_stoichiometries
            whether to remove the variables from all reactions

        Returns
        -------
        Self
            The instance of the model with the specified variables removed.

        """
        for variable in variables:
            self.remove_variable(
                name=variable, remove_stoichiometries=remove_stoichiometries
            )
        return self

    @_invalidate_values
    def update_variable(
        self,
        name: str,
        initial_value: float | InitialAssignment,
        unit: sympy.Expr | None = None,
        source: str | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        *,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self:
        """Updates the value of a variable in the model.

        Examples
        --------
            >>> model.update_variable("x1", 2.0)

        Parameters
        ----------
        name
            The name of the variable to update.
        initial_value
            The initial condition or value to set for the variable.
        unit
            Unit of the variable
        source
            Source of the information
        annotations
            MIRIAM annotation(s) to replace the variable's annotations.
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.
        slider
            Interactive-slider configuration for mxlweb.

        Returns
        -------
        Self
            The instance of the model with the updated variable.

        """
        if name not in self._variables and self._update_hidden_state(
            name, initial_value
        ):
            return self
        if name not in self._variables:
            msg = f"Variable {name!r} not found. Available variables: {sorted(self._variables)}"
            raise KeyError(msg)

        variable = self._variables[name]

        if initial_value is not None:
            if isinstance(initial_value, InitialAssignment) or isinstance(
                variable.initial_value, InitialAssignment
            ):
                # Initial assignments are part of the structure
                self._structure = StructureToken()
            variable.initial_value = initial_value
        if unit is not None:
            variable.unit = unit
        if source is not None:
            variable.source = source
        if annotations is not None:
            variable.annotations = _normalize_annotations(annotations)
        if display_name is not None:
            variable.display_name = display_name
        if tex_name is not None:
            variable.tex_name = tex_name
        if slider is not None:
            variable.slider = slider
        return self

    def update_variables(
        self, variables: Mapping[str, float | Variable | InitialAssignment]
    ) -> Self:
        """Updates multiple variables in the model.

        Examples
        --------
            >>> model.update_variables({"x1": 2.0, "x2": 3.0})

        Parameters
        ----------
        variables
            A dictionary where the keys are variable names and the values are their new initial conditions.

        Returns
        -------
        Self
            The instance of the model with updated variables.

        """
        for k, v in variables.items():
            if isinstance(v, Variable):
                self.update_variable(
                    k,
                    initial_value=v.initial_value,
                    unit=v.unit,
                    source=v.source,
                    annotations=v.annotations,
                    display_name=v.display_name,
                    tex_name=v.tex_name,
                    slider=v.slider,
                )
            else:
                self.update_variable(k, v)
        return self

    def make_variable_static(self, name: str, value: float | None = None) -> Self:
        """Converts a variable to a static parameter.

        This removes the variable from the stoichiometries of all reactions and surrogates.
        It is not re-inserted if `Model.make_parameter_dynamic` is called.

        Examples
        --------
            >>> model.make_variable_static("x1")
            >>> model.make_variable_static("x2", value=2.0)

        Parameters
        ----------
        name
            The name of the variable to be made static.
        value
            The value to assign to the parameter.
            If None, the current value of the variable is used. Defaults to None.

        Returns
        -------
        Self
            The instance of the class for method chaining.

        """
        value_or_derived = (
            self._variables[name].initial_value if value is None else value
        )
        self.remove_variable(name, remove_stoichiometries=True)

        if isinstance(der := value_or_derived, Derived):
            self.add_derived(
                name,
                der.fn,
                args=der.args,
                unit=der.unit,
            )
        else:
            self.add_parameter(name, value_or_derived)
        return self

    ##########################################################################
    # Derived
    ##########################################################################

    @property
    def derived(self) -> TableView:
        """Returns a view of the derived quantities.

        Examples
        --------
            >>> model.derived
                {"d1": Derived(fn1, ["x1", "x2"]),
                 "d2": Derived(fn2, ["x1", "d1"])}

        Returns
        -------
        dict[str, Derived]
            A copy of the derived dictionary.

        """
        index = list(self._derived.keys())
        data = [
            {
                "value": _latex_view(
                    fn_to_sympy_expr(
                        el.fn,
                        origin=name,
                        model_args=list_of_symbols(el.args),
                    )
                ),
                "unit": _latex_view(unit) if (unit := el.unit) is not None else "",
            }
            for name, el in self._derived.items()
        ]

        return TableView(data=pd.DataFrame(data, index=index))

    def get_raw_derived(self, *, as_copy: bool = True) -> dict[str, Derived]:
        """Get copy of derived values.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the derived dictionary.
            If False, return the internal dictionary directly.

        Returns
        -------
        dict[str, Derived]
            Dictionary mapping derived names to Derived objects.

        """
        if as_copy:
            return copy.deepcopy(self._derived)
        return self._derived

    def get_derived_variables(self) -> dict[str, Derived]:
        """Returns a dictionary of derived variables.

        Examples
        --------
            >>> model.derived_variables()
                {"d1": Derived(fn1, ["x1", "x2"]),
                 "d2": Derived(fn2, ["x1", "d1"])}

        Returns
        -------
        derived_variables
            A dictionary where the keys are strings
            representing the names of the derived variables and the values are
            instances of DerivedVariable.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        derived = self._derived

        return {k: v for k, v in derived.items() if k not in cache.all_parameter_values}

    def get_derived_parameters(self) -> dict[str, Derived]:
        """Returns a dictionary of derived parameters.

        Examples
        --------
            >>> model.derived_parameters()
                {"kd1": Derived(fn1, ["k1", "k2"]),
                 "kd2": Derived(fn2, ["k1", "kd1"])}

        Returns
        -------
            A dictionary where the keys are
            parameter names and the values are Derived.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        derived = self._derived
        return {k: v for k, v in derived.items() if k in cache.all_parameter_values}

    @overload
    def add_derived(
        self,
        name: str,
        fn: sympy.Expr,
        *,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @overload
    def add_derived(
        self,
        name: str,
        fn: RateFn,
        *,
        args: list[str],
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @_invalidate_cache
    def add_derived(
        self,
        name: str,
        fn: RateFn | sympy.Expr,
        *,
        args: list[str] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self:
        """Adds a derived attribute to the model.

        Examples
        --------
            >>> model.add_derived("d1", add, args=["x1", "x2"])

        Parameters
        ----------
        name
            The name of the derived attribute.
        fn
            The function used to compute the derived attribute.
        args
            The list of arguments to be passed to the function.
        unit
            Unit of the derived value
        annotations
            MIRIAM annotation(s) for the derived value (bqbiol qualifiers).
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.

        Returns
        -------
        Self
            The instance of the model with the added derived attribute.

        """
        fn, args = fn_and_args(fn, args, origin=name)
        self._insert_id(name=name, ctx="derived")
        self._derived[name] = Derived(
            fn=fn,
            args=args,
            unit=unit,
            annotations=_normalize_annotations(annotations),
            display_name=display_name,
            tex_name=tex_name,
        )
        return self

    def add_spline_input(
        self,
        name: str,
        knots: Sequence[float],
        *,
        initial: float | Sequence[float] = 1.0,
        positive: bool = False,
        monotone: bool = False,
        initial_slope: float | None = None,
        unit: sympy.Expr | None = None,
        display_name: str | None = None,
    ) -> Self:
        """Add a time-dependent input as a cubic spline with fitted knot values.

        Adds one parameter per knot, `{name}_0`, `{name}_1`, ...
        (`fns_input.spline_parameter_names`), and the derived value `name`
        interpolating them over time (`fns_input.cubic_spline`). Fit the knot
        parameters to estimate an unknown input from downstream data.

        To replace an existing parameter or derived value by a spline, remove
        it first. Everything reading `name` then reads the spline, in
        simulations, fits and sensitivities.

        Examples
        --------
            >>> model.add_spline_input("light", knots=[0, 10, 20, 40], initial=100.0,
            ...                        positive=True)
            >>> fit.time_course(model, p0={"light_0": 100.0, ...}, data=data, ...)

            Replace the constant parameter `light` by a spline

            >>> model.remove_parameter("light").add_spline_input(
            ...     "light", knots=[0, 10, 20, 40], initial=100.0
            ... )

        Parameters
        ----------
        name
            Name of the input (a derived value)
        knots
            Knot times, at least two, strictly increasing
        initial
            Initial knot values, one for all or one per knot
        positive
            Interpolate in log space so the input stays positive
        monotone
            Monotone spline without overshoot between knots
        initial_slope
            Fixed first derivative at the first knot, e.g. 0
        unit
            Unit of the input, also the unit of its knot values
        display_name
            Human-readable name of the input. The knot values are named
            `"{display_name} (t = {knot})"`.

        Returns
        -------
        Self
            The model with the added parameters and input

        """
        from mxlpy.fns_input import _add_spline_input  # noqa: PLC0415

        return _add_spline_input(
            self,
            name,
            knots,
            initial=initial,
            positive=positive,
            monotone=monotone,
            initial_slope=initial_slope,
            unit=unit,
            display_name=display_name,
        )

    def get_derived_parameter_names(self) -> list[str]:
        """Retrieve the names of derived parameters.

        Examples
        --------
            >>> model.get_derived_parameter_names()
                ["kd1", "kd2"]

        Returns
        -------
            A list of names of the derived parameters.

        """
        return list(self.get_derived_parameters())

    def get_derived_variable_names(self) -> list[str]:
        """Retrieve the names of derived variables.

        Examples
        --------
            >>> model.get_derived_variable_names()
                ["d1", "d2"]

        Returns
        -------
            A list of names of derived variables.

        """
        return list(self.get_derived_variables())

    @overload
    def update_derived(
        self,
        name: str,
        fn: sympy.Expr,
        *,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @overload
    def update_derived(
        self,
        name: str,
        fn: RateFn | None = None,
        *,
        args: list[str] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @_invalidate_cache
    def update_derived(
        self,
        name: str,
        fn: RateFn | sympy.Expr | None = None,
        *,
        args: list[str] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self:
        """Updates the derived function and its arguments for a given name.

        Examples
        --------
            >>> model.update_derived("d1", add, ["x1", "x2"])

        Parameters
        ----------
        name
            The name of the derived function to update.
        fn
            The new derived function. If None, the existing function is retained.
        args
            The new arguments for the derived function. If None, the existing arguments are retained.
        unit
            Unit of the derived value
        annotations
            MIRIAM annotation(s) to replace the derived value's annotations.
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.

        Returns
        -------
        Self
            The instance of the class with the updated derived function and arguments.

        """
        der = self._derived[name]
        der.fn, der.args = updated_fn_and_args(
            fn, args, origin=name, old_fn=der.fn, old_args=der.args
        )
        if unit is not None:
            der.unit = unit
        if annotations is not None:
            der.annotations = _normalize_annotations(annotations)
        if display_name is not None:
            der.display_name = display_name
        if tex_name is not None:
            der.tex_name = tex_name
        return self

    @_invalidate_cache
    def remove_derived(self, name: str) -> Self:
        """Remove a derived attribute from the model.

        Examples
        --------
            >>> model.remove_derived("d1")

        Parameters
        ----------
        name
            The name of the derived attribute to remove.

        Returns
        -------
        Self
            The instance of the model with the derived attribute removed.

        """
        self._check_not_block_input(name)
        self._remove_id(name=name)
        self._derived.pop(name)
        return self

    ###########################################################################
    # Reactions
    ###########################################################################

    @property
    def reactions(self) -> TableView:
        """Get view of reactions."""
        index = list(self._reactions.keys())
        data = [
            {
                "value": _latex_view(
                    fn_to_sympy_expr(
                        rxn.fn,
                        origin=name,
                        model_args=list_of_symbols(rxn.args),
                    )
                ),
                "stoichiometry": stoichiometries_to_sympy(name, rxn.stoichiometry),
                "unit": _latex_view(unit) if (unit := rxn.unit) is not None else "",
                # "source"
            }
            for name, rxn in self._reactions.items()
        ]
        return TableView(data=pd.DataFrame(data, index=index))

    def get_raw_reactions(self, *, as_copy: bool = True) -> dict[str, Reaction]:
        """Retrieve the reactions in the model.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the reactions dictionary.
            If False, return the internal dictionary directly.

        Examples
        --------
            >>> model.reactions
                {"r1": Reaction(fn1, {"x1": -1, "x2": 1}, ["k1"]),

        Returns
        -------
        dict[str, Reaction]
            A deep copy of the reactions dictionary.

        """
        if as_copy:
            return copy.deepcopy(self._reactions)
        return self._reactions

    def get_stoichiometries(
        self, variables: dict[str, float] | None = None, time: float = 0.0
    ) -> pd.DataFrame:
        """Retrieve the stoichiometries of the model.

        Parameters
        ----------
        variables
            Dictionary of variable names to values. If None, uses the model's
            initial conditions.
        time
            Time value for evaluating dynamic stoichiometries.

        Examples
        --------
            >>> model.stoichiometries()
                v1  v2
            x1 -1   1
            x2  1  -1

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the stoichiometries of the model.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        args = self.get_args(variables=variables, time=time)

        stoich_by_cpds = copy.deepcopy(cache.stoich_by_cpds)
        for cpd, stoich in cache.dyn_stoich_by_cpds.items():
            for rxn, derived in stoich.items():
                stoich_by_cpds[cpd][rxn] = float(
                    derived.fn(*(args[i] for i in derived.args))
                )
        return pd.DataFrame(stoich_by_cpds).T.fillna(0)

    def _non_constant_stoichiometries(self) -> tuple[list[str], list[str]]:
        """Fluxes whose stoichiometry depends on variables, and variable terms.

        Both make the derivatives differ from the constant `N · v` that
        structural analyses (`mxlpy.structural`) work on:
        `get_stoichiometries` evaluates dynamic coefficients at one point,
        and variable terms never enter the stoichiometric matrix.
        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        dynamic = sorted({k for s in cache.dyn_stoich_by_cpds.values() for k in s})
        variables = set(cache.var_names)  # hidden states included
        var_terms = sorted(
            k for k, node in cache.term_nodes.items() if node.term.target in variables
        )
        return dynamic, var_terms

    def get_stoichiometries_of_variable(
        self,
        variable: str,
        variables: dict[str, float] | None = None,
        time: float = 0.0,
    ) -> dict[str, float]:
        """Retrieve the stoichiometry of a specific variable.

        Examples
        --------
            >>> model.get_stoichiometries_of_variable("x1")
                {"v1": -1, "v2": 1}

        Parameters
        ----------
        variable
            The name of the variable for which to retrieve the stoichiometry.
        variables
            A dictionary of variable names and their values.
        time
            The time point at which to evaluate the stoichiometry.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        args = self.get_args(variables=variables, time=time)

        stoich = copy.deepcopy(cache.stoich_by_cpds[variable])
        for rxn, derived in cache.dyn_stoich_by_cpds.get(variable, {}).items():
            stoich[rxn] = float(derived.fn(*(args[i] for i in derived.args)))
        return stoich

    def get_raw_stoichiometries_of_variable(
        self, variable: str
    ) -> dict[str, float | Derived]:
        """Retrieve the raw stoichiometry of a specific variable.

        Examples
        --------
            >>> model.get_stoichiometries_of_variable("x1")
                {"v1": -1, "v2": Derived(...)}

        Parameters
        ----------
        variable
            The name of the variable for which to retrieve the stoichiometry.

        """
        stoichs: dict[str, dict[str, float | Derived]] = {}
        for rxn_name, rxn in self._reactions.items():
            for cpd_name, factor in rxn.stoichiometry.items():
                stoichs.setdefault(cpd_name, {})[rxn_name] = factor
        return stoichs[variable]

    @overload
    def add_reaction(
        self,
        name: str,
        fn: sympy.Expr,
        *,
        stoichiometry: Mapping[str, float | str | Derived | sympy.Expr],
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        # source: str | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @overload
    def add_reaction(
        self,
        name: str,
        fn: RateFn,
        *,
        args: list[str],
        stoichiometry: Mapping[str, float | str | Derived | sympy.Expr],
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        # source: str | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @_invalidate_cache
    def add_reaction(
        self,
        name: str,
        fn: RateFn | sympy.Expr,
        *,
        args: list[str] | None = None,
        stoichiometry: Mapping[str, float | str | Derived | sympy.Expr],
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        # source: str | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self:
        """Adds a reaction to the model.

        Examples
        --------
            >>> model.add_reaction("v1",
            ...     fn=mass_action,
            ...     args=["x1", "kf1"],
            ...     stoichiometry={"x1": -1, "x2": 1},
            ... )

        Parameters
        ----------
        name
            The name of the reaction.
        fn
            The function representing the reaction.
        args
            A list of arguments for the reaction function.
        stoichiometry
            The stoichiometry of the reaction, mapping variables to their coefficients.
        unit
            Unit of the rate
        annotations
            MIRIAM annotation(s) for the reaction (bqbiol qualifiers).
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.

        Returns
        -------
        Self
            The instance of the model with the added reaction.

        """
        fn, args = fn_and_args(fn, args, origin=name)
        self._insert_id(name=name, ctx="reaction")

        stoich: dict[str, Derived | float] = {
            k: to_stoichiometry(v, origin=f"{name}_{k}")
            for k, v in stoichiometry.items()
        }
        self._reactions[name] = Reaction(
            fn=fn,
            stoichiometry=stoich,
            args=args,
            unit=unit,
            annotations=_normalize_annotations(annotations),
            display_name=display_name,
            tex_name=tex_name,
        )
        return self

    def get_reaction_names(self) -> list[str]:
        """Retrieve the names of all reactions.

        Examples
        --------
            >>> model.get_reaction_names()
                ["v1", "v2"]

        Returns
        -------
        list[str]
            A list containing the names of the reactions.

        """
        return list(self._reactions)

    @overload
    def update_reaction(
        self,
        name: str,
        fn: sympy.Expr,
        *,
        stoichiometry: Mapping[str, float | Derived | str | sympy.Expr] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @overload
    def update_reaction(
        self,
        name: str,
        fn: RateFn | None = None,
        *,
        args: list[str] | None = None,
        stoichiometry: Mapping[str, float | Derived | str | sympy.Expr] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @_invalidate_cache
    def update_reaction(
        self,
        name: str,
        fn: RateFn | sympy.Expr | None = None,
        *,
        args: list[str] | None = None,
        stoichiometry: Mapping[str, float | Derived | str | sympy.Expr] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self:
        """Updates the properties of an existing reaction in the model.

        Examples
        --------
            >>> model.update_reaction("v1",
            ...     fn=mass_action,
            ...     args=["x1", "kf1"],
            ...     stoichiometry={"x1": -1, "x2": 1},
            ... )

        Parameters
        ----------
        name
            The name of the reaction to update.
        fn
            The new function for the reaction. If None, the existing function is retained.
        args
            The new arguments for the reaction. If None, the existing arguments are retained.
        stoichiometry
            The new stoichiometry for the reaction. If None, the existing stoichiometry is retained.
        unit
            Unit of the reaction
        annotations
            MIRIAM annotation(s) to replace the reaction's annotations.
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.

        Returns
        -------
        Self
            The instance of the model with the updated reaction.

        """
        rxn = self._reactions[name]
        rxn.fn, rxn.args = updated_fn_and_args(
            fn, args, origin=name, old_fn=rxn.fn, old_args=rxn.args
        )

        if stoichiometry is not None:
            rxn.stoichiometry = {
                k: to_stoichiometry(v, origin=f"{name}_{k}")
                for k, v in stoichiometry.items()
            }
        rxn.unit = rxn.unit if unit is None else unit
        if annotations is not None:
            rxn.annotations = _normalize_annotations(annotations)
        if display_name is not None:
            rxn.display_name = display_name
        if tex_name is not None:
            rxn.tex_name = tex_name
        return self

    @_invalidate_cache
    def remove_reaction(self, name: str, *, remove_terms: bool = True) -> Self:
        """Remove a reaction from the model by its name.

        Examples
        --------
            >>> model.remove_reaction("v1")

        Parameters
        ----------
        name
            The name of the reaction to be removed.
        remove_terms
            Whether to remove the terms targeting the reaction.

        Returns
        -------
        Self
            The instance of the model with the reaction removed.

        """
        self._remove_targeting_terms(name, remove=remove_terms)
        self._remove_id(name=name)
        self._reactions.pop(name)
        return self

    # def update_stoichiometry_of_cpd(
    #     self,
    #     rate_name: str,
    #     compound: str,
    #     value: float,
    # ) -> Model:
    #     self.update_stoichiometry(
    #         rate_name=rate_name,
    #         stoichiometry=self.stoichiometries[rate_name] | {compound: value},
    #     )
    #     return self

    # def scale_stoichiometry_of_cpd(
    #     self,
    #     rate_name: str,
    #     compound: str,
    #     scale: float,
    # ) -> Model:
    #     return self.update_stoichiometry_of_cpd(
    #         rate_name=rate_name,
    #         compound=compound,
    #         value=self.stoichiometries[rate_name][compound] * scale,
    #     )

    ##########################################################################
    # Rename
    ##########################################################################

    def _rename_references(self, old_name: str, new_name: str) -> None:
        """Replace every reference to ``old_name`` with ``new_name`` in place.

        Rewrites all ``args`` lists and stoichiometry keys across the model. The
        owning slot itself is handled by :meth:`rename`.

        Parameters
        ----------
        old_name
            The name currently being referenced.
        new_name
            The name to reference instead.

        """

        def rename_args(args: list[str]) -> list[str]:
            return [new_name if arg == old_name else arg for arg in args]

        def rename_stoich(
            stoich: Mapping[str, float | Derived],
        ) -> dict[str, float | Derived]:
            result: dict[str, float | Derived] = {}
            for cpd, factor in stoich.items():
                if isinstance(factor, Derived):
                    factor.args = rename_args(factor.args)
                result[new_name if cpd == old_name else cpd] = factor
            return result

        # Initial assignments on variables and parameters
        for variable in self._variables.values():
            if isinstance(init := variable.initial_value, InitialAssignment):
                init.args = rename_args(init.args)
        for parameter in self._parameters.values():
            if isinstance(value := parameter.value, InitialAssignment):
                value.args = rename_args(value.args)

        # Args of derived values and readouts
        for derived in self._derived.values():
            derived.args = rename_args(derived.args)
        for readout in self._readouts.values():
            readout.args = rename_args(readout.args)

        # Args and targets of terms
        for term in self._terms.values():
            term.args = rename_args(term.args)
            if term.target == old_name:
                term.target = new_name

        # Inputs, targets and scale of hidden-state blocks
        for block in self._hidden_states.values():
            block.inputs = rename_args(block.inputs)
            block.targets = rename_args(block.targets)
            if block.scale == old_name:
                block.scale = new_name
            for ia in block.h0_assignments.values():
                ia.args = rename_args(ia.args)
            block._lowered = None  # noqa: SLF001

        # Args and stoichiometries of reactions
        for reaction in self._reactions.values():
            reaction.args = rename_args(reaction.args)
            reaction.stoichiometry = rename_stoich(reaction.stoichiometry)

        # Args and stoichiometries of surrogates
        for surrogate in self._surrogates.values():
            surrogate.args = rename_args(surrogate.args)
            surrogate.stoichiometries = {
                (new_name if flux == old_name else flux): rename_stoich(stoich)
                for flux, stoich in surrogate.stoichiometries.items()
            }

        # Trigger args and assignment targets/args of events
        for event in self._events.values():
            event.trigger_args = rename_args(event.trigger_args)
            for derived in (event.condition, event.delay, event.priority):
                if isinstance(derived, Derived):
                    derived.args = rename_args(derived.args)
            renamed_assignments: dict[str, Derived] = {}
            for target, assignment in event.assignments.items():
                assignment.args = rename_args(assignment.args)
                renamed_assignments[new_name if target == old_name else target] = (
                    assignment
                )
            event.assignments = renamed_assignments

    @_invalidate_cache
    def rename(self, old_name: str, new_name: str) -> Self:
        """Rename a model component and update all references to it.

        Renames any registered name - variable, parameter, derived, reaction,
        readout, surrogate, surrogate output, data set, or event - and
        rewrites every reference to it in ``args`` lists and stoichiometries.

        Examples
        --------
            >>> model.rename("v1", "glucose")

        Parameters
        ----------
        old_name
            The current name of the component.
        new_name
            The new name for the component.

        Returns
        -------
        Self
            The instance of the model with the component renamed.

        Raises
        ------
        KeyError
            If ``old_name`` is not a registered name, or ``new_name`` is the
            reserved ``"time"`` identifier.
        NameError
            If ``new_name`` already exists in the model.

        """
        if old_name == new_name:
            return self

        ctx = self._ids[old_name]  # KeyError if old_name is unknown
        if ctx == "hidden_states":
            msg = (
                f"{old_name!r} belongs to a hidden-state block, which can't be renamed"
            )
            raise ValueError(msg)
        # Insert before remove so a collision or reserved name raises before
        # any part of the model is mutated.
        self._insert_id(name=new_name, ctx=ctx)
        self._remove_id(name=old_name)

        # Move the owning slot. Terms keep their order, which matters for
        # their composition.
        if old_name in self._terms:
            self._terms = {
                (new_name if k == old_name else k): v for k, v in self._terms.items()
            }
        containers: list[dict[str, Any]] = [
            self._variables,
            self._parameters,
            self._derived,
            self._readouts,
            self._reactions,
            self._surrogates,
            self._data,
            self._events,
        ]
        for container in containers:
            if old_name in container:
                container[new_name] = container.pop(old_name)
                break
        else:
            # Surrogate output: lives in a surrogate's `outputs` list
            for surrogate in self._surrogates.values():
                if old_name in surrogate.outputs:
                    surrogate.outputs = [
                        new_name if out == old_name else out
                        for out in surrogate.outputs
                    ]
                    break

        self._rename_references(old_name, new_name)
        return self

    ##########################################################################
    # DSLs
    ##########################################################################

    def add_reactions_from_dsl(
        self,
        network: str,
        *,
        variables: dict[str, float],
        parameters: dict[str, float],
    ) -> Self:
        """Build a Model from a string-based reaction network DSL.

        Delegates to :func:`mxlpy.dsl.from_reactions`. See that function for
        full documentation and supported syntax.

        Parameters
        ----------
        network
            Multi-line string describing the reaction network.
        variables
            Initial conditions keyed by variable name.
        parameters
            Parameter values keyed by parameter name.

        Returns
        -------
        Model
            Fully constructed model.

        """
        return from_dsl(self, network, variables=variables, parameters=parameters)

    ##########################################################################
    # Readouts
    # They are like derived variables, but only calculated on demand, e.g. after
    # a simulation
    # Think of something like NADPH / (NADP + NADPH) as a proxy for energy state
    ##########################################################################

    @overload
    def add_readout(
        self,
        name: str,
        fn: sympy.Expr,
        *,
        unit: sympy.Expr | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @overload
    def add_readout(
        self,
        name: str,
        fn: RateFn,
        *,
        args: list[str],
        unit: sympy.Expr | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self: ...

    @_invalidate_cache
    def add_readout(
        self,
        name: str,
        fn: RateFn | sympy.Expr,
        *,
        args: list[str] | None = None,
        unit: sympy.Expr | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
    ) -> Self:
        """Adds a readout to the model.

        Examples
        --------
            >>> model.add_readout("energy_state",
            ...     fn=div,
            ...     args=["NADPH", "NADP*_total"]
            ... )

        Parameters
        ----------
        name
            The name of the readout.
        fn
            The function to be used for the readout.
        args
            The list of arguments for the function.
        unit
            Unit of the readout
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.

        Returns
        -------
        Self
            The instance of the model with the added readout.

        """
        fn, args = fn_and_args(fn, args, origin=name)
        self._insert_id(name=name, ctx="readout")
        self._readouts[name] = Readout(
            fn=fn,
            args=args,
            unit=unit,
            display_name=display_name,
            tex_name=tex_name,
        )
        return self

    def get_readout_names(self) -> list[str]:
        """Retrieve the names of all readouts.

        Examples
        --------
            >>> model.get_readout_names()
                ["energy_state", "redox_state"]

        Returns
        -------
        list[str]
            A list containing the names of the readouts.

        """
        return list(self._readouts)

    @_invalidate_cache
    def add_event(
        self,
        name: str,
        trigger_fn: RateFn,
        *,
        trigger_args: list[str],
        assignments: dict[str, Derived],
        direction: Literal["rising", "falling", "both"] = "both",
        once: bool = False,
        delay: float | Derived = 0.0,
        condition: Derived | None = None,
        priority: float | Derived | None = None,
        fire_at_initial_time: bool = False,
        values_at: Literal["trigger", "execution"] = "trigger",
        persistent_trigger: bool = True,
    ) -> Self:
        """Add an event to the model.

        Events are zero-crossing conditions that apply state or parameter
        assignments when their trigger function changes sign. See
        :class:`Event` for the rules.

        Examples
        --------
            >>> def at_t5(t: float) -> float:
            ...     return t - 5.0
            >>> def set_zero() -> float:
            ...     return 0.0
            >>> model.add_event(
            ...     "drug_dose",
            ...     at_t5,
            ...     trigger_args=["time"],
            ...     assignments={"k1": Derived(fn=set_zero, args=[])},
            ... )

        Parameters
        ----------
        name
            Unique name for the event.
        trigger_fn
            Function returning a float; event fires on sign change.
        trigger_args
            Model names passed as positional args to *trigger_fn*.
        assignments
            Map from target name (variable or parameter) to a :class:`Derived`
            computing the new value.
        direction
            Which crossing fires the event: ``"rising"``, ``"falling"``,
            or ``"both"``.
        once
            If ``True`` the event fires only once (until the integrator's
            ``reset()``); by default it fires on every crossing.
        delay
            Time between trigger and execution (default ``0.0``), a number or
            a :class:`Derived` evaluated at trigger time; see :class:`Event`
            for the stacking / fire-once semantics;
            ``simulate_to_steady_state`` raises for models with delayed events.
        condition
            Exact boolean form of the trigger, for state checks (initial time,
            ``persistent_trigger``, chaining); see :class:`Event`.
        priority
            Execution order at the same instant (higher first); see
            :class:`Event`.
        fire_at_initial_time
            Fire at the initial time if *condition* holds there.
        values_at
            Compute assignment values at ``"trigger"`` (default) or
            ``"execution"`` time.
        persistent_trigger
            If ``False``, a pending execution is cancelled when *condition*
            becomes false before it executes.

        Returns
        -------
        Self
            The model instance (for fluent chaining).

        """
        for target in assignments:
            if target not in self._variables and target not in self._parameters:
                msg = (
                    f"Event assignment target '{target}' is not a known "
                    "variable or parameter. Add it with add_variable() or "
                    "add_parameter() first."
                )
                raise KeyError(msg)

        # Built before _insert_id so an invalid delay doesn't leave the name
        # registered without an event.
        event = Event(
            trigger_fn=trigger_fn,
            trigger_args=trigger_args,
            assignments=assignments,
            direction=direction,
            once=once,
            delay=delay,
            condition=condition,
            priority=priority,
            fire_at_initial_time=fire_at_initial_time,
            values_at=values_at,
            persistent_trigger=persistent_trigger,
        )
        self._insert_id(name=name, ctx="event")
        self._events[name] = event
        return self

    def add_events(self, events: Mapping[str, Event]) -> Self:
        """Add multiple events to the model.

        Examples
        --------
            >>> model.add_events({"dose": Event(...), "shutoff": Event(...)})

        Parameters
        ----------
        events
            Mapping from event name to :class:`Event`.

        Returns
        -------
        Self
            The model instance (for fluent chaining).

        """
        for name, event in events.items():
            self.add_event(
                name,
                event.trigger_fn,
                trigger_args=event.trigger_args,
                assignments=event.assignments,
                direction=event.direction,
                once=event.once,
                delay=event.delay,
                condition=event.condition,
                priority=event.priority,
                fire_at_initial_time=event.fire_at_initial_time,
                values_at=event.values_at,
                persistent_trigger=event.persistent_trigger,
            )
        return self

    def get_event_names(self) -> list[str]:
        """Retrieve the names of all events.

        Examples
        --------
            >>> model.get_event_names()
                ["drug_dose", "feedback_switch"]

        Returns
        -------
        list[str]
            A list containing the names of the events.

        """
        return list(self._events)

    def get_raw_events(self, *, as_copy: bool = True) -> dict[str, Event]:
        """Get copy of events in the model.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the events dictionary.
            If False, return the internal dictionary directly.

        Returns
        -------
        dict[str, Event]
            Dictionary mapping event names to Event objects.

        """
        if as_copy:
            return copy.deepcopy(self._events)
        return self._events

    @_invalidate_cache
    def remove_event(self, name: str) -> Self:
        """Remove an event by its name.

        Examples
        --------
            >>> model.remove_event("drug_dose")

        Parameters
        ----------
        name
            The name of the event to remove.

        Returns
        -------
        Self
            The model instance (for fluent chaining).

        """
        self._remove_id(name=name)
        del self._events[name]
        return self

    def remove_events(self, names: list[str]) -> Self:
        """Remove multiple events from the model.

        Examples
        --------
            >>> model.remove_events(["dose", "shutoff"])

        Parameters
        ----------
        names
            A list of event names to be removed.

        Returns
        -------
        Self
            The model instance (for fluent chaining).

        """
        for name in names:
            self.remove_event(name)
        return self

    def get_raw_readouts(self, *, as_copy: bool = True) -> dict[str, Readout]:
        """Get copy of readouts in the model.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the readouts dictionary.
            If False, return the internal dictionary directly.

        Returns
        -------
        dict[str, Readout]
            Dictionary mapping readout names to Readout objects.

        """
        if as_copy:
            return copy.deepcopy(self._readouts)
        return self._readouts

    @_invalidate_cache
    def remove_readout(self, name: str) -> Self:
        """Remove a readout by its name.

        Examples
        --------
            >>> model.remove_readout("energy_state")

        Parameters
        ----------
        name : str
            The name of the readout to remove.

        Returns
        -------
        Self
            The instance of the class after the readout has been removed.

        """
        self._remove_id(name=name)
        del self._readouts[name]
        return self

    ##########################################################################
    # Surrogates
    ##########################################################################

    @_invalidate_cache
    def add_surrogate(
        self,
        name: str,
        surrogate: SurrogateProtocol,
        args: list[str] | None = None,
        outputs: list[str] | None = None,
        stoichiometries: dict[str, dict[str, float | Derived]] | None = None,
    ) -> Self:
        """Adds a surrogate model to the current instance.

        Examples
        --------
            >>> model.add_surrogate("name", surrogate)

        Parameters
        ----------
        name : str
            The name of the surrogate model.
        surrogate : AbstractSurrogate
            The surrogate model instance to be added.
        args
            Names of the values passed for the surrogate model.
        outputs
            Names of values produced by the surrogate model.
        stoichiometries
            A dictionary mapping reaction names to stoichiometries.

        Returns
        -------
        Self
            The current instance with the added surrogate model.

        """
        self._insert_id(name=name, ctx="surrogate")

        # Update surrogate if necessary
        if args is not None:
            surrogate.args = args
        if outputs is not None:
            surrogate.outputs = outputs
        if stoichiometries is not None:
            surrogate.stoichiometries = stoichiometries

        # Insert ids
        for output in surrogate.outputs:
            self._insert_id(name=output, ctx="surrogate")

        self._surrogates[name] = surrogate
        return self

    def update_surrogate(
        self,
        name: str,
        surrogate: SurrogateProtocol | None = None,
        args: list[str] | None = None,
        outputs: list[str] | None = None,
        stoichiometries: dict[str, dict[str, float | Derived]] | None = None,
    ) -> Self:
        """Update a surrogate model in the model.

        Examples
        --------
            >>> model.update_surrogate("name", surrogate)

        Parameters
        ----------
        name : str
            The name of the surrogate model to update.
        surrogate : AbstractSurrogate
            The new surrogate model instance.
        args
            A list of arguments for the surrogate model.
        outputs
            Names of values produced by the surrogate model.
        stoichiometries
            A dictionary mapping reaction names to stoichiometries.

        Returns
        -------
        Self
            The instance of the model with the updated surrogate model.

        """
        if name not in self._surrogates:
            msg = f"Surrogate {name!r} not found. Available surrogates: {sorted(self._surrogates)}"
            raise KeyError(msg)

        if surrogate is None:
            surrogate = self._surrogates[name]

        # Update existing / passed surrogate (other args always take precendece)
        if args is not None:
            surrogate.args = args
        if outputs is not None:
            surrogate.outputs = outputs
        if stoichiometries is not None:
            surrogate.stoichiometries = stoichiometries

        # Update ids
        for i in self._surrogates[name].outputs:
            self._remove_id(name=i)
        for i in surrogate.outputs:
            self._insert_id(name=i, ctx="surrogate")

        self._surrogates[name] = surrogate
        return self

    def remove_surrogate(self, name: str) -> Self:
        """Remove a surrogate model from the model.

        Parameters
        ----------
        name
            Name of the surrogate to remove.

        Examples
        --------
            >>> model.remove_surrogate("name")

        Returns
        -------
        Self
            The instance of the model with the specified surrogate model removed.

        """
        self._remove_id(name=name)
        surrogate = self._surrogates.pop(name)
        for output in surrogate.outputs:
            self._remove_id(name=output)
        return self

    def get_raw_surrogates(
        self, *, as_copy: bool = True
    ) -> dict[str, SurrogateProtocol]:
        """Get direct copies of model surrogates.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the surrogates dictionary.
            If False, return the internal dictionary directly.

        Returns
        -------
        dict[str, SurrogateProtocol]
            Dictionary mapping surrogate names to surrogate objects.

        """
        if as_copy:
            return copy.deepcopy(self._surrogates)
        return self._surrogates

    def get_surrogate_output_names(
        self,
        *,
        include_fluxes: bool = True,
    ) -> list[str]:
        """Return output names by surrogates.

        Optionally filter out the names of which surrogate outfluxes are actually
        fluxes / reactions rather than variables.

        Parameters
        ----------
        include_fluxes
            whether to also include outputs which are reaction
            names

        """
        names = []
        if include_fluxes:
            for i in self._surrogates.values():
                names.extend(i.outputs)
        else:
            for i in self._surrogates.values():
                names.extend(x for x in i.outputs if x not in i.stoichiometries)
        return names

    def get_surrogate_reaction_names(self) -> list[str]:
        """Return reaction names by surrogates."""
        names = []
        for i in self._surrogates.values():
            names.extend(i.stoichiometries)
        return names

    ##########################################################################
    # Terms
    ##########################################################################

    def _check_term_target(self, name: str, target: str) -> None:
        if target not in self._variables and target not in self._reactions:
            msg = (
                f"Term {name!r}: target {target!r} is neither a variable nor a "
                "reaction of the model"
            )
            raise KeyError(msg)

    ##########################################################################
    # Datasets
    ##########################################################################

    @_invalidate_cache
    def add_data(self, name: str, data: pd.Series | pd.DataFrame) -> Self:
        """Add named data set to model.

        Parameters
        ----------
        name
            Name for the data set.
        data
            Data to attach to the model.

        Returns
        -------
        Self
            The model instance.

        """
        self._insert_id(name=name, ctx="data")
        self._data[name] = data
        return self

    def get_raw_data(self) -> dict[str, pd.Series | pd.DataFrame]:
        """Get a copy of the data sets attached to the model.

        Returns
        -------
        dict[str, pd.Series | pd.DataFrame]
            Dictionary mapping data set names to their data.

        """
        return dict(self._data)

    @_invalidate_cache
    def update_data(self, name: str, data: pd.Series | pd.DataFrame) -> Self:
        """Update named data set.

        Parameters
        ----------
        name
            Name of the existing data set to update.
        data
            New data to replace the existing data set.

        Returns
        -------
        Self
            The model instance.

        """
        self._data[name] = data
        return self

    @_invalidate_cache
    def remove_data(self, name: str) -> Self:
        """Remove data set from model.

        Parameters
        ----------
        name
            Name of the data set to remove.

        Returns
        -------
        Self
            The model instance.

        """
        self._remove_id(name=name)
        self._data.pop(name)
        return self

    ##########################################################################
    # Get dependent values. This includes
    # - derived parameters
    # - derived variables
    # - fluxes
    # - readouts
    ##########################################################################

    def get_arg_names(
        self,
        *,
        include_time: bool,
        include_variables: bool,
        include_parameters: bool,
        include_derived_parameters: bool,
        include_derived_variables: bool,
        include_reactions: bool,
        include_surrogate_variables: bool,
        include_surrogate_fluxes: bool,
        include_readouts: bool,
        include_terms: bool,
    ) -> list[str]:
        """Get names of all kinds of model components.

        Parameters
        ----------
        include_time
            Include "time" as a name.
        include_variables
            Include variable names.
        include_parameters
            Include parameter names.
        include_derived_parameters
            Include derived parameter names.
        include_derived_variables
            Include derived variable names.
        include_reactions
            Include reaction names.
        include_surrogate_variables
            Include surrogate output variable names.
        include_surrogate_fluxes
            Include surrogate reaction names.
        include_readouts
            Include readout names.
        include_terms
            Include term names, the names of their contributions.

        Returns
        -------
        list[str]
            List of selected model component names.

        """
        names = []
        if include_time:
            names.append("time")
        if include_variables:
            names.extend(self.get_variable_names())
        if include_parameters:
            names.extend(self.get_parameter_names())
        if include_derived_variables:
            names.extend(self.get_derived_variable_names())
        if include_derived_parameters:
            names.extend(self.get_derived_parameter_names())
        if include_reactions:
            names.extend(self.get_reaction_names())
        if include_surrogate_variables:
            names.extend(self.get_surrogate_output_names(include_fluxes=False))
        if include_surrogate_fluxes:
            names.extend(self.get_surrogate_reaction_names())
        if include_readouts:
            names.extend(self.get_readout_names())
        if include_terms:
            names.extend(self.get_term_names())
        if self._data:
            arrays = (self._cache or self._create_cache()).array_names
            names = [n for n in names if n not in arrays]
        return names

    def _get_args(
        self,
        variables: dict[str, float],
        time: float = 0.0,
        *,
        cache: ModelCache,
    ) -> dict[str, float]:
        """Generate a dictionary of model components dependent on other components.

        Examples
        --------
            >>> model._get_args({"x1": 1.0, "x2": 2.0}, time=0.0)
                {"x1": 1.0, "x2": 2.0, "k1": 0.1, "time": 0.0}

        Parameters
        ----------
        variables
            A dictionary of concentrations with keys as the names of the substances
            and values as their respective concentrations.
        time
            The time point for the calculation
        cache
            A ModelCache object containing precomputed values and dependencies.
        include_readouts
            A flag indicating whether to include readout values in the returned dictionary.

        Returns
        -------
            dict[str, float]
            A dictionary containing parameter values, derived variables, and optionally readouts,
            with their respective names as keys and their calculated values as values.

        """
        args = cache.all_parameter_values | variables | self._data
        args["time"] = time

        containers = (
            self._derived
            | cache.hidden_nodes
            | self._reactions
            | self._surrogates
            | cache.term_nodes
        )
        for name in cache.dyn_order:
            containers[name].calculate_inpl(name, args)

        for k in self._data:
            args.pop(k)

        return cast(dict[str, float], args)

    def get_args(
        self,
        variables: dict[str, float] | None = None,
        time: float = 0.0,
        *,
        include_time: bool = True,
        include_variables: bool = True,
        include_parameters: bool = True,
        include_derived_parameters: bool = True,
        include_derived_variables: bool = True,
        include_reactions: bool = True,
        include_surrogate_variables: bool = True,
        include_surrogate_fluxes: bool = True,
        include_readouts: bool = False,
        include_terms: bool = True,
    ) -> pd.Series:
        """Generate a pandas Series of arguments for the model.

        Examples
        --------
            # Using initial conditions
            >>> model.get_args()
                {"x1": 1.get_args, "x2": 2.0, "k1": 0.1, "time": 0.0}

            # With custom concentrations
            >>> model.get_args({"x1": 1.0, "x2": 2.0})
                {"x1": 1.0, "x2": 2.0, "k1": 0.1, "time": 0.0}

            # With custom concentrations and time
            >>> model.get_args({"x1": 1.0, "x2": 2.0}, time=1.0)
                {"x1": 1.0, "x2": 2.0, "k1": 0.1, "time": 1.0}

        Parameters
        ----------
        variables
            A dictionary where keys are the names of the concentrations and values are their respective float values.
        time
            The time point at which the arguments are generated.
        include_time
            Whether to include the time as an argument
        include_variables
            Whether to include variables
        include_parameters
            Whether to include parameters
        include_derived_parameters
            Whether to include derived parameters
        include_derived_variables
            Whether to include derived variables
        include_reactions
            Whether to include reactions
        include_surrogate_variables
            Whether to include derive variables obtained from surrogate
        include_surrogate_fluxes
            Whether to include surrogate fluxes
        include_readouts
            Whether to include readouts
        include_terms
            Whether to include term contributions

        Returns
        -------
            A pandas Series containing the generated arguments with float dtype.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        raw = self._get_args(
            variables=self.get_initial_conditions() if variables is None else variables,
            time=time,
            cache=cache,
        )
        if include_readouts:
            for name in cache.readout_order:
                self._readouts[name].calculate_inpl(name, raw)
        for name in cache.array_names:
            raw.pop(name)
        args = pd.Series(raw, dtype=float)
        return args.loc[
            self.get_arg_names(
                include_time=include_time,
                include_variables=include_variables,
                include_parameters=include_parameters,
                include_derived_parameters=include_derived_parameters,
                include_derived_variables=include_derived_variables,
                include_reactions=include_reactions,
                include_surrogate_variables=include_surrogate_variables,
                include_surrogate_fluxes=include_surrogate_fluxes,
                include_readouts=include_readouts,
                include_terms=include_terms,
            )
        ]

    def _get_args_time_course(
        self,
        *,
        variables: pd.DataFrame,
        include_readouts: bool,
    ) -> list[dict[str, float]]:
        if (cache := self._cache) is None:
            cache = self._create_cache()

        rows = []
        for time, values in variables.iterrows():
            args = self._get_args(
                variables=cast(dict, values.to_dict()),
                time=cast(float, time),
                cache=cache,
            )
            if include_readouts:
                for name in cache.readout_order:
                    self._readouts[name].calculate_inpl(name, args)
            for name in cache.array_names:
                args.pop(name)
            rows.append(args)
        return rows

    def get_args_time_course(
        self,
        variables: pd.DataFrame,
        *,
        include_variables: bool = True,
        include_parameters: bool = True,
        include_derived_parameters: bool = True,
        include_derived_variables: bool = True,
        include_reactions: bool = True,
        include_surrogate_variables: bool = True,
        include_surrogate_fluxes: bool = True,
        include_readouts: bool = False,
        include_terms: bool = True,
    ) -> pd.DataFrame:
        """Generate a DataFrame containing time course arguments for model evaluation.

        Examples
        --------
            >>> model.get_args_time_course(
            ...     pd.DataFrame({"x1": [1.0, 2.0], "x2": [2.0, 3.0]}
            ... )
                pd.DataFrame({
                    "x1": [1.0, 2.0],
                    "x2": [2.0, 3.0],
                    "k1": [0.1, 0.1],
                    "time": [0.0, 1.0]},
                )

        Parameters
        ----------
        variables
            A DataFrame containing concentration data with time as the index.
        include_variables
            Whether to include variables
        include_parameters
            Whether to include parameters
        include_derived_parameters
            Whether to include derived parameters
        include_derived_variables
            Whether to include derived variables
        include_reactions
            Whether to include reactions
        include_surrogate_variables
            Whether to include variables derived from surrogates
        include_surrogate_fluxes
            Whether to include surrogate fluxes
        include_readouts
            Whether to include readouts
        include_terms
            Whether to include term contributions

        Returns
        -------
            A DataFrame containing the combined concentration data, parameter values,
            derived variables, and optionally readout variables, with time as an additional column.

        """
        args = pd.DataFrame(
            self._get_args_time_course(
                variables=variables,
                include_readouts=include_readouts,
            ),
            # a time can have two rows, before and after an event
            index=variables.index.to_numpy(),
            dtype=float,
        )

        return args.loc[
            :,
            self.get_arg_names(
                include_time=False,
                include_variables=include_variables,
                include_parameters=include_parameters,
                include_derived_parameters=include_derived_parameters,
                include_derived_variables=include_derived_variables,
                include_reactions=include_reactions,
                include_surrogate_variables=include_surrogate_variables,
                include_surrogate_fluxes=include_surrogate_fluxes,
                include_readouts=include_readouts,
                include_terms=include_terms,
            ),
        ]

    ##########################################################################
    # Get fluxes
    ##########################################################################

    def get_fluxes(
        self,
        variables: dict[str, float] | None = None,
        time: float = 0.0,
        *,
        corrected: bool = False,
    ) -> pd.Series:
        """Calculate the fluxes for the given concentrations and time.

        Examples
        --------
            # Using initial conditions as default
            >>> model.get_fluxes()
                pd.Series({"r1": 0.1, "r2": 0.2})

            # Using custom concentrations
            >>> model.get_fluxes({"x1": 1.0, "x2": 2.0})
                pd.Series({"r1": 0.1, "r2": 0.2})

            # Using custom concentrations and time
            >>> model.get_fluxes({"x1": 1.0, "x2": 2.0}, time=0.0)
                pd.Series({"r1": 0.1, "r2": 0.2})

        Parameters
        ----------
        variables
            A dictionary where keys are variable names and values are their concentrations.
        time
            The time at which to calculate the fluxes. Defaults to 0.0.
        corrected
            Whether to add the contributions of terms targeting reactions.
            The default, mechanistic rates are those the stoichiometry
            applies to.

        Returns
        -------
        Fluxes
            A pandas Series containing the fluxes for each reaction.

        """
        args = self.get_args(variables=variables, time=time)
        fluxes = args.loc[self._flux_names()]
        if corrected:
            return corrected_fluxes(fluxes, args, self._all_terms())
        return fluxes

    def _flux_names(self) -> list[str]:
        return self.get_arg_names(
            include_time=False,
            include_variables=False,
            include_parameters=False,
            include_derived_parameters=False,
            include_derived_variables=False,
            include_reactions=True,
            include_surrogate_variables=False,
            include_surrogate_fluxes=True,
            include_readouts=False,
            include_terms=False,
        )

    def get_fluxes_time_course(
        self, variables: pd.DataFrame, *, corrected: bool = False
    ) -> pd.DataFrame:
        """Generate a time course of fluxes for the given reactions and surrogates.

        Examples
        --------
            >>> model.get_fluxes_time_course(args)
                pd.DataFrame({"v1": [0.1, 0.2], "v2": [0.2, 0.3]})

        This method calculates the fluxes for each reaction in the model using the provided
        arguments and combines them wit      names: list[str] = self.get_reaction_names()
        for surrogate in self._surrogates.values():
            names.extend(surrogate.stoichiometries)h the outputs from the surrogates to create a complete
        time course of fluxes.

        Parameters
        ----------
        variables
            A DataFrame containing the input arguments for the reactions
            and surrogates. Each column corresponds to a specific input
            variable, and each row represents a different time point.
        corrected
            Whether to add the contributions of terms targeting reactions.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the calculated fluxes for each reaction and
            the outputs from the surrogates. The index of the DataFrame matches
            the index of the input arguments.

        """
        args = self.get_args_time_course(variables=variables)
        fluxes = args.loc[:, self._flux_names()]
        if corrected:
            return corrected_fluxes(fluxes, args, self._all_terms())
        return fluxes

    ##########################################################################
    # Get rhs
    ##########################################################################

    def get_dependent(
        self, time: float, variables: Iterable[float]
    ) -> dict[str, float]:
        """Resolve every named model quantity for a given state.

        Includes raw variables, parameters, derived variables/parameters,
        reaction rates, and surrogate outputs - the same namespace
        :class:`Derived` and :class:`Reaction` args are resolved against.
        Event triggers/assignments use this so they can reference any model
        name via the same fn+args pattern, not just raw variables and
        parameters.

        Parameters
        ----------
        time
            The current time point.
        variables
            Array of concentrations, ordered like :meth:`get_variable_names`.

        Returns
        -------
        dict[str, float]
            All named model quantities at this state.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        vars_d: dict[str, float] = dict(
            zip(
                cache.var_names,
                variables,
                strict=True,
            )
        )
        return self._get_args(
            variables=vars_d,
            time=time,
            cache=cache,
        )

    def __call__(self, /, time: float, variables: Iterable[float]) -> tuple[float, ...]:
        """Simulation version of get_right_hand_side.

        Examples
        --------
            >>> model(0.0, np.array([1.0, 2.0]))
                np.array([0.1, 0.2])

        Warning: Swaps t and y!
        This can't get kw args, as the integrators call it with pos-only

        Parameters
        ----------
        time
            The current time point.
        variables
            Array of concentrations


        Returns
        -------
            The rate of change of each variable in the model.

        """
        dependent: dict[str, float] = self.get_dependent(time, variables)
        cache = cast(ModelCache, self._cache)

        dxdt = dict.fromkeys(cache.var_names, 0.0)
        for k, stoc in cache.stoich_by_cpds.items():
            for flux, n in stoc.items():
                dxdt[k] += n * dependent[flux]
        for k, sd in cache.dyn_stoich_by_cpds.items():
            for flux, dv in sd.items():
                n = dv.calculate(dependent)
                dxdt[k] += n * dependent[flux]
        for k, stoc in cache.term_stoich_by_cpds.items():
            for term, n in stoc.items():
                dxdt[k] += n * dependent[term]
        for k, sd in cache.term_dyn_stoich_by_cpds.items():
            for term, dv in sd.items():
                dxdt[k] += dv.calculate(dependent) * dependent[term]
        return tuple(dxdt[i] for i in cache.var_names)

    def _get_right_hand_side(
        self,
        *,
        args: dict[str, float],
        var_names: list[str],
        cache: ModelCache,
    ) -> pd.Series:
        dxdt = pd.Series(np.zeros(len(var_names), dtype=float), index=var_names)
        for k, stoc in cache.stoich_by_cpds.items():
            for flux, n in stoc.items():
                dxdt[k] += n * args[flux]

        for k, sd in cache.dyn_stoich_by_cpds.items():
            for flux, dv in sd.items():
                n = dv.fn(*(args[i] for i in dv.args))
                dxdt[k] += n * args[flux]
        for k, stoc in cache.term_stoich_by_cpds.items():
            for term, n in stoc.items():
                dxdt[k] += n * args[term]
        for k, sd in cache.term_dyn_stoich_by_cpds.items():
            for term, dv in sd.items():
                dxdt[k] += dv.fn(*(args[i] for i in dv.args)) * args[term]
        return dxdt

    def get_right_hand_side(
        self,
        variables: dict[str, float] | None = None,
        time: float = 0.0,
    ) -> pd.Series:
        """Calculate the right-hand side of the differential equations for the model.

        Examples
        --------
            # Using initial conditions as default
            >>> model.get_right_hand_side()
                pd.Series({"x1": 0.1, "x2": 0.2})

            # Using custom concentrations
            >>> model.get_right_hand_side({"x1": 1.0, "x2": 2.0})
                pd.Series({"x1": 0.1, "x2": 0.2})

            # Using custom concentrations and time
            >>> model.get_right_hand_side({"x1": 1.0, "x2": 2.0}, time=0.0)
                pd.Series({"x1": 0.1, "x2": 0.2})

        Parameters
        ----------
        variables
            A dictionary mapping compound names to their concentrations.
        time
            The current time point. Defaults to 0.0.

        Returns
        -------
            The rate of change of each variable in the model.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        var_names = self.get_variable_names()
        args = self._get_args(
            variables=self.get_initial_conditions() if variables is None else variables,
            time=time,
            cache=cache,
        )
        return self._get_right_hand_side(args=args, var_names=var_names, cache=cache)

    def get_right_hand_side_time_course(self, args: pd.DataFrame) -> pd.DataFrame:
        """Calculate the right-hand side of the differential equations for the model.

        Parameters
        ----------
        args
            DataFrame where each row contains the model arguments (variables,
            parameters, derived quantities) at a given time point.

        Returns
        -------
        pd.DataFrame
            DataFrame of right-hand side values indexed by time.

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        var_names = self.get_variable_names()

        rows = []
        for time, variables in args.iterrows():
            rows.append(
                self._get_right_hand_side(
                    args=cast(dict, {"time": time} | variables.to_dict()),
                    var_names=var_names,
                    cache=cache,
                )
            )
        return pd.DataFrame(rows, index=args.index.to_numpy())

    def get_flux_contributions_time_course(
        self, variable: str, args: pd.DataFrame
    ) -> pd.DataFrame:
        """Contribution of every rate to the derivative of one variable.

        Each column is a reaction, surrogate flux or term times its
        coefficient for `variable`, with dynamic coefficients evaluated at
        every time point. The columns sum to the variable's right-hand side.

        Parameters
        ----------
        variable
            Name of the variable
        args
            DataFrame where each row contains the model arguments at a time
            point, as returned by `get_args_time_course`.

        Returns
        -------
        pd.DataFrame
            Contributions by time and rate name

        """
        if (cache := self._cache) is None:
            cache = self._create_cache()
        if variable not in cache.var_names:
            msg = f"'{variable}' is not a variable of the model"
            raise KeyError(msg)

        if "time" not in args.columns:
            args = args.assign(time=args.index.to_numpy(dtype=float))
        contributions: dict[str, np.ndarray] = {}
        for static, dynamic in (
            (cache.stoich_by_cpds, cache.dyn_stoich_by_cpds),
            (cache.term_stoich_by_cpds, cache.term_dyn_stoich_by_cpds),
        ):
            for name, n in static.get(variable, {}).items():
                contributions[name] = n * args[name].to_numpy(dtype=float)
            for name, dv in dynamic.get(variable, {}).items():
                n = np.array(
                    [
                        dv.fn(*row)
                        for row in args.loc[:, dv.args].itertuples(index=False)
                    ],
                    dtype=float,
                )
                contributions[name] = n * args[name].to_numpy(dtype=float)
        return pd.DataFrame(contributions, index=args.index)

    ##########################################################################
    # Check units
    ##########################################################################

    def check_units(self, time_unit: Quantity) -> UnitCheck:
        """Check unit consistency per differential equation and reaction.

        Every flux and term contribution entering a variable's derivative is
        compared to `[x]/[t]`. An additive term needs its target's unit
        (`[x]/[t]` for a variable, the rate unit for a reaction), a relative
        term has to be dimensionless and a callable mechanism has to return
        the target's unit. Reaction terms are checked on every variable the
        reaction touches. Contributions of hidden-state blocks are assumed to
        be consistent (their scales carry the units implicitly) and listed in
        `UnitCheck.assumed_consistent`.

        Parameters
        ----------
        time_unit
            The unit of time used in the model (e.g. seconds, minutes).

        Returns
        -------
        UnitCheck
            Results of the unit consistency check.

        """
        # units of derived values and reactions computed from their inputs
        computed_units: dict[str, sympy.Expr | None] = {}

        def fn_unit(
            fn: Callable,
            args: list[str],
            owner: str,
            stack: tuple[str, ...],
        ) -> sympy.Expr | None:
            unit_per_arg = {
                sympy.Symbol(arg): arg_unit(arg, owner, stack) for arg in args
            }
            if any(i is None for i in unit_per_arg.values()):
                return None
            symbolic_fn = fn_to_sympy_expr(
                fn,
                origin="unit-checking",
                model_args=list_of_symbols(args),
            )
            if symbolic_fn is None:
                return None
            return unit_of_expr(symbolic_fn, unit_per_arg)  # type: ignore[arg-type]

        surrogate_units = {
            output: surrogate.units.get(output)
            for surrogate in self._surrogates.values()
            for output in surrogate.outputs
        }

        all_terms = self._all_terms()
        # h, weights, biases and internal nodes of blocks are dimensionless
        block_names = {
            *self.get_hidden_state_names(),
            *self.get_weight_names(),
            *self._hidden_state_nodes(),
        }

        def target_unit(target: str, stack: tuple[str, ...]) -> sympy.Expr | None:
            """Unit of the value a term on `target` acts on."""
            if (var := self._variables.get(target)) is not None:
                return None if var.unit is None else var.unit / time_unit  # type: ignore[operator]
            if target in block_names:
                return unit_of(1 / time_unit)  # type: ignore[operator]
            return arg_unit(target, target, stack)

        def arg_unit(arg: str, owner: str, stack: tuple[str, ...]) -> sympy.Expr | None:
            if arg == "time":
                return time_unit
            if arg in surrogate_units:
                return surrogate_units[arg]
            if arg in block_names:
                return sympy.S.One
            if (term := all_terms.get(arg)) is not None:
                # a contribution has the unit of its target
                return target_unit(term.target, stack)
            if arg in self._data:
                # data (e.g. spectra) carries no unit information
                return None
            if (par := self._parameters.get(arg)) is not None:
                return par.unit
            if (var := self._variables.get(arg)) is not None:
                return var.unit
            if (
                fn_el := self._derived.get(arg) or self._reactions.get(arg)
            ) is not None:
                if fn_el.unit is not None:
                    return fn_el.unit
                if arg in stack:
                    msg = f"Cyclic dependency while resolving unit of '{arg}'"
                    raise ValueError(msg)
                if arg not in computed_units:
                    computed_units[arg] = fn_unit(
                        fn_el.fn, fn_el.args, arg, (*stack, arg)
                    )
                return computed_units[arg]
            msg = f"Argument '{arg}' in '{owner}' is neither a parameter, variable, derived value, reaction nor surrogate output - unit checking only supports those"
            raise NotImplementedError(msg)

        def stoich_unit(stoich: float | Derived, owner: str) -> sympy.Expr | None:
            if not isinstance(stoich, Derived):
                return sympy.S.One
            if stoich.unit is not None:
                return stoich.unit
            return fn_unit(stoich.fn, stoich.args, owner, ())

        flux_units: dict[str, dict[str, sympy.Expr | None]] = {}
        # a rate that is identically zero is compatible with any unit
        zero_rates: set[str] = set()
        for name, rxn in self._reactions.items():
            symbolic_rate = fn_to_sympy_expr(
                rxn.fn, origin="unit-checking", model_args=list_of_symbols(rxn.args)
            )
            if symbolic_rate is not None and symbolic_rate.is_zero:
                zero_rates.add(name)
            rxn_unit = fn_unit(rxn.fn, rxn.args, name, (name,))
            for var, stoich in rxn.stoichiometry.items():
                factor = stoich_unit(stoich, name)
                flux_units.setdefault(var, {})[name] = (
                    None
                    if rxn_unit is None or factor is None
                    else unit_of(rxn_unit * factor)  # type: ignore[operator]
                )
        for surrogate in self._surrogates.values():
            for flux, stoichs in surrogate.stoichiometries.items():
                for var, stoich in stoichs.items():
                    flux_unit = surrogate_units.get(flux)
                    factor = stoich_unit(stoich, flux)
                    flux_units.setdefault(var, {})[flux] = (
                        None
                        if flux_unit is None or factor is None
                        else unit_of(flux_unit * factor)  # type: ignore[operator]
                    )

        def contribution_unit(name: str, term: Term) -> sympy.Expr | None:
            base = target_unit(term.target, ())
            value = (
                term.unit
                if term.unit is not None
                else fn_unit(term.fn, term.args, name, (name,))
            )
            if base is None or value is None:
                return None
            mechanism = term.mechanism
            if mechanism.name == "additive":
                return value
            if mechanism.name == "relative":
                return unit_of(base * value)  # type: ignore[operator]
            symbolic = fn_to_sympy_expr(
                mechanism.fn,
                origin=f"mechanism of {name}",
                model_args=list_of_symbols(["base", "term"]),
            )
            if symbolic is None:
                return None
            return unit_of_expr(
                symbolic, {sympy.Symbol("base"): base, sympy.Symbol("term"): value}
            )

        block_terms = {
            k
            for block in self._lowered_hidden_states()
            for k, v in block.terms.items()
            if v.target not in block_names
        }
        for name, term in all_terms.items():
            if term.target in block_names:
                continue  # dh/dt of a hidden state
            fan_out: Mapping[str, float | Derived] = (
                {term.target: 1.0}
                if term.target in self._variables
                else self._reactions[term.target].stoichiometry
            )
            if name in block_terms:
                for var in fan_out:
                    flux_units.setdefault(var, {})[name] = None
                continue
            symbolic_term = fn_to_sympy_expr(
                term.fn, origin="unit-checking", model_args=list_of_symbols(term.args)
            )
            if symbolic_term is not None and symbolic_term.is_zero:
                zero_rates.add(name)
            unit = contribution_unit(name, term)
            for var, stoich in fan_out.items():
                factor = stoich_unit(stoich, name)
                flux_units.setdefault(var, {})[name] = (
                    None if unit is None or factor is None else unit_of(unit * factor)  # type: ignore[operator]
                )

        check_per_variable = {}
        for name, var in self._variables.items():
            if (var_unit := var.unit) is None:
                continue
            expected = var_unit / time_unit  # type: ignore[operator]
            check_per_rxn: dict[str, bool | Failure | None] = {}
            for rxn, flux_unit in flux_units.get(name, {}).items():
                if rxn in zero_rates or rxn in block_terms:
                    check_per_rxn[rxn] = True
                elif flux_unit is None:
                    check_per_rxn[rxn] = None
                elif flux_unit == expected:
                    check_per_rxn[rxn] = True
                else:
                    check_per_rxn[rxn] = Failure(expected=expected, obtained=flux_unit)
            check_per_variable[name] = check_per_rxn
        return UnitCheck(check_per_variable, assumed_consistent=sorted(block_terms))

    def infer_units(self, time_unit: Quantity) -> UnitInference:
        """Infer physical units for all model components via constraint propagation.

        Propagates known units (explicitly set on parameters, variables, etc.)
        forward through function graphs and backward through the ODE structure
        until no further units can be derived (fixpoint).

        Components with an explicit unit act as anchors and are never overwritten.
        When two independent inferences disagree for the same component, a
        :class:`Conflict` is reported instead of a unit.

        Parameters
        ----------
        time_unit
            The unit of time used in the model
            (e.g. ``sympy.physics.units.second``).

        Returns
        -------
        UnitInference
            Per-component inference results.  The model itself is **not**
            modified; call ``result.apply_to(model)`` to write units back.

        Examples
        --------
        >>> from sympy.physics.units import second, mole
        >>> result = model.infer_units(time_unit=second)
        >>> result.reactions["v1"]       # inferred reaction unit
        >>> result.apply_to(model)       # write back to model

        """
        return _infer_units(
            parameters=self._parameters,
            variables=self._variables,
            reactions=self._reactions,
            derived=self._derived,
            readouts=self._readouts,
            time_unit=time_unit,
            surrogates=self._surrogates,
            terms=self._terms,
            block_terms={
                k: v.target
                for block in self._lowered_hidden_states()
                for k, v in block.terms.items()
            },
            dimensionless=[
                *self.get_hidden_state_names(),
                *self.get_weight_names(),
                *self._hidden_state_nodes(),
            ],
        )
