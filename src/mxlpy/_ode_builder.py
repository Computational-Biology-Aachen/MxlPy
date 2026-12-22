# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Model for Metabolic System Representation.

This module provides the core Model class and supporting functionality for representing
metabolic models, including diff_eqs, variables, parameters and derived quantities.

"""

from __future__ import annotations

import copy
import inspect
import itertools as it
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self, cast, overload

import numpy as np
import pandas as pd
from wadler_lindig import pformat

from mxlpy import _topo
from mxlpy._hidden_states import HiddenStates, HiddenStatesMixin
from mxlpy._terms import TermsMixin
from mxlpy.meta.source_tools import fn_to_sympy_expr
from mxlpy.meta.sympy_tools import (
    fn_and_args,
    list_of_symbols,
    updated_fn_and_args,
)
from mxlpy.surrogates.abstract_ode import AbstractOdeSurrogate
from mxlpy.types import (
    Annotation,
    Derived,
    DiffEq,
    Event,
    InitialAssignment,
    Parameter,
    Readout,
    Slider,
    StructureToken,
    Term,
    _calculate_ieee,
)
from mxlpy.unit_inference import (
    MdText,
    _fmt_failed,
    _fmt_success,
    _latex_view,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import sympy

    from mxlpy.surrogates.abstract_ode import OdeSurrogateProtocol
    from mxlpy.types import Callable, Param, RateFn, RetType

LOGGER = logging.getLogger(__name__)

__all__ = [
    "ArityMismatchError",
    "Failure",
    "LOGGER",
    "ModelCache",
    "OdeModelBuilder",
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
    """Container for unit check."""

    per_variable: dict[str, dict[str, bool | Failure | None]]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def correct_diff_eqs(self) -> dict[str, bool]:
        """Get all correctly annotated diff_eqs by variable."""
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
        self = cast(OdeModelBuilder, args[0])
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
        self = cast(OdeModelBuilder, args[0])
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
    initial_conditions: dict[str, float]
    array_names: frozenset[str] = frozenset()
    # (contribution name, target, term), surrogate targets (term None) first
    term_plan: list[tuple[str, str, Term | None]] = field(default_factory=list)
    hidden_nodes: dict[str, Derived] = field(default_factory=dict)
    hidden_states: list[str] = field(default_factory=list)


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
class OdeModelBuilder(TermsMixin, HiddenStatesMixin):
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
    _diff_eqs
        Dictionary of diff_eqs in the model.
    _surrogates
        Dictionary of surrogate models.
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
    _diff_eqs: dict[str, DiffEq] = field(default_factory=dict)
    _parameters: dict[str, Parameter] = field(default_factory=dict)
    _derived: dict[str, Derived] = field(default_factory=dict)
    _readouts: dict[str, Readout] = field(default_factory=dict)
    _data: dict[str, pd.Series | pd.DataFrame] = field(default_factory=dict)
    _annotations: list[Annotation] = field(default_factory=list)
    # No add_event/authoring API yet (unlike KineticModelBuilder) — this
    # field exists only so Simulator._initialise_integrator's generic
    # `model._events` read doesn't crash on an OdeModelBuilder. Always
    # empty until events are actually implemented here.
    _events: dict[str, Event] = field(default_factory=dict)
    # OdeSurrogateProtocol, not SurrogateProtocol (mxlpy.surrogates.abstract)
    # — deliberately a different, unrelated interface: an output here
    # additively feeds an existing diff_eq's dx/dt directly (`targets`, no
    # coefficient) rather than via a reaction-shaped stoichiometric
    # coefficient (see mxlpy.surrogates.abstract_ode's module docstring).
    _surrogates: dict[str, OdeSurrogateProtocol] = field(default_factory=dict)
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
        elements, diff_eqs, and surrogates to populate the cache.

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
            for k, v in self._diff_eqs.items()
            if not isinstance(init := v.initial_value, InitialAssignment)
        } | self._hidden_state_initial_values()
        # Weights are constant over a run, like parameters
        weights = self.get_weight_values()
        all_parameter_names |= set(weights)
        hidden_nodes = self._hidden_state_nodes()
        initial_assignments: dict[str, InitialAssignment] = {
            k: init
            for k, v in self._diff_eqs.items()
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
            self._readouts.items(),
            self._terms.items(),
        ):
            if not _check_function_arity(el.fn, len(el.args)):
                raise ArityMismatchError(name, el.fn, el.args)

        # Terms are evaluated after every diff eq, see `_get_args`. Besides
        # readouts, only later terms can read their contributions.
        terms = self._all_terms()
        for name, el in it.chain(
            self._derived.items(), self._diff_eqs.items(), self._surrogates.items()
        ):
            if used := sorted(set(terms) & set(el.args)):
                msg = (
                    f"{name!r} reads the term contributions {used}, which an "
                    "OdeModelBuilder computes after the derivatives. Only readouts "
                    "and later terms can read them"
                )
                raise ValueError(msg)

        # Sort derived, surrogates & diff_eqs. Surrogates are folded into
        # the same topological sort as derived (mirroring
        # KineticModelBuilder's `to_sort = ... | self._reactions |
        # self._surrogates` exactly) so a surrogate's derived-only outputs
        # (not in any `targets` mapping) are full peers of a real `Derived`
        # — referenceable by name from another diff_eq's `fn`/`args`, not
        # just from downstream readouts — and so a surrogate can itself
        # depend on an earlier derived value or another surrogate's output.
        available = (
            set(base_parameter_values)
            | set(base_variable_values)
            | set(weights)
            | set(self._data)
            | {"time"}
        )
        derived = self._derived | hidden_nodes
        to_sort = initial_assignments | derived | self._surrogates
        order = _topo.sort_dependencies(
            available=available,
            elements=[
                _topo.Dependency(name=k, required=set(v.args), provided={k})
                if not isinstance(v, AbstractOdeSurrogate)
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
            available=set(dependent) | set(terms),
            elements=[
                _topo.Dependency(name=k, required=set(v.args), provided={k})
                for k, v in self._readouts.items()
            ],
        )

        # Split derived/surrogates into static and dynamic variables.
        # `dyn_order` here is *dynamic derived quantities and every
        # surrogate output, unconditionally* — every diff_eq's own rate law
        # is evaluated separately in `_get_args` (from a frozen snapshot,
        # not in-place: see its own comment for why in-place mutation is
        # wrong for diff_eqs specifically, unlike derived quantities).
        static_order = []
        dyn_order = []
        for name in order:
            if name in self._diff_eqs or name in hidden_assignments:
                # `order` only contains this name at all when the variable
                # has a *dynamic* initial value (via `initial_assignments`
                # above) — that pass computes the initial value only, never
                # this diff_eq's own rate law `fn`.
                continue
            if name in self._surrogates:
                # Always dynamic — same reasoning as KineticModelBuilder's
                # identical `name in self._reactions or name in
                # self._surrogates` check: a surrogate's output is a live
                # NN prediction, never a value that could be folded into
                # `all_parameter_values` once and reused.
                dyn_order.append(name)
            elif name in self._parameters:
                static_order.append(name)
            elif all(i in all_parameter_names for i in derived[name].args):
                static_order.append(name)
                all_parameter_names.add(name)
            else:
                dyn_order.append(name)

        known = set(dependent)
        for name, term in terms.items():
            if missing := [a for a in term.args if a not in known]:
                msg = (
                    f"Term {name!r}: unknown args {missing}. Terms of an "
                    "OdeModelBuilder can read variables, parameters, derived "
                    "values, surrogate outputs, data, time and earlier terms"
                )
                raise KeyError(msg)
            known.add(name)
        term_plan: list[tuple[str, str, Term | None]] = [
            (output, target, None)
            for surrogate in self._surrogates.values()
            for output, targets in surrogate.targets.items()
            for target in targets
        ]
        term_plan.extend((k, v.target, v) for k, v in terms.items())

        var_names = self.get_variable_names()
        initial_conditions: dict[str, float] = {
            k: cast(float, dependent[k]) for k in var_names
        }
        all_parameter_values = base_parameter_values | weights
        for name in static_order:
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
            initial_conditions=initial_conditions,
            # arrays come only from data, so a model without data has none
            array_names=frozenset(
                k for k in self._derived if np.ndim(dependent[k]) != 0
            )
            if self._data
            else frozenset(),
            term_plan=term_plan,
            hidden_nodes=hidden_nodes,
            hidden_states=self.get_hidden_state_names(),
        )
        return self._cache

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
            msg = "'time' is a reserved identifier - it represents the simulation time and cannot be used as a parameter, variable, derived, or diff_eq name"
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
        fn: RateFn,
        args: list[str],
        initial_value: float | None = None,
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
            A dictionary mapping diff_eq names to stoichiometries for the new variable. Defaults to None.

        Returns
        -------
        Self
            The instance of the model with the parameter converted to a variable.

        """
        value = self._parameters[name].value if initial_value is None else initial_value
        self.remove_parameter(name)
        self.add_diff_eq(
            name,
            initial_value=value,
            fn=fn,
            args=args,
        )

        return self

    def get_unused_parameters(self) -> set[str]:
        """Get parameters which aren't used in the model."""
        args = set()
        for diff_eq in self._diff_eqs.values():
            args.update(diff_eq.args)
            if isinstance(init := diff_eq.initial_value, InitialAssignment):
                args.update(init.args)
        for parameter in self._parameters.values():
            if isinstance(init := parameter.value, InitialAssignment):
                args.update(init.args)
        for derived in self._derived.values():
            args.update(derived.args)
        for surrogate in self._surrogates.values():
            args.update(surrogate.args)
        for readout in self._readouts.values():
            args.update(readout.args)
        for term in self._terms.values():
            args.update(term.args)

        return set(self._parameters).difference(args)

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
    # diff_eqs
    ###########################################################################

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

    @_invalidate_values
    def update_variable(
        self,
        name: str,
        initial_value: float | InitialAssignment,
    ) -> Self:
        """Updates the initial value of a variable in the model.

        Examples
        --------
            >>> model.update_variable("x1", 2.0)

        Parameters
        ----------
        name
            The name of the variable to update.
        initial_value
            The initial condition or value to set for the variable.

        Returns
        -------
        Self
            The instance of the model with the updated variable.

        """
        if name not in self._diff_eqs and self._update_hidden_state(
            name, initial_value
        ):
            return self
        if name not in self._diff_eqs:
            msg = f"Variable {name!r} not found. Available variables: {sorted(self._diff_eqs)}"
            raise KeyError(msg)
        if isinstance(initial_value, InitialAssignment) or isinstance(
            self._diff_eqs[name].initial_value, InitialAssignment
        ):
            # Initial assignments are part of the structure
            self._structure = StructureToken()
        self._diff_eqs[name].initial_value = initial_value
        return self

    def update_variables(
        self, variables: Mapping[str, float | InitialAssignment]
    ) -> Self:
        """Updates the initial values of multiple variables in the model.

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
            self.update_variable(k, v)
        return self

    def make_diff_eq_static(self, name: str, value: float | None = None) -> Self:
        """Converts a variable to a static parameter.

        This removes the variable from the stoichiometries of all diff_eqs and surrogates.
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
            self._diff_eqs[name].initial_value if value is None else value
        )
        self.remove_diff_eq(name)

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

    @property
    def diff_eqs(self) -> TableView:
        """Get view of diff_eqs."""
        index = list(self._diff_eqs.keys())
        data = [
            {
                "value": _latex_view(
                    fn_to_sympy_expr(
                        rxn.fn,
                        origin=name,
                        model_args=list_of_symbols(rxn.args),
                    )
                ),
                "initial": _latex_view(
                    fn_to_sympy_expr(
                        init.fn,
                        origin=name,
                        model_args=list_of_symbols(init.args),
                    )
                )
                if isinstance(init := rxn.initial_value, InitialAssignment)
                else str(init),
                "unit": _latex_view(unit) if (unit := rxn.unit) is not None else "",
            }
            for name, rxn in self._diff_eqs.items()
        ]
        return TableView(data=pd.DataFrame(data, index=index))

    def get_raw_diff_eqs(self, *, as_copy: bool = True) -> dict[str, DiffEq]:
        """Retrieve the diff_eqs in the model.

        Parameters
        ----------
        as_copy
            If True, return a deep copy of the diff_eqs dictionary.
            If False, return the internal dictionary directly.

        Examples
        --------
            >>> model.diff_eqs
                {"r1": diff_eq(fn1, {"x1": -1, "x2": 1}, ["k1"]),

        Returns
        -------
        dict[str, diff_eq]
            A deep copy of the diff_eqs dictionary.

        """
        if as_copy:
            return copy.deepcopy(self._diff_eqs)
        return self._diff_eqs

    @overload
    def add_diff_eq(
        self,
        name: str,
        initial_value: float | InitialAssignment,
        fn: sympy.Expr,
        *,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        # source: str | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self: ...

    @overload
    def add_diff_eq(
        self,
        name: str,
        initial_value: float | InitialAssignment,
        fn: RateFn,
        *,
        args: list[str],
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        # source: str | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self: ...

    @_invalidate_cache
    def add_diff_eq(
        self,
        name: str,
        initial_value: float | InitialAssignment,
        fn: RateFn | sympy.Expr,
        *,
        args: list[str] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        # source: str | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self:
        """Adds a diff_eq to the model.

        Examples
        --------
            >>> model.add_diff_eq("v1",
            ...     fn=mass_action,
            ...     args=["x1", "kf1"],
            ...     stoichiometry={"x1": -1, "x2": 1},
            ... )

        Parameters
        ----------
        name
            The name of the diff_eq.
        fn
            The function representing the diff_eq.
        args
            A list of arguments for the diff_eq function.
        stoichiometry
            The stoichiometry of the diff_eq, mapping variables to their coefficients.
        unit
            Unit of the rate
        annotations
            MIRIAM annotation(s) for the diff_eq (bqbiol qualifiers).
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.
        slider
            Interactive-slider configuration for mxlweb.

        Returns
        -------
        Self
            The instance of the model with the added diff_eq.

        """
        fn, args = fn_and_args(fn, args, origin=name)
        self._insert_id(name=name, ctx="diff_eq")
        self._diff_eqs[name] = DiffEq(
            fn=fn,
            initial_value=initial_value,
            args=args,
            unit=unit,
            annotations=_normalize_annotations(annotations),
            display_name=display_name,
            tex_name=tex_name,
            slider=slider,
        )
        return self

    def get_diff_eq_names(self) -> list[str]:
        """Retrieve the names of all diff_eqs.

        Examples
        --------
            >>> model.get_diff_eq_names()
                ["v1", "v2"]

        Returns
        -------
        list[str]
            A list containing the names of the diff_eqs.

        """
        return list(self._diff_eqs)

    def get_variable_names(self) -> list[str]:
        """Retrieve the names of all state variables (diff_eqs).

        Alias for `get_diff_eq_names`, needed under this name specifically
        because `Simulator` calls it generically across builder types (it
        was written against `KineticModelBuilder`'s naming, where a
        "variable" is a distinct concept from a "reaction").

        Examples
        --------
            >>> model.get_variable_names()
                ["v1", "v2"]

        Returns
        -------
        list[str]
            A list containing the names of the diff_eqs, then the states of
            hidden-state blocks.

        """
        return self.get_diff_eq_names() + self.get_hidden_state_names()

    def _user_variable_names(self) -> list[str]:
        return self.get_diff_eq_names()

    @overload
    def update_diff_eq(
        self,
        name: str,
        *,
        initial_value: float | InitialAssignment,
        fn: sympy.Expr,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self: ...

    @overload
    def update_diff_eq(
        self,
        name: str,
        *,
        initial_value: float | InitialAssignment,
        fn: RateFn | None = None,
        args: list[str] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self: ...

    @_invalidate_cache
    def update_diff_eq(
        self,
        name: str,
        *,
        initial_value: float | InitialAssignment,
        fn: RateFn | sympy.Expr | None = None,
        args: list[str] | None = None,
        unit: sympy.Expr | None = None,
        annotations: Annotation | Iterable[Annotation] | None = None,
        display_name: str | None = None,
        tex_name: str | None = None,
        slider: Slider | None = None,
    ) -> Self:
        """Updates the properties of an existing diff_eq in the model.

        Examples
        --------
            >>> model.update_diff_eq("v1",
            ...     fn=mass_action,
            ...     args=["x1", "kf1"],
            ...     stoichiometry={"x1": -1, "x2": 1},
            ... )

        Parameters
        ----------
        name
            The name of the diff_eq to update.
        fn
            The new function for the diff_eq. If None, the existing function is retained.
        args
            The new arguments for the diff_eq. If None, the existing arguments are retained.
        stoichiometry
            The new stoichiometry for the diff_eq. If None, the existing stoichiometry is retained.
        unit
            Unit of the diff_eq
        annotations
            MIRIAM annotation(s) to replace the diff_eq's annotations.
        display_name
            Human-readable name, e.g. for user interfaces.
        tex_name
            LaTeX rendering of the name.
        slider
            Interactive-slider configuration for mxlweb.

        Returns
        -------
        Self
            The instance of the model with the updated diff_eq.

        """
        diff_eq = self._diff_eqs[name]
        diff_eq.fn, diff_eq.args = updated_fn_and_args(
            fn, args, origin=name, old_fn=diff_eq.fn, old_args=diff_eq.args
        )
        diff_eq.initial_value = (
            diff_eq.initial_value if initial_value is None else initial_value
        )

        diff_eq.unit = diff_eq.unit if unit is None else unit
        if annotations is not None:
            diff_eq.annotations = _normalize_annotations(annotations)
        if display_name is not None:
            diff_eq.display_name = display_name
        if tex_name is not None:
            diff_eq.tex_name = tex_name
        if slider is not None:
            diff_eq.slider = slider
        return self

    @_invalidate_cache
    def remove_diff_eq(self, name: str, *, remove_targets: bool = True) -> Self:
        """Remove a diff_eq from the model by its name.

        Examples
        --------
            >>> model.remove_diff_eq("v1")

        Parameters
        ----------
        name
            The name of the diff_eq to be removed.
        remove_targets
            Whether to also strip `name` out of every surrogate's
            `targets` (mirrors `KineticModelBuilder.remove_variable`'s
            `remove_stoichiometries`). Leaving a removed diff_eq's name
            behind in a surrogate's `targets` would raise a `KeyError` the
            next time the model is evaluated — `_get_args`'s summation
            pass assumes every `targets` value is a live diff_eq. Also
            removes the terms targeting it.

        Returns
        -------
        Self
            The instance of the model with the diff_eq removed.

        """
        self._check_not_hidden_state(name)
        self._remove_targeting_terms(name, remove=remove_targets)
        if remove_targets:
            for surrogate in self._surrogates.values():
                for targets in surrogate.targets.values():
                    if name in targets:
                        cast(list, targets).remove(name)

        self._remove_id(name=name)
        self._diff_eqs.pop(name)
        return self

    def _check_term_target(self, name: str, target: str) -> None:
        if target not in self._diff_eqs:
            msg = f"Term {name!r}: target {target!r} is not a diff_eq of the model"
            raise KeyError(msg)

    ##########################################################################
    # Surrogates (see mxlpy.surrogates.abstract_ode)
    ##########################################################################

    @_invalidate_cache
    def add_surrogate(self, name: str, surrogate: OdeSurrogateProtocol) -> Self:
        """Add an ode surrogate to the model.

        Unlike `KineticModelBuilder.add_surrogate`, every diff_eq name
        appearing in `surrogate.targets`' values must already exist — an
        ode surrogate's targeted output(s) additively feed an *existing*
        diff_eq's dx/dt directly, they don't introduce a new named
        reaction the way a kinetic surrogate's stoichiometry-composed
        outputs do. An output absent from `targets` needs no such check —
        it's a plain derived value, usable anywhere by name (mirrors a
        kinetic surrogate output with no stoichiometry entry).

        Examples
        --------
            >>> model.add_surrogate("corr", surrogate)

        Parameters
        ----------
        name
            The name of the surrogate.
        surrogate
            The surrogate instance (see
            `mxlpy.surrogates.abstract_ode.AbstractOdeSurrogate`).

        Returns
        -------
        Self
            The current instance with the added surrogate.

        """
        # Validated before any `_insert_id` call, not after: a validation
        # failure here must not leave `name` registered but absent from
        # `self._surrogates` — an unrecoverable half-added state
        # (`remove_surrogate` would then raise too, since it pops from
        # `self._surrogates`).
        for output, targets in surrogate.targets.items():
            for target in targets:
                if target not in self._diff_eqs:
                    msg = (
                        f"Surrogate {name!r} output {output!r} targets "
                        f"unknown diff_eq {target!r} — an ode surrogate's "
                        "targeted output(s) must already be added via "
                        "add_diff_eq."
                    )
                    raise KeyError(msg)
        self._insert_id(name=name, ctx="surrogate")
        for output in surrogate.outputs:
            self._insert_id(name=output, ctx="surrogate")
        self._surrogates[name] = surrogate
        return self

    def get_raw_surrogates(
        self, *, as_copy: bool = True
    ) -> dict[str, OdeSurrogateProtocol]:
        """Return the model's raw surrogates.

        Parameters
        ----------
        as_copy
            Whether to return a deep copy (default) or the live internal
            dict.

        Returns
        -------
        dict[str, OdeSurrogateProtocol]
            Mapping of surrogate name to surrogate instance.

        """
        if as_copy:
            return copy.deepcopy(self._surrogates)
        return self._surrogates

    @_invalidate_cache
    def remove_surrogate(self, name: str) -> Self:
        """Remove a surrogate from the model by its name.

        Examples
        --------
            >>> model.remove_surrogate("corr")

        Parameters
        ----------
        name
            The name of the surrogate to be removed.

        Returns
        -------
        Self
            The instance of the model with the surrogate removed.

        """
        self._remove_id(name=name)
        surrogate = self._surrogates.pop(name)
        for output in surrogate.outputs:
            self._remove_id(name=output)
        return self

    def get_surrogate_output_names(self, *, include_targeted: bool = True) -> list[str]:
        """Return every surrogate output name.

        Mirrors `KineticModelBuilder.get_surrogate_output_names` exactly,
        substituting "has a `targets` entry" for that method's "has a
        `stoichiometries` entry".

        Parameters
        ----------
        include_targeted
            Whether to also include outputs that additively feed a
            diff_eq's dx/dt (present in `surrogate.targets`), not just the
            plain-derived ones.

        """
        names = []
        if include_targeted:
            for surrogate in self._surrogates.values():
                names.extend(surrogate.outputs)
        else:
            for surrogate in self._surrogates.values():
                names.extend(o for o in surrogate.outputs if o not in surrogate.targets)
        return names

    def get_surrogate_target_output_names(self) -> list[str]:
        """Return every surrogate output name that additively feeds a diff_eq's dx/dt.

        Mirrors `KineticModelBuilder.get_surrogate_reaction_names`.
        """
        names = []
        for surrogate in self._surrogates.values():
            names.extend(surrogate.targets)
        return names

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
        for diff_eq in self._diff_eqs.values():
            if isinstance(init := diff_eq.initial_value, InitialAssignment):
                init.args = rename_args(init.args)
            diff_eq.args = rename_args(diff_eq.args)
        for parameter in self._parameters.values():
            if isinstance(value := parameter.value, InitialAssignment):
                value.args = rename_args(value.args)

        # Args of derived values and readouts
        for derived in self._derived.values():
            derived.args = rename_args(derived.args)
        for readout in self._readouts.values():
            readout.args = rename_args(readout.args)

        # Args and targets of surrogates — targets' *values* are diff_eq
        # names, renamed the same way an ordinary args list is; a targets
        # *key* is a surrogate output name, renamed separately by
        # `rename()` itself (alongside `surrogate.outputs`), not here.
        for surrogate in self._surrogates.values():
            surrogate.args = rename_args(surrogate.args)
            surrogate.targets = {
                output: rename_args(targets)
                for output, targets in surrogate.targets.items()
            }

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

    @_invalidate_cache
    def rename(self, old_name: str, new_name: str) -> Self:
        """Rename a model component and update all references to it.

        Renames any registered name - variable, parameter, derived, diff_eq,
        readout, surrogate, surrogate output or data set - and rewrites every
        reference to it in ``args`` lists and stoichiometries.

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
            self._parameters,
            self._derived,
            self._readouts,
            self._diff_eqs,
            self._surrogates,
            self._data,
        ]
        for container in containers:
            if old_name in container:
                container[new_name] = container.pop(old_name)
                break
        else:
            # Surrogate output: lives in a surrogate's `outputs` list (and,
            # if targeted, as a key in that surrogate's `targets` dict).
            for surrogate in self._surrogates.values():
                if old_name in surrogate.outputs:
                    surrogate.outputs = [
                        new_name if out == old_name else out
                        for out in surrogate.outputs
                    ]
                    if old_name in surrogate.targets:
                        surrogate.targets[new_name] = surrogate.targets.pop(old_name)
                    break

        self._rename_references(old_name, new_name)
        return self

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
        include_diff_eqs: bool,
        include_parameters: bool,
        include_derived_parameters: bool,
        include_derived_variables: bool,
        include_surrogate_variables: bool,
        include_surrogate_targets: bool,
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
        include_diff_eqs
            Include diff_eq names.
        include_surrogate_variables
            Include surrogate output names that are plain derived values
            (no `targets` entry).
        include_surrogate_targets
            Include surrogate output names that additively feed a diff_eq's
            dx/dt (present in `targets`).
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
        if include_diff_eqs:
            names.extend(self.get_variable_names())
        if include_parameters:
            names.extend(self.get_parameter_names())
        if include_derived_variables:
            names.extend(self.get_derived_variable_names())
        if include_derived_parameters:
            names.extend(self.get_derived_parameter_names())
        if include_surrogate_variables:
            names.extend(self.get_surrogate_output_names(include_targeted=False))
        if include_surrogate_targets:
            names.extend(self.get_surrogate_target_output_names())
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

        # Derived quantities and every surrogate's outputs are computed
        # together, in the same topological order `_create_cache` sorted
        # them in — a surrogate's own predict() may depend on an earlier
        # derived value or another surrogate's output, exactly like
        # KineticModelBuilder's merged `self._derived | self._reactions |
        # self._surrogates` dispatch (mxlpy.surrogates.abstract_ode's
        # module docstring).
        containers = self._derived | cache.hidden_nodes | self._surrogates
        for name in cache.dyn_order:
            containers[name].calculate_inpl(name, args)

        # Every diff_eq's rate law is evaluated from this frozen snapshot,
        # not the mutating `args` dict, and written elsewhere first —
        # never via calculate_inpl's in-place overwrite. A coupled system
        # (dy/dt depending on x's *concentration*) would otherwise read a
        # wrong value the moment x's own diff_eq ran first and overwrote
        # args["x"] with x's *derivative* instead: whichever diff_eq
        # happened to run later would silently receive the wrong input.
        # DiffEq.calculate() (unlike calculate_inpl) is the existing
        # non-mutating variant that makes this snapshot-then-merge
        # possible.
        snapshot = dict(args)
        for name in self._diff_eqs:
            args[name] = self._diff_eqs[name].calculate(snapshot)
        # Hidden states only change through their block's terms
        for name in cache.hidden_states:
            args[name] = 0.0

        # Every surrogate output already computed above (via the
        # `dyn_order` loop) that has a `targets` entry is summed into that
        # target diff_eq's now-computed dx/dt — coefficient always 1,
        # mirroring KineticModelBuilder's stoichiometric summation exactly,
        # just without a coefficient (there's no mass-balance concept for a
        # direct dx/dt term — see mxlpy.surrogates.abstract_ode's module
        # docstring). Summation is commutative, so unlike the old
        # mechanism-based composition this replaced, insertion order
        # across multiple outputs/surrogates targeting the same variable
        # no longer matters. An output with no `targets` entry contributes
        # nothing here — it already did its only job by being available in
        # `args` for anything that referenced it by name.
        # Surrogate targets are additive terms, applied before the explicit
        # terms. Each term acts on its target's derivative so far.
        for name, target, term in cache.term_plan:
            if term is None:
                args[target] += args[name]
                continue
            value = term.fn(*(snapshot[a] for a in term.args))
            contribution = term.mechanism.contribution(args[target], value)
            args[name] = snapshot[name] = contribution
            args[target] += contribution

        for k in self._data:
            args.pop(k)

        return cast(dict[str, float], args)

    def get_args(
        self,
        variables: dict[str, float] | None = None,
        time: float = 0.0,
        *,
        include_time: bool = True,
        include_diff_eqs: bool = True,
        include_parameters: bool = True,
        include_derived_parameters: bool = True,
        include_derived_variables: bool = True,
        include_surrogate_variables: bool = True,
        include_surrogate_targets: bool = True,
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
        include_diff_eqs
            Whether to include diff_eqs
        include_parameters
            Whether to include parameters
        include_derived_parameters
            Whether to include derived parameters
        include_derived_variables
            Whether to include derived variables
        include_surrogate_variables
            Whether to include surrogate output names that are plain
            derived values (no `targets` entry)
        include_surrogate_targets
            Whether to include surrogate output names that additively feed
            a diff_eq's dx/dt (present in `targets`)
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
                include_parameters=include_parameters,
                include_derived_parameters=include_derived_parameters,
                include_derived_variables=include_derived_variables,
                include_diff_eqs=include_diff_eqs,
                include_surrogate_variables=include_surrogate_variables,
                include_surrogate_targets=include_surrogate_targets,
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

        rows: list[dict[str, float]] = []
        for time, values in variables.iterrows():
            args: dict[str, float] = self._get_args(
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
        include_parameters: bool = True,
        include_derived_parameters: bool = True,
        include_derived_variables: bool = True,
        include_diff_eqs: bool = True,
        include_surrogate_variables: bool = True,
        include_surrogate_targets: bool = True,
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

        include_parameters
            Whether to include parameters
        include_derived_parameters
            Whether to include derived parameters
        include_derived_variables
            Whether to include derived variables
        include_diff_eqs
            Whether to include diff_eqs
        include_surrogate_variables
            Whether to include surrogate output names that are plain
            derived values (no `targets` entry)
        include_surrogate_targets
            Whether to include surrogate output names that additively feed
            a diff_eq's dx/dt (present in `targets`)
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
                include_parameters=include_parameters,
                include_derived_parameters=include_derived_parameters,
                include_derived_variables=include_derived_variables,
                include_diff_eqs=include_diff_eqs,
                include_surrogate_variables=include_surrogate_variables,
                include_surrogate_targets=include_surrogate_targets,
                include_readouts=include_readouts,
                include_terms=include_terms,
            ),
        ]

    ##########################################################################
    # Get rhs
    ##########################################################################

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
        if (cache := self._cache) is None:
            cache = self._create_cache()
        vars_d: dict[str, float] = dict(
            zip(
                cache.var_names,
                variables,
                strict=True,
            )
        )
        dependent: dict[str, float] = self._get_args(
            variables=vars_d,
            time=time,
            cache=cache,
        )

        return tuple(dependent[i] for i in cache.var_names)

    def _get_right_hand_side(
        self,
        *,
        args: dict[str, float],
        cache: ModelCache,
    ) -> pd.Series:
        return pd.Series(
            {i: args[i] for i in cache.var_names},
            dtype=float,
        )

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
        args = self._get_args(
            variables=self.get_initial_conditions() if variables is None else variables,
            time=time,
            cache=cache,
        )
        return self._get_right_hand_side(args=args, cache=cache)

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

        rows = []
        for _, variables in args.iterrows():
            rows.append(
                self._get_right_hand_side(
                    args=cast(dict, variables.to_dict()),
                    cache=cache,
                )
            )
        return pd.DataFrame(rows, index=args.index.to_numpy())
