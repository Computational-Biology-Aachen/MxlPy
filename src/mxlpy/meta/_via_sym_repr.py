# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Generate multi-language model code from a symbolic model representation."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, cast

import pandas as pd
import sympy
from wadler_lindig import pformat

from mxlpy import _topo
from mxlpy._terms import TermNode, lower_terms
from mxlpy.meta.codegen_latex import (
    _apply_corrections,
    _hidden_states_lhs_tex,
    _hidden_states_rhs_tex,
    _hidden_states_table_tex,
    _hidden_states_term_tex,
)
from mxlpy.meta.identifiers import canonical_identifier_map
from mxlpy.meta.source_tools import fn_to_sympy_expr, fn_to_sympy_exprs
from mxlpy.meta.sympy_tools import (
    list_of_symbols,
    sympy_to_inline_cxx,
    sympy_to_inline_jax,
    sympy_to_inline_js,
    sympy_to_inline_julia,
    sympy_to_inline_matlab,
    sympy_to_inline_mxlweb,
    sympy_to_inline_py,
    sympy_to_inline_rust,
    sympy_to_python_fn,
)
from mxlpy.surrogates import qss
from mxlpy.surrogates.abstract import AbstractSurrogate
from mxlpy.types import Derived, InitialAssignment
from mxlpy.units import Quantity, unit_to_json

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from mxlpy._hidden_states import HiddenStatesSummary
    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy._ode_builder import OdeModelBuilder
    from mxlpy._steady_state_builder import SteadyStateModelBuilder
    from mxlpy.types import (
        DiffEq,
        Event,
        Mechanism,
        Parameter,
        Reaction,
        Readout,
        Variable,
    )

_LOGGER = logging.getLogger(__name__)


__all__ = [
    "Codegen",
    "DiffLatexCodegen",
    "ExprTemplate",
    "FnDeclTemplate",
    "LatexCodegen",
    "ListTemplate",
    "NormalizedSymbolicModel",
    "ReducedSymbolicRepr",
    "ReturnTemplate",
    "SymbolicDerived",
    "SymbolicEvent",
    "SymbolicFn",
    "SymbolicParameter",
    "SymbolicReaction",
    "SymbolicReadout",
    "SymbolicRepr",
    "SymbolicSurrogate",
    "SymbolicVariable",
    "TupleTemplate",
    "VariableAssignmentTemplate",
    "VariableUnpackingTemplate",
    "generate_latex_diff",
    "generate_latex_document",
    "generate_model_code_cpp",
    "generate_model_code_jax",
    "generate_model_code_jl",
    "generate_model_code_latex",
    "generate_model_code_matlab",
    "generate_model_code_mxlweb",
    "generate_model_code_py",
    "generate_model_code_rs",
    "generate_model_code_ts",
    "join_except_empty",
    "model_to_symbolic_repr",
    "valid_identifier",
    "valid_tex_identifier",
]


def join_except_empty(els: Iterable[str]) -> str:
    return "\n".join(i for i in els if i)


class NormalizedSymbolicModel(NamedTuple):
    """Symbolic model normalized into flat assignment lists for code generation."""

    body: list[tuple[str, sympy.Expr]]
    extended: list[tuple[str, sympy.Expr]]
    stoich_terms: list[tuple[str, sympy.Expr]]
    diff_eqs: dict[str, sympy.Expr]
    inits: list[tuple[str, sympy.Expr]]
    free_pars: list[str]


@dataclass
class Codegen:
    """Generated code split into four sections ready for emission."""

    imports: str
    model: str
    derived: str
    fluxes: str
    nv: str
    inits: str

    def full(self) -> str:
        return "\n\n".join(
            i
            for i in (
                self.imports,
                self.model,
                self.derived,
                self.fluxes,
                self.nv,
                self.inits,
            )
            if len(i) > 0
        )


class FnDeclTemplate(Protocol):
    """Protocol for generating a language-specific function declaration string."""

    def __call__(
        self,
        name: str,
        args: list[tuple[str, str]],
        return_type: str,
    ) -> str:
        """Generate a function declaration line.

        Parameters
        ----------
        name
            Function name.
        args
            (parameter_name, type_string) pairs.
        return_type
            Return type as a Python-domain type string.

        Returns
        -------
        str
            Function declaration in the target language.

        """
        ...


class VariableUnpackingTemplate(Protocol):
    """Protocol for generating a statement that unpacks the variables array."""

    def __call__(self, variables: list[str], target: str) -> str:
        """Return a statement that destructures *variables* into named locals."""
        ...


class VariableAssignmentTemplate(Protocol):
    """Protocol for generating a single variable assignment statement."""

    def __call__(self, name: str, value: str) -> str:
        """Return an assignment statement ``name = value`` in the target language."""
        ...


class ExprTemplate(Protocol):
    """Protocol for converting a SymPy expression to an inline code string."""

    def __call__(self, expr: sympy.Expr) -> str:
        """Render *expr* as an inline expression in the target language."""
        ...


class ListTemplate(Protocol):
    """Protocol for rendering a list/array literal in the target language."""

    def __call__(self, elements: list[str]) -> str:
        """Return an array literal containing *elements*."""
        ...


class TupleTemplate(Protocol):
    """Protocol for rendering a tuple literal in the target language."""

    def __call__(self, elements: list[str]) -> str:
        """Return a tuple literal containing *elements*."""
        ...


class ReturnTemplate(Protocol):
    """Protocol for generating a return statement in the target language."""

    def __call__(self, variables: list[str]) -> str:
        """Return a return statement yielding *variables*."""
        ...


@dataclass(unsafe_hash=True)
class SymbolicFn:
    """Container for symbolic fn."""

    fn_name: str
    expr: sympy.Expr
    args: list[str]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass(unsafe_hash=True)
class SymbolicVariable:
    """Container for symbolic variable."""

    value: sympy.Float | SymbolicFn  # initial assignment
    unit: Quantity | None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass(unsafe_hash=True)
class SymbolicParameter:
    """Container for symbolic par."""

    value: sympy.Float | SymbolicFn  # initial assignment
    unit: Quantity | None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass(unsafe_hash=True)
class SymbolicReaction:
    """Container for symbolic rxn."""

    fn: SymbolicFn
    stoichiometry: dict[str, sympy.Float | SymbolicFn]
    unit: Quantity | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass(unsafe_hash=True)
class SymbolicDerived:
    """Container for symbolic derived quantities."""

    fn: SymbolicFn
    unit: Quantity | None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass(unsafe_hash=True)
class SymbolicSurrogate:
    """Container for symbolic rxn."""

    fns: list[SymbolicFn]
    outputs: list[str]
    stoichiometry: dict[str, dict[str, sympy.Float | SymbolicFn]]
    units: dict[str, Quantity] = field(default_factory=dict, hash=False)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass(unsafe_hash=True)
class SymbolicReadout:
    """Container for symbolic readout quantities."""

    fn: SymbolicFn
    unit: Quantity | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass
class SymbolicEvent:
    """Container for a symbolic event (see :class:`mxlpy.types.Event`).

    ``trigger`` is the continuous root function, ``condition`` the exact
    boolean form of the trigger. ``condition=None`` keeps
    :class:`~mxlpy.types.Event`'s default (``trigger > 0``, ``< 0`` for
    ``direction="falling"``).
    """

    trigger: SymbolicFn
    assignments: dict[str, SymbolicFn]
    condition: SymbolicFn | None = None
    direction: Literal["rising", "falling", "both"] = "both"
    once: bool = False
    delay: float | SymbolicFn = 0.0
    priority: float | SymbolicFn | None = None
    fire_at_initial_time: bool = False
    values_at: Literal["trigger", "execution"] = "trigger"
    persistent_trigger: bool = True

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


def _changed[T](mine: Mapping[str, T], other: Mapping[str, T]) -> dict[str, T]:
    """Entries of ``other`` missing from or different in ``mine``."""
    return {k: v2 for k, v2 in other.items() if (v1 := mine.get(k)) is None or v1 != v2}


@dataclass
class ReducedSymbolicRepr:
    """Container for symplifiedsymbolic model."""

    variables: dict[str, SymbolicVariable]
    parameters: dict[str, SymbolicParameter]
    derived: dict[str, SymbolicDerived | SymbolicReadout | SymbolicFn]
    reactions: dict[str, SymbolicReaction]
    diffeqs: dict[str, sympy.Expr]
    events: dict[str, SymbolicEvent] = field(default_factory=dict)

    def difference(self, other: ReducedSymbolicRepr) -> ReducedSymbolicRepr:
        return ReducedSymbolicRepr(
            variables={
                k: v2
                for k, v2 in other.variables.items()
                if (v1 := self.variables.get(k)) is None or v1 != v2
            },
            parameters={
                k: v2
                for k, v2 in other.parameters.items()
                if (v1 := self.parameters.get(k)) is None or v1 != v2
            },
            derived={
                k: v2
                for k, v2 in other.derived.items()
                if (v1 := self.derived.get(k)) is None or v1 != v2
            },
            reactions={
                k: v2
                for k, v2 in other.reactions.items()
                if (v1 := self.reactions.get(k)) is None or v1 != v2
            },
            diffeqs={
                k: v2
                for k, v2 in other.diffeqs.items()
                if (v1 := self.diffeqs.get(k)) is None or v1 != v2
            },
            events=_changed(self.events, other.events),
        )


@dataclass
class SymbolicRepr:
    """Container for symbolic model."""

    variables: dict[str, SymbolicVariable] = field(default_factory=dict)
    parameters: dict[str, SymbolicParameter] = field(default_factory=dict)
    derived: dict[str, SymbolicDerived] = field(default_factory=dict)
    readouts: dict[str, SymbolicReadout] = field(default_factory=dict)
    reactions: dict[str, SymbolicReaction] = field(default_factory=dict)
    surrogates: dict[str, SymbolicSurrogate] = field(default_factory=dict)
    # Term contributions, fanned out into the diff eqs like reaction rates
    terms: dict[str, SymbolicReaction] = field(default_factory=dict)
    events: dict[str, SymbolicEvent] = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def difference(self, other: SymbolicRepr) -> SymbolicRepr:
        return SymbolicRepr(
            variables={
                k: v2
                for k, v2 in other.variables.items()
                if (v1 := self.variables.get(k)) is None or v1 != v2
            },
            parameters={
                k: v2
                for k, v2 in other.parameters.items()
                if (v1 := self.parameters.get(k)) is None or v1 != v2
            },
            derived={
                k: v2
                for k, v2 in other.derived.items()
                if (v1 := self.derived.get(k)) is None or v1 != v2
            },
            readouts={
                k: v2
                for k, v2 in other.readouts.items()
                if (v1 := self.readouts.get(k)) is None or v1 != v2
            },
            reactions={
                k: v2
                for k, v2 in other.reactions.items()
                if (v1 := self.reactions.get(k)) is None or v1 != v2
            },
            surrogates={
                k: v2
                for k, v2 in other.surrogates.items()
                if (v1 := self.surrogates.get(k)) is None or v1 != v2
            },
            terms={
                k: v2
                for k, v2 in other.terms.items()
                if (v1 := self.terms.get(k)) is None or v1 != v2
            },
            events=_changed(self.events, other.events),
        )

    def all_reactions(
        self,
    ) -> tuple[
        dict[str, SymbolicReaction],
        dict[str, SymbolicDerived | SymbolicReadout | SymbolicFn],
    ]:
        """Reactions incl. surrogate fluxes, and derived incl. readouts and surrogate outputs."""
        all_derived: dict[str, SymbolicDerived | SymbolicReadout | SymbolicFn] = {
            **self.derived,
            **self.readouts,
        }
        all_reactions = dict(self.reactions)

        for srg in self.surrogates.values():
            for fn, out in zip(srg.fns, srg.outputs, strict=True):
                if out in srg.stoichiometry:
                    all_reactions[out] = SymbolicReaction(
                        fn=fn,
                        stoichiometry=srg.stoichiometry[out],
                        unit=srg.units.get(out),
                    )
                else:
                    all_derived[out] = fn
        return all_reactions, all_derived

    def fan_out(self, fluxes: Mapping[str, SymbolicReaction]) -> dict[str, sympy.Expr]:
        """Sum of `fluxes` times their stoichiometry, by variable."""
        diffeqs: dict[str, sympy.Expr] = {i: sympy.Integer(0) for i in self.variables}
        for rate, rxn in fluxes.items():
            for cpd, factor in rxn.stoichiometry.items():
                if isinstance(factor, SymbolicFn):
                    diffeqs[cpd] += sympy.Symbol(rate) * factor.expr  # pyright: ignore[reportOperatorIssue]
                else:
                    diffeqs[cpd] += sympy.Symbol(rate) * factor  # pyright: ignore[reportOperatorIssue]
        return diffeqs

    def reduce(self) -> ReducedSymbolicRepr:
        all_reactions, all_derived = self.all_reactions()

        # Term contributions are computed quantities, not reactions, but fan
        # out into the diff eqs like reaction rates
        for k, term in self.terms.items():
            all_derived[k] = term.fn

        diffeqs = self.fan_out(all_reactions | self.terms)

        return ReducedSymbolicRepr(
            variables=self.variables,
            parameters=self.parameters,
            derived=all_derived,
            reactions={k: v.fn for k, v in all_reactions.items()},
            diffeqs=diffeqs,
            events=self.events,
        )

    def generate_mxlpy(self) -> str:
        """Transform the model into Python functions, inlining all function calls.

        Parameters
        ----------
        model
            Model to generate code for.
        free_parameters
            Parameter names to expose as extra function arguments rather than
            inlining their values.
        derived_to_calculate
            Subset of derived component names to emit in the ``derived`` function.
            All transitive dependencies are included automatically. ``None`` emits
            everything.
        custom_fns
            Custom sympy expressions to substitute for named model functions.
        typed
            When ``True`` add ``float`` type annotations to local assignments.

        Returns
        -------
        Codegen
            Generated Python source split into imports, model, derived, and inits.

        """
        fns: dict[str, SymbolicFn] = {}
        surr_fns: dict[str, tuple[list[str], list[SymbolicFn]]] = {}

        def _codegen_variable(k: str, el: SymbolicVariable) -> str:
            val = el.value
            if isinstance(val, SymbolicFn):
                # Guard against SBML going full-retard mode
                fn_name = val.fn_name
                if fn_name == k:
                    fn_name = f"init_{k}"
                fns[fn_name] = val
                return (
                    "        .add_variable(\n"
                    f"            {k!r},\n"
                    f"            initial_value=InitialAssignment(fn={fn_name}, args={val.args!r}),\n"
                    "        )"
                )
            return (
                f"        .add_variable({k!r}, initial_value={sympy_to_inline_py(val)})"
            )

        def _codegen_parameter(k: str, el: SymbolicParameter) -> str:
            val = el.value
            if isinstance(val, SymbolicFn):
                fns[val.fn_name] = val
                return (
                    "        .add_parameter(\n"
                    f"            {k!r},\n"
                    f"            value=InitialAssignment(fn={val.fn_name}, args={val.args!r}),\n"
                    "        )"
                )
            return f"        .add_parameter({k!r}, value={sympy_to_inline_py(val)})"

        def _codegen_derived(k: str, el: SymbolicFn) -> str:
            fns[el.fn_name] = el
            return (
                "        .add_derived(\n"
                f"            {k!r},\n"
                f"            fn={el.fn_name},\n"
                f"            args={el.args!r},\n"
                "        )"
            )

        def _codegen_readout(k: str, el: SymbolicFn) -> str:
            fns[el.fn_name] = el
            return (
                "        .add_readout(\n"
                f"            {k!r},\n"
                f"            fn={el.fn_name},\n"
                f"            args={el.args!r},\n"
                "        )"
            )

        def _codegen_reaction(rxn_name: str, el: SymbolicReaction) -> str:
            fns[el.fn.fn_name] = el.fn
            stoichiometry: list[str] = []
            for var, stoich in el.stoichiometry.items():
                if isinstance(stoich, SymbolicFn):
                    stoich_fn_name = stoich.fn_name
                    # Guard against SBML going full-retard mode
                    if stoich_fn_name == var:
                        stoich_fn_name = f"{rxn_name}_stoich_{var}"
                    fns[stoich_fn_name] = stoich
                    stoichiometry.append(
                        f'"{var}": Derived(fn={stoich_fn_name}, args={stoich.args!r})'
                    )
                else:
                    stoichiometry.append(f'"{var}": {float(stoich)!r}')
            return (
                "        .add_reaction(\n"
                f"            {rxn_name!r},\n"
                f"            fn={el.fn.fn_name},\n"
                f"            args={el.fn.args!r},\n"
                f"            stoichiometry={{{', '.join(stoichiometry)}}},\n"
                "        )"
            )

        def _codegen_surrogate(k: str, el: SymbolicSurrogate) -> str:
            fn_name = f"{k}_model"
            surr_fns[fn_name] = (el.outputs, el.fns)
            args = el.fns[0].args if el.fns else []
            stoichiometries: list[str] = []
            for rxn_name, rxn_stoich in el.stoichiometry.items():
                rxn_parts: list[str] = []
                for var, stoich in rxn_stoich.items():
                    if isinstance(stoich, SymbolicFn):
                        stoich_fn_name = stoich.fn_name
                        # Guard against SBML going full-retard mode
                        if stoich_fn_name == var:
                            stoich_fn_name = f"{rxn_name}_stoich_{var}"
                        fns[stoich_fn_name] = stoich
                        rxn_parts.append(
                            f'"{var}": Derived(fn={stoich_fn_name}, args={stoich.args!r})'
                        )
                    else:
                        rxn_parts.append(f'"{var}": {float(stoich)!r}')
                stoichiometries.append(f'"{rxn_name}": {{{", ".join(rxn_parts)}}}')
            return (
                "        .add_surrogate(\n"
                f"            {k!r},\n"
                "            qss.Surrogate(\n"
                f"                model={fn_name},\n"
                f"                args={args!r},\n"
                f"                outputs={el.outputs!r},\n"
                f"                stoichiometries={{{', '.join(stoichiometries)}}},\n"
                "            ),\n"
                "        )"
            )

        def _codegen_fn(fn_name: str, el: SymbolicFn) -> str:
            fns[fn_name] = el
            return f"Derived(fn={fn_name}, args={el.args!r})"

        def _codegen_number_or_fn(fn_name: str, el: float | SymbolicFn) -> str:
            if isinstance(el, SymbolicFn):
                return _codegen_fn(fn_name, el)
            return repr(float(el))

        def _codegen_event(k: str, el: SymbolicEvent) -> str:
            trigger_name = f"{k}_trigger"
            fns[trigger_name] = el.trigger
            assignments = ", ".join(
                f"{target!r}: {_codegen_fn(f'{k}_assign_{target}', fn)}"
                for target, fn in el.assignments.items()
            )
            lines = [
                "        .add_event(",
                f"            {k!r},",
                f"            {trigger_name},",
                f"            trigger_args={el.trigger.args!r},",
                f"            assignments={{{assignments}}},",
                f"            direction={el.direction!r},",
            ]
            if el.condition is not None:
                lines.append(
                    f"            condition={_codegen_fn(f'{k}_condition', el.condition)},"
                )
            if el.once:
                lines.append("            once=True,")
            if not (isinstance(el.delay, float) and el.delay == 0.0):
                lines.append(
                    f"            delay={_codegen_number_or_fn(f'{k}_delay', el.delay)},"
                )
            if el.priority is not None:
                lines.append(
                    f"            priority={_codegen_number_or_fn(f'{k}_priority', el.priority)},"
                )
            if el.fire_at_initial_time:
                lines.append("            fire_at_initial_time=True,")
            if el.values_at != "trigger":
                lines.append(f"            values_at={el.values_at!r},")
            if not el.persistent_trigger:
                lines.append("            persistent_trigger=False,")
            lines.append("        )")
            return "\n".join(lines)

        variables = [_codegen_variable(k, v) for k, v in self.variables.items()]
        parameters = [_codegen_parameter(k, v) for k, v in self.parameters.items()]
        derived = [_codegen_derived(k, v) for k, v in self.derived.items()]
        readouts = [_codegen_readout(k, v) for k, v in self.readouts.items()]
        reactions = [_codegen_reaction(k, v) for k, v in self.reactions.items()]
        surrogates = [_codegen_surrogate(k, v) for k, v in self.surrogates.items()]
        events = [_codegen_event(k, v) for k, v in self.events.items()]

        def _gen_surr_fn(
            fn_name: str, outputs_and_fns: tuple[list[str], list[SymbolicFn]]
        ) -> str:
            outputs, sfs = outputs_and_fns
            args = sfs[0].args if sfs else []
            args_str = ", ".join(f"{a}: float" for a in args)
            body = "\n".join(
                f"    {out} = {sympy_to_inline_py(sf.expr)}"
                for out, sf in zip(outputs, sfs, strict=True)
            )
            ret = ", ".join(outputs)
            return (
                f"def {fn_name}({args_str}) -> tuple[float, ...]:\n"
                f"{body}\n"
                f"    return {ret}"
            )

        fn_defs = [
            *(
                sympy_to_python_fn(fn_name=k, args=v.args, expr=v.expr)
                for k, v in fns.items()
            ),
            *(_gen_surr_fn(n, v) for n, v in surr_fns.items()),
        ]
        fn_block = "\n\n".join(fn_defs)

        builder_lines = (
            variables
            + parameters
            + derived
            + reactions
            + surrogates
            + readouts
            + events
        )

        imports = [
            "import math",
            "import scipy",
            "from mxlpy import Derived, InitialAssignment, Model",
            *(["from mxlpy.surrogates import qss"] if surrogates else []),
        ]

        return join_except_empty(
            [
                *imports,
                "",
                fn_block,
                "",
                "def create_model() -> Model:",
                "    return (",
                "        Model()",
                "\n".join(builder_lines),
                "    )",
            ]
        )


###############################################################################
# Building symbolic repr
###############################################################################


def _fn_to_symbolic_repr(
    k: str,
    fn: Callable,
    model_args: list[str],
    *,
    only_warn: bool,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> SymbolicFn:
    fn_name = fn.__name__
    args = cast(list, list_of_symbols(model_args))
    if (expr := custom_fns.get(k)) is not None:
        if isinstance(expr, list):
            msg = f"Expected a single expr for '{k}' but got multiple"
            if only_warn:
                expr = sympy.Float("nan")
                _LOGGER.warning(msg)
            else:
                raise ValueError(msg)

        return SymbolicFn(fn_name=fn_name, expr=expr, args=model_args)

    if (expr := fn_to_sympy_expr(fn, origin=k, model_args=args)) is None:
        msg = f"Unable to parse fn for '{k}'"
        if only_warn:
            expr = sympy.Float("nan")
            _LOGGER.warning(msg)
        else:
            raise ValueError(msg)
    return SymbolicFn(fn_name=fn_name, expr=expr, args=model_args)


def _fns_to_symbolic_reprs(
    k: str,
    fn: Callable,
    model_args: list[str],
    outputs: list[str],
    *,
    only_warn: bool,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> list[SymbolicFn]:
    fn_name = fn.__name__
    args = cast(list, list_of_symbols(model_args))
    if (exprs := custom_fns.get(k)) is not None:
        if not isinstance(exprs, list):
            msg = f"Expected multiple exprs for '{k}' but got a single expr"
            if only_warn:
                exprs = [sympy.Float("nan") for i in outputs]
                _LOGGER.warning(msg)
            else:
                raise ValueError(msg)

        return [
            SymbolicFn(fn_name=f"{fn_name}_{i}", expr=expr, args=model_args)
            for i, expr in zip(outputs, exprs, strict=True)
        ]

    if (exprs := fn_to_sympy_exprs(fn, origin=k, model_args=args)) is None:
        msg = f"Unable to parse fns for '{k}'"
        if only_warn:
            exprs = [sympy.Float("nan") for _ in outputs]
            _LOGGER.warning(msg)
        else:
            raise ValueError(msg)

    return [
        SymbolicFn(fn_name=f"{fn_name}_{i}", expr=expr, args=model_args)
        for i, expr in zip(outputs, exprs, strict=True)
    ]


def _term_nodes(model: KineticModelBuilder | OdeModelBuilder) -> dict[str, TermNode]:
    """Contribution nodes of a model's terms, see `mxlpy._terms`.

    The base of an `OdeModelBuilder` term is its variable's diff eq rate,
    under the name `_ode_diff_eq_rate_name` gives it here.
    """
    from mxlpy._kinetic_builder import KineticModelBuilder

    if isinstance(model, KineticModelBuilder):
        return model._term_nodes()  # noqa: SLF001
    fluxes: dict[str, Mapping[str, float | Derived]] = {
        _ode_diff_eq_rate_name(k): {k: 1.0}
        for k in model.get_raw_diff_eqs(as_copy=False)
    }
    return lower_terms(model._all_terms(), fluxes, set())  # noqa: SLF001


def _coefficient_expr(
    origin: str,
    coef: float | Derived,
    *,
    only_warn: bool,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> sympy.Float | SymbolicFn:
    if isinstance(coef, Derived):
        return _fn_to_symbolic_repr(
            origin, coef.fn, coef.args, only_warn=only_warn, custom_fns=custom_fns
        )
    return sympy.Float(coef)


def _terms_to_symbolic_repr(
    nodes: Mapping[str, TermNode],
    *,
    only_warn: bool,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> dict[str, SymbolicReaction]:
    """Term contributions as reaction-shaped nodes fanning out into the diff eqs."""
    out: dict[str, SymbolicReaction] = {}
    for k, node in nodes.items():
        term, mechanism = node.term, node.term.mechanism
        value = _fn_to_symbolic_repr(
            k, term.fn, term.args, only_warn=only_warn, custom_fns=custom_fns
        ).expr
        base: sympy.Expr = sympy.Integer(0)
        if mechanism.needs_base:
            for name, coef in node.base:
                c = _coefficient_expr(
                    f"{k}_{name}", coef, only_warn=only_warn, custom_fns=custom_fns
                )
                base += sympy.Symbol(name) * (
                    c.expr if isinstance(c, SymbolicFn) else c
                )  # pyright: ignore[reportOperatorIssue]
        if mechanism.name == "additive":
            expr = value
        elif mechanism.name == "relative":
            expr = base * value
        else:
            combined = fn_to_sympy_expr(
                mechanism.fn, origin=f"{k} mechanism", model_args=[base, value]
            )
            if combined is None:
                msg = f"Unable to parse the mechanism of term '{k}'"
                if not only_warn:
                    raise ValueError(msg)
                _LOGGER.warning(msg)
                combined = sympy.Float("nan")
            expr = combined - base
        out[k] = SymbolicReaction(
            fn=SymbolicFn(
                fn_name=k,
                expr=cast(sympy.Expr, expr),
                args=sorted(
                    s.name for s in expr.free_symbols if isinstance(s, sympy.Symbol)
                ),
            ),
            stoichiometry={
                cpd: _coefficient_expr(
                    f"{k}_{cpd}", coef, only_warn=only_warn, custom_fns=custom_fns
                )
                for cpd, coef in node.fan_out.items()
            },
            # The contribution has the term's unit only for additive terms
            unit=cast(Quantity, term.unit) if mechanism.name == "additive" else None,
        )
    return out


def _add_hidden_states(
    sym: SymbolicRepr,
    model: KineticModelBuilder | OdeModelBuilder,
    *,
    only_warn: bool,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> None:
    """States, weights and internal nodes of the hidden-state blocks.

    Weights are parameters of the symbolic representation, so compiled code,
    sensitivities and adjoints treat them like parameters.
    """
    for k, value in model._hidden_state_initial_values().items():  # noqa: SLF001
        sym.variables[k] = SymbolicVariable(value=sympy.Float(value), unit=None)
    for k, ia in model._hidden_state_initial_assignments().items():  # noqa: SLF001
        sym.variables[k] = SymbolicVariable(
            value=_fn_to_symbolic_repr(
                k, ia.fn, ia.args, only_warn=only_warn, custom_fns=custom_fns
            ),
            unit=None,
        )
    for k, value in model.get_weight_values().items():
        sym.parameters[k] = SymbolicParameter(value=sympy.Float(value), unit=None)
    for k, node in model._hidden_state_nodes().items():  # noqa: SLF001
        sym.derived[k] = SymbolicDerived(
            fn=_fn_to_symbolic_repr(
                k, node.fn, node.args, only_warn=only_warn, custom_fns=custom_fns
            ),
            unit=None,
        )


def _ss_builder_to_symbolic_repr(
    model: SteadyStateModelBuilder,
    *,
    only_warn: bool = False,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> SymbolicRepr:
    sym = SymbolicRepr()

    for k, parameter in model.get_raw_parameters().items():
        sym.parameters[k] = SymbolicParameter(
            value=_fn_to_symbolic_repr(
                k,
                val.fn,
                val.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            )
            if isinstance(val := parameter.value, InitialAssignment)
            else sympy.Float(val),
            unit=cast(Quantity, parameter.unit),
        )

    for k, der in model.get_raw_derived().items():
        sym.derived[k] = SymbolicDerived(
            fn=_fn_to_symbolic_repr(
                k,
                der.fn,
                der.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            unit=cast(Quantity, der.unit),
        )

    return sym


def _ode_diff_eq_rate_name(variable: str) -> str:
    """Internal-only key for an `OdeModelBuilder` diff_eq's rate, distinct from its own variable name.

    `OdeModelBuilder.get_raw_diff_eqs()` keys a diff_eq by the variable it
    corrects -- unlike `KineticModelBuilder`, where a reaction's name is
    always distinct from any compound name it touches. Reusing the
    variable's own name for its "reaction" entry in the shared
    reaction/dependency machinery below (`_ode_builder_to_symbolic_repr`,
    `_get_order`, `_get_dependencies_and_leaves`, `_generate_model_code`'s
    `name_map`) would make that machinery treat the (already directly
    available) state variable and its (not-yet-computed) rate as the same
    name -- `_get_dependencies_and_leaves` then sees the name already
    satisfied as a leaf and never schedules the rate expression's own
    computation, so the generated diff_eq silently ends up referencing the
    raw state instead of the real computed rate (e.g. `dv/dt = 1.0*v`
    instead of `dv/dt = 1.0*(k*v)`). This prefix keeps the two identities
    apart, exactly like `KineticModelBuilder.buildMxlpy()`'s own
    `_rate_`/`_init_`/`_derived_` internal Python-identifier convention.
    """
    return f"_dxdt_{variable}"


def _ode_builder_to_symbolic_repr(
    model: OdeModelBuilder,
    *,
    only_warn: bool = False,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> SymbolicRepr:
    sym = SymbolicRepr()

    for k, diff_eq in model.get_raw_diff_eqs().items():
        sym.variables[k] = SymbolicVariable(
            value=_fn_to_symbolic_repr(
                k,
                val.fn,
                val.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            )
            if isinstance(val := diff_eq.initial_value, InitialAssignment)
            else sympy.Float(val),
            unit=cast(Quantity, diff_eq.unit),
        )
        sym.reactions[_ode_diff_eq_rate_name(k)] = SymbolicReaction(
            fn=_fn_to_symbolic_repr(
                k,
                diff_eq.fn,
                diff_eq.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            stoichiometry={k: sympy.Float(1.0)},
            unit=None,
        )

    for k, parameter in model.get_raw_parameters().items():
        sym.parameters[k] = SymbolicParameter(
            value=_fn_to_symbolic_repr(
                k,
                val.fn,
                val.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            )
            if isinstance(val := parameter.value, InitialAssignment)
            else sympy.Float(val),
            unit=cast(Quantity, parameter.unit),
        )

    for k, der in model.get_raw_derived().items():
        sym.derived[k] = SymbolicDerived(
            fn=_fn_to_symbolic_repr(
                k,
                der.fn,
                der.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            unit=cast(Quantity, der.unit),
        )

    for k, rdo in model.get_raw_readouts().items():
        sym.readouts[k] = SymbolicReadout(
            fn=_fn_to_symbolic_repr(
                k,
                rdo.fn,
                rdo.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            unit=cast(Quantity, rdo.unit),
        )
    _add_hidden_states(sym, model, only_warn=only_warn, custom_fns=custom_fns)

    sym.terms = _terms_to_symbolic_repr(
        _term_nodes(model), only_warn=only_warn, custom_fns=custom_fns
    )

    if raw_surrogates := model.get_raw_surrogates():
        # Ode surrogates (mxlpy.surrogates.abstract_ode) have no
        # symbolic-repr conversion yet — unlike the kinetic path's
        # closed-form qss.Surrogate special case below, there is no
        # supported case here at all, so any attached surrogate always
        # triggers this. Silently dropping its contribution instead would
        # make the returned SymbolicRepr describe different dynamics than
        # the actual model computes.
        msg = f"Symbolic representation of ode surrogates is not supported yet: {sorted(raw_surrogates)}."
        if only_warn:
            _LOGGER.warning(msg)
        else:
            raise ValueError(msg)

    return sym


def _kinetic_builder_to_symbolic_repr(
    model: KineticModelBuilder,
    *,
    only_warn: bool = False,
    events: bool = True,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> SymbolicRepr:
    sym = SymbolicRepr()

    for k, variable in model.get_raw_variables().items():
        sym.variables[k] = SymbolicVariable(
            value=_fn_to_symbolic_repr(
                k,
                val.fn,
                val.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            )
            if isinstance(val := variable.initial_value, InitialAssignment)
            else sympy.Float(val),
            unit=cast(Quantity, variable.unit),
        )

    for k, parameter in model.get_raw_parameters().items():
        sym.parameters[k] = SymbolicParameter(
            value=_fn_to_symbolic_repr(
                k,
                val.fn,
                val.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            )
            if isinstance(val := parameter.value, InitialAssignment)
            else sympy.Float(val),
            unit=cast(Quantity, parameter.unit),
        )

    for k, der in model.get_raw_derived().items():
        sym.derived[k] = SymbolicDerived(
            fn=_fn_to_symbolic_repr(
                k,
                der.fn,
                der.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            unit=cast(Quantity, der.unit),
        )
    _add_hidden_states(sym, model, only_warn=only_warn, custom_fns=custom_fns)

    for k, rxn in model.get_raw_reactions().items():
        sym.reactions[k] = SymbolicReaction(
            fn=_fn_to_symbolic_repr(
                k,
                rxn.fn,
                rxn.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            stoichiometry={
                k: _fn_to_symbolic_repr(
                    k,
                    v.fn,
                    v.args,
                    only_warn=only_warn,
                    custom_fns=custom_fns,
                )
                if isinstance(v, Derived)
                else sympy.Float(v)
                for k, v in rxn.stoichiometry.items()
            },
            unit=cast(Quantity, rxn.unit),
        )

    for k, srg in model.get_raw_surrogates().items():
        if isinstance(srg, qss.Surrogate):
            fns = _fns_to_symbolic_reprs(
                k,
                srg.model,
                srg.args,
                srg.outputs,
                only_warn=only_warn,
                custom_fns=custom_fns,
            )

            sym.surrogates[k] = SymbolicSurrogate(
                fns=fns,
                outputs=srg.outputs,
                stoichiometry={
                    out: {
                        k: _fn_to_symbolic_repr(
                            k,
                            v.fn,
                            v.args,
                            only_warn=only_warn,
                            custom_fns=custom_fns,
                        )
                        if isinstance(v, Derived)
                        else sympy.Float(v)
                        for k, v in stoich.items()
                    }
                    for out, stoich in srg.stoichiometries.items()
                },
                units=cast(dict[str, Quantity], dict(srg.units)),
            )
        else:
            msg = f"Unsupported surrogate type {type(srg)}."
            if only_warn:
                _LOGGER.warning(msg)
            else:
                raise ValueError(msg)

    for k, rdo in model.get_raw_readouts().items():
        sym.readouts[k] = SymbolicReadout(
            fn=_fn_to_symbolic_repr(
                k,
                rdo.fn,
                rdo.args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            unit=cast(Quantity, rdo.unit),
        )

    sym.terms = _terms_to_symbolic_repr(
        _term_nodes(model), only_warn=only_warn, custom_fns=custom_fns
    )
    if events:
        sym.events = _events_to_symbolic_repr(
            model, only_warn=only_warn, custom_fns=custom_fns
        )
    return sym


def _event_part_keys(name: str, event: Event) -> list[str]:
    """Keys of an event's parts in ``custom_fns`` / ``generate_mxlpy``'s fns."""
    keys = [f"{name}_trigger"]
    if event.condition is not None:
        keys.append(f"{name}_condition")
    keys.extend(f"{name}_assign_{target}" for target in event.assignments)
    if isinstance(event.delay, Derived):
        keys.append(f"{name}_delay")
    if isinstance(event.priority, Derived):
        keys.append(f"{name}_priority")
    return keys


def _check_event_name_collisions(
    model: KineticModelBuilder, events: dict[str, Event]
) -> None:
    """Raise if an event-part key equals a model name (they share one namespace)."""
    model_names = model.ids
    for name, event in events.items():
        for key in _event_part_keys(name, event):
            if key in model_names:
                msg = (
                    f"Event {name!r} part key {key!r} collides with the model "
                    f"name {key!r}; rename one of them"
                )
                raise ValueError(msg)


def _events_to_symbolic_repr(
    model: KineticModelBuilder,
    *,
    only_warn: bool,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> dict[str, SymbolicEvent]:
    if not (events := model.get_raw_events(as_copy=False)):
        return {}
    _check_event_name_collisions(model, events)

    def _derived(key: str, der: Derived) -> SymbolicFn:
        return _fn_to_symbolic_repr(
            key, der.fn, der.args, only_warn=only_warn, custom_fns=custom_fns
        )

    def _number_or_fn(key: str, el: float | Derived) -> float | SymbolicFn:
        return _derived(key, el) if isinstance(el, Derived) else float(el)

    return {
        name: SymbolicEvent(
            trigger=_fn_to_symbolic_repr(
                f"{name}_trigger",
                ev.trigger_fn,
                ev.trigger_args,
                only_warn=only_warn,
                custom_fns=custom_fns,
            ),
            assignments={
                target: _derived(f"{name}_assign_{target}", der)
                for target, der in ev.assignments.items()
            },
            condition=None
            if ev.condition is None
            else _derived(f"{name}_condition", ev.condition),
            direction=ev.direction,
            once=ev.once,
            delay=_number_or_fn(f"{name}_delay", ev.delay),
            priority=None
            if ev.priority is None
            else _number_or_fn(f"{name}_priority", ev.priority),
            fire_at_initial_time=ev.fire_at_initial_time,
            values_at=ev.values_at,
            persistent_trigger=ev.persistent_trigger,
        )
        for name, ev in events.items()
    }


def model_to_symbolic_repr(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
    *,
    only_warn: bool = False,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
    events: bool = True,
) -> SymbolicRepr:
    """Convert a model builder into its symbolic representation.

    ``events=False`` skips the (kinetic builder's) events, for callers that
    only use the right-hand side; an unparsable event function then can't
    raise.
    """
    # We need the local imports here to avoid a Model -> meta -> Model import loop
    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy._ode_builder import OdeModelBuilder
    from mxlpy._steady_state_builder import SteadyStateModelBuilder

    if isinstance(model, KineticModelBuilder):
        return _kinetic_builder_to_symbolic_repr(
            model, only_warn=only_warn, custom_fns=custom_fns, events=events
        )
    if isinstance(model, OdeModelBuilder):
        return _ode_builder_to_symbolic_repr(
            model, only_warn=only_warn, custom_fns=custom_fns
        )
    if isinstance(model, SteadyStateModelBuilder):
        return _ss_builder_to_symbolic_repr(
            model, only_warn=only_warn, custom_fns=custom_fns
        )

    msg = f"Unknown model type {type(model)}"
    raise ValueError(msg)


###############################################################################
# General utils
###############################################################################


def valid_tex_identifier(k: str) -> str:
    return k.replace("_", r"\_")


def valid_identifier(name: str) -> str:
    """Convert an arbitrary string to a valid identifier.

    Uses C99 identifier rules ([a-zA-Z_][a-zA-Z0-9_]*), which are the
    strictest common denominator across all supported target languages
    (C, C++, Rust, TypeScript, Julia, MATLAB/Octave, Python).

    Parameters
    ----------
    name
        Original component name from the model

    Returns
    -------
    str
        Sanitized identifier safe for use in all target languages

    """
    sanitized = (
        name.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
        .replace(".", "")
        .replace(",", "")
        .replace(":", "")
        .replace(";", "")
        .replace('"', "")
        .replace("'", "")
        .replace("^", "")
        .replace("|", "")
        .replace("=", "_eq_")
        .replace(">", "_lg_")
        .replace("<", "_sm_")
        .replace("+", "_plus_")
        .replace("-", "_minus_")
        .replace("*", "_star_")
        .replace("/", "_div_")
    )
    sanitized = re.sub(r"[^a-zA-Z0-9_]", "_", sanitized)
    sanitized = re.sub(r"_+", "_", sanitized)
    sanitized = sanitized.rstrip("_")
    if sanitized and sanitized[0].isdigit():
        sanitized = "_" + sanitized
    return sanitized or "_"


def _get_dependencies_and_leaves(
    model: KineticModelBuilder | OdeModelBuilder, requested: set[str]
) -> set[str]:
    """Return all names reachable from *requested* via the model's dependency graph.

    `OdeModelBuilder` has no `get_raw_variables`/`get_raw_reactions` split —
    `get_raw_diff_eqs()` (keyed by variable name, `DiffEq.initial_value`/
    `.args` shaped like `Variable`/`Reaction` each) covers both roles.
    `dynamics`' keys are renamed via `_ode_diff_eq_rate_name` to avoid
    colliding with `variables`' own keys — see that function's doc comment.
    """
    from mxlpy._kinetic_builder import KineticModelBuilder

    variables: dict[str, object]
    dynamics: dict[str, object]
    if isinstance(model, KineticModelBuilder):
        variables = model.get_raw_variables(as_copy=False)
        dynamics = model.get_raw_reactions(as_copy=False)
    else:
        variables = model.get_raw_diff_eqs(as_copy=False)
        dynamics = {_ode_diff_eq_rate_name(k): v for k, v in variables.items()}

    leaves = (
        {
            k
            for k, v in variables.items()
            if not isinstance(v.initial_value, InitialAssignment)
        }
        | {
            k
            for k, v in model.get_raw_parameters(as_copy=False).items()
            if not isinstance(v.value, InitialAssignment)
        }
        | set(getattr(model, "get_raw_data", dict)())
        | {"time"}
        | set(model._hidden_state_initial_values())  # noqa: SLF001
        | set(model.get_weight_names())
    )
    dependees = (
        {
            k: set(ia.args)
            for k, v in variables.items()
            if isinstance(ia := v.initial_value, InitialAssignment)
        }
        | {
            k: set(ia.args)
            for k, v in model.get_raw_parameters(as_copy=False).items()
            if isinstance(ia := v.value, InitialAssignment)
        }
        | {k: set(v.args) for k, v in model.get_raw_derived(as_copy=False).items()}
        | {k: set(v.args) for k, v in dynamics.items()}
        | {k: set(v.args) for k, v in model.get_raw_readouts(as_copy=False).items()}
    )
    for v in model.get_raw_surrogates(as_copy=False).values():
        args = set(v.args)
        dependees.update(dict.fromkeys(v.outputs, args))
    dependees.update({k: set(v.args) for k, v in _term_nodes(model).items()})
    dependees.update(
        {k: set(v.args) for k, v in model._hidden_state_nodes().items()}  # noqa: SLF001
    )
    dependees.update(
        {
            k: set(v.args)
            for k, v in model._hidden_state_initial_assignments().items()  # noqa: SLF001
        }
    )

    return _topo.get_all_dependencies_of(requested, leaves, dependees)


def _get_order(self: KineticModelBuilder | OdeModelBuilder) -> list[str]:
    """Return topological sort order of all model components.

    `OdeModelBuilder` has no `_variables`/`_reactions` split — a variable and
    its dynamics are one `_diff_eqs` entry (`DiffEq`, with the same
    `initial_value`/`args` shape `Variable`/reaction each split across two
    dicts for `KineticModelBuilder`) — so both the initial-value extraction
    and the dynamics half of `to_sort` branch on which dict holds them.
    `dynamics`' keys are renamed via `_ode_diff_eq_rate_name` (not the raw
    `_diff_eqs` keys) to avoid colliding with `variable_source`'s own keys —
    see that function's doc comment for why the collision is a real bug, not
    just a cosmetic one.
    """
    from mxlpy._kinetic_builder import KineticModelBuilder

    is_kinetic = isinstance(self, KineticModelBuilder)
    variable_source = self._variables if is_kinetic else self._diff_eqs
    dynamics = (
        self._reactions
        if is_kinetic
        else {_ode_diff_eq_rate_name(k): v for k, v in self._diff_eqs.items()}
    )

    base_parameter_values: dict[str, float] = {
        k: val
        for k, v in self._parameters.items()
        if not isinstance(val := v.value, InitialAssignment)
    }
    base_variable_values: dict[str, float] = {
        k: init
        for k, v in variable_source.items()
        if not isinstance(init := v.initial_value, InitialAssignment)
    }
    initial_assignments: dict[str, InitialAssignment] = {
        k: init
        for k, v in variable_source.items()
        if isinstance(init := v.initial_value, InitialAssignment)
    } | {
        k: init
        for k, v in self._parameters.items()
        if isinstance(init := v.value, InitialAssignment)
    }

    # Sort derived & reactions/diff_eqs
    available = (
        set(base_parameter_values)
        | set(base_variable_values)
        | set(self._data)
        | {"time"}
        | set(self._hidden_state_initial_values())
        | set(self.get_weight_names())
    )

    to_sort = (
        initial_assignments  # wrap this line
        | self._derived
        | dynamics
        | self._surrogates
        | self._readouts
        | _term_nodes(self)
        | self._hidden_state_nodes()
        | self._hidden_state_initial_assignments()
    )

    return _topo.sort_all(
        available=available,
        elements=[
            _topo.Dependency(name=k, required=set(v.args), provided={k})
            if not isinstance(v, AbstractSurrogate)
            else _topo.Dependency(name=k, required=set(v.args), provided=set(v.outputs))
            for k, v in to_sort.items()
        ],
    )


def _event_names(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
) -> list[str]:
    """Names of the model's events (only kinetic builders have any)."""
    get_raw_events = getattr(model, "get_raw_events", None)
    return [] if get_raw_events is None else list(get_raw_events())


def _warn_events_omitted(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
    target: str,
) -> None:
    """Warn once that ``target`` drops the model's events."""
    if names := _event_names(model):
        _LOGGER.warning(
            "Events %s are not part of the %s export and are omitted",
            sorted(names),
            target,
        )


def _normalized_symbolic_model(
    model: KineticModelBuilder | OdeModelBuilder,
    free_parameters: list[str],
    derived_to_calculate: list[str] | None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> NormalizedSymbolicModel:
    sr = model_to_symbolic_repr(model, custom_fns=custom_fns, events=False)
    order = _get_order(model)

    # linearize
    inits = {}
    assignments = {}
    for k, v in sr.variables.items():
        if isinstance(val := v.value, SymbolicFn):
            inits[k] = val.expr
        else:
            inits[k] = val
    for k, v in sr.parameters.items():
        if k in free_parameters:
            continue
        if isinstance(val := v.value, SymbolicFn):
            inits[k] = val.expr
        else:
            assignments[k] = val
    for k, v in sr.derived.items():
        assignments[k] = v.fn.expr
    for k, v in sr.reactions.items():
        assignments[k] = v.fn.expr
    for v in sr.surrogates.values():
        for output, fn in zip(v.outputs, v.fns, strict=True):
            assignments[output] = fn.expr
    for k, v in sr.readouts.items():
        assignments[k] = v.fn.expr
    for k, v in sr.terms.items():
        assignments[k] = v.fn.expr

    ##################################
    # Main fn body
    ##################################
    linear = []
    readouts = []  # readouts
    data_names = set(model._data)  # noqa: SLF001
    for i in order:
        if i in inits or i in free_parameters or i in data_names:
            continue
        if i in sr.readouts:
            readouts.append((i, assignments[i]))
            continue
        if i not in sr.surrogates:
            linear.append((i, assignments[i]))
        else:
            linear.extend([(j, assignments[j]) for j in sr.surrogates[i].outputs])

    if derived_to_calculate is None:
        derived = linear + readouts
    else:
        deps = _get_dependencies_and_leaves(model, set(derived_to_calculate))
        derived = [i for i in linear if i[0] in deps] + [
            i for i in readouts if i[0] in deps
        ]

    ##################################
    # Diff eqs
    ##################################
    stoich_deps_to_search = set()
    diff_eqs: dict[str, sympy.Expr] = {i: sympy.Integer(0) for i in sr.variables}
    for rate, rxn in (sr.reactions | sr.terms).items():
        for cpd, factor in rxn.stoichiometry.items():
            if isinstance(factor, SymbolicFn):
                diff_eqs[cpd] += sympy.Symbol(rate) * factor.expr  # pyright: ignore[reportOperatorIssue]
                stoich_deps_to_search.update(
                    s.name
                    for s in factor.expr.free_symbols
                    if isinstance(s, sympy.Symbol)
                )
            else:
                diff_eqs[cpd] += sympy.Symbol(rate) * factor  # pyright: ignore[reportOperatorIssue]
    for surrogate in sr.surrogates.values():
        for rate, rxn in surrogate.stoichiometry.items():
            for cpd, factor in rxn.items():
                if isinstance(factor, SymbolicFn):
                    diff_eqs[cpd] += sympy.Symbol(rate) * factor.expr  # pyright: ignore[reportOperatorIssue]
                    stoich_deps_to_search.update(
                        s.name
                        for s in factor.expr.free_symbols
                        if isinstance(s, sympy.Symbol)
                    )
                else:
                    diff_eqs[cpd] += sympy.Symbol(rate) * factor  # pyright: ignore[reportOperatorIssue]

    stoich_deps = deps = _get_dependencies_and_leaves(model, stoich_deps_to_search)
    stoich_terms = [i for i in linear if i[0] in stoich_deps]

    ##################################
    # Initial variables and parameters
    ##################################
    _init_dependencies = (
        _get_dependencies_and_leaves(model, set(inits)) | set(sr.variables)
    ) - set(free_parameters)

    _init_order = [i for i in order if i in _init_dependencies]

    init_eqs: list[tuple[str, sympy.Expr]] = [
        (i, assignments.get(i, inits.get(i, sympy.Float("nan")))) for i in _init_order
    ]
    return NormalizedSymbolicModel(
        body=linear,
        extended=derived,
        diff_eqs=diff_eqs,
        stoich_terms=stoich_terms,
        inits=init_eqs,
        free_pars=sorted(
            free_parameters
            # {i for i in (_init_dependencies ^ set(inits)) if i in sr.parameters}
            # | set(free_parameters)
        ),
    )


def _get_extended_returns(
    model: KineticModelBuilder | OdeModelBuilder,
    derived_to_calculate: list[str] | None,
) -> list[str]:
    from mxlpy._kinetic_builder import KineticModelBuilder

    reaction_names = (
        model.get_reaction_names() if isinstance(model, KineticModelBuilder) else []
    )
    return (
        list(
            model.get_derived_parameter_names()
            + model.get_derived_variable_names()
            + reaction_names
            + model.get_surrogate_output_names()
            + model.get_readout_names()
            + model.get_term_names()
        )
        if derived_to_calculate is None
        else derived_to_calculate
    )


def _generate_model_code(
    model: KineticModelBuilder | OdeModelBuilder,
    *,
    free_parameters: list[str],
    derived_to_calculate: list[str] | None,
    fn_template: FnDeclTemplate,
    assignment_template: VariableAssignmentTemplate,
    expr_template: ExprTemplate,
    variable_unpacking: VariableUnpackingTemplate,
    return_formatter: Callable[[str], str],
    tuple_formatter: ListTemplate,
    list_formatter: ListTemplate,
    imports: list[str],
    name_map: dict[str, str],
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
    unpacked_args: bool = True,
    # Type signatures
    arr_type: str,
    float_type: str,
    ret_type_inits: str,
    ret_type_rest: str,
) -> Codegen:
    from mxlpy._ode_builder import OdeModelBuilder

    _warn_events_omitted(model, "RHS")

    # `_ode_diff_eq_rate_name`'s synthetic keys aren't real model ids, so
    # they're absent from every caller's own `name_map` (built from
    # `model.ids`) — extend it here, once, for every backend at once, rather
    # than requiring each `generate_model_code_*` to remember to.
    if isinstance(model, OdeModelBuilder):
        name_map = name_map | {
            _ode_diff_eq_rate_name(k): _ode_diff_eq_rate_name(name_map.get(k, k))
            for k in model.get_raw_diff_eqs(as_copy=False)
        }

    extended_returns = _get_extended_returns(model, derived_to_calculate)

    nsm = _normalized_symbolic_model(
        model,
        free_parameters=free_parameters,
        derived_to_calculate=derived_to_calculate,
        custom_fns=custom_fns,
    )

    sympy_name_map = {sympy.Symbol(k): sympy.Symbol(v) for k, v in name_map.items()}

    variable_order = list(model.get_initial_conditions())
    # OdeModelBuilder has no reactions/fluxes at all -- its own get_arg_names
    # doesn't even accept include_reactions/include_surrogate_fluxes, so
    # fluxes_src/nv_src below are simply never meaningful for it (callers
    # building an Ode, not a FluxOde, from an OdeModelBuilder never look at
    # them -- see Ode.from_mxlpy/FluxOde.from_mxlpy).
    from mxlpy._kinetic_builder import KineticModelBuilder

    flux_order = (
        model.get_arg_names(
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
        if isinstance(model, KineticModelBuilder)
        else []
    )

    # ``fluxes`` and ``model`` don't need everything in ``nsm.body`` -- e.g.
    # terms that only feed readouts (which neither of them return) would
    # otherwise show up as unused local variables. Restrict each to the
    # dependency closure of what it actually returns/computes.
    flux_deps = _get_dependencies_and_leaves(model, set(flux_order))
    diff_eq_symbols = {
        s.name
        for expr in nsm.diff_eqs.values()
        for s in expr.free_symbols
        if isinstance(s, sympy.Symbol)
    }
    model_deps = _get_dependencies_and_leaves(model, diff_eq_symbols)

    def _body_src(deps: set[str]) -> str:
        return "\n".join(
            [
                assignment_template(
                    name_map[name],
                    expr_template(cast(sympy.Expr, expr.subs(sympy_name_map))),
                )
                for name, expr in nsm.body
                if name in deps
            ]
        )

    model_body_src = _body_src(model_deps)
    fluxes_body_src = _body_src(flux_deps)
    extended_src = "\n".join(
        [
            assignment_template(
                name_map[name],
                expr_template(cast(sympy.Expr, expr.subs(sympy_name_map))),
            )
            for name, expr in nsm.extended
        ]
    )
    stoich_src = "\n".join(
        [
            assignment_template(
                name_map[name],
                expr_template(cast(sympy.Expr, expr.subs(sympy_name_map))),
            )
            for name, expr in nsm.stoich_terms
        ]
    )
    diff_eq_src = "\n".join(
        [
            assignment_template(
                f"d{name_map[name]}dt",
                expr_template(
                    cast(sympy.Expr, nsm.diff_eqs[name].subs(sympy_name_map))
                ),
            )
            # Important: same ordering!
            for name in variable_order
        ]
    )
    init_src = "\n".join(
        [
            assignment_template(
                name_map[name],
                expr_template(cast(sympy.Expr, expr.subs(sympy_name_map))),
            )
            for name, expr in nsm.inits
        ]
    )

    _fn_args = [
        ("time", float_type),
        ("variables", arr_type),
        *((name_map[i], "float") for i in nsm.free_pars),
    ]

    variables = variable_unpacking(
        [name_map[i] for i in variable_order], target="variables"
    )

    extra_args = variable_unpacking(
        [name_map[i] for i in free_parameters], target="args"
    )

    flux_args = variable_unpacking([name_map[i] for i in flux_order], target="fluxes")

    model_src = join_except_empty(
        [
            fn_template(
                "model",
                _fn_args,
                ret_type_rest,
            ),
            f"{variables}\n{extra_args}" if not unpacked_args else variables,
            model_body_src,
            diff_eq_src,
            return_formatter(
                list_formatter([f"d{name_map[x]}dt" for x in variable_order])
            ),
        ]
    )
    fluxes_src = join_except_empty(
        [
            fn_template(
                "fluxes",
                _fn_args,
                ret_type_rest,
            ),
            f"{variables}\n{extra_args}" if not unpacked_args else variables,
            fluxes_body_src,
            return_formatter(list_formatter([name_map[x] for x in flux_order])),
        ]
    )
    # Terms act on the derivatives outside the stoichiometry, so they can't
    # be computed from the fluxes alone
    nv_src = (
        ""
        if model.get_term_names()
        else join_except_empty(
            [
                fn_template(
                    "nv",
                    [("fluxes", arr_type)],
                    ret_type_rest,
                ),
                # ``nv`` receives only the flux vector (no free-parameter args), so
                # unpack the fluxes but never the extra ``args`` here.
                flux_args,
                stoich_src,
                diff_eq_src,
                return_formatter(
                    list_formatter([f"d{name_map[x]}dt" for x in variable_order])
                ),
            ]
        )
    )
    derived_src = join_except_empty(
        [
            fn_template(
                "derived",
                _fn_args,
                ret_type_rest,
            ),
            f"{variables}\n{extra_args}" if not unpacked_args else variables,
            extended_src,
            return_formatter(
                list_formatter([name_map[name] for name in extended_returns])
            ),
        ]
    )

    init_vars = list_formatter([name_map[name] for name in variable_order])
    init_pars = list_formatter(
        [name_map[i] for i, _ in nsm.inits if i not in variable_order]
    )

    init_src = join_except_empty(
        [
            fn_template(
                "inits",
                [(name_map[k], float_type) for k in nsm.free_pars],
                ret_type_inits,
            ),
            init_src,
            return_formatter(tuple_formatter([init_vars, init_pars])),
        ]
    )
    # ``functools`` is only needed when a Min/Max in the model actually
    # lowers to a ``functools.reduce`` call; skip the import otherwise so it
    # doesn't show up as an unused import in models that never clip a rate.
    generated_src = f"{model_src}\n{fluxes_src}\n{derived_src}\n{nv_src}\n{init_src}"
    if "functools." not in generated_src:
        imports = [i for i in imports if i != "import functools"]

    return Codegen(
        imports="\n".join(imports),
        model=model_src,
        fluxes=fluxes_src,
        derived=derived_src,
        nv=nv_src,
        inits=init_src,
    )


###############################################################################
# Actual codegen
###############################################################################


def generate_model_code_mxlweb(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
    *,
    tex_names: dict[str, str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
    sliders: dict[str, dict[str, str]] | None = None,
    docstring: str | None = None,
    data_path: str = "./model.data.json",
) -> str:
    """Generate TypeScript source for the mxlweb browser simulator.

    Dispatches on `model`'s type to emit the matching native mxlweb-core
    class: a `KineticModelBuilder` emits reactions via `.addReaction`, an
    `OdeModelBuilder` emits each variable's dx/dt directly via
    `.setDifferential` (no fake self-stoichiometry reaction), and a
    `SteadyStateModelBuilder` emits only parameters and assignments (it has
    no variables, reactions, readouts or surrogates to emit at all).

    Parameters
    ----------
    model
        Model to generate code for.
    tex_names
        Optional mapping of component names to LaTeX display names.
    custom_fns
        Optional custom sympy expressions to substitute for functions.
    sliders
        Optional mapping of parameter names to slider config dicts with
        ``min``, ``max``, and ``step`` keys.
    data_path
        Import path of the data sidecar (see `generate_model_data_mxlweb`),
        relative to the generated file. Only imported if the model has data.

    Returns
    -------
    str
        TypeScript source that constructs the matching mxlweb-core builder.

    """
    # Local imports to avoid a Model -> meta -> Model import loop, mirroring
    # `model_to_symbolic_repr`'s identical pattern.
    from mxlpy._ode_builder import OdeModelBuilder
    from mxlpy._steady_state_builder import SteadyStateModelBuilder

    if isinstance(model, OdeModelBuilder):
        builder_class = "OdeModelBuilder"
    elif isinstance(model, SteadyStateModelBuilder):
        builder_class = "SteadyStateModelBuilder"
    else:
        builder_class = "KineticModelBuilder"

    sliders = {} if sliders is None else sliders
    custom_fns = {} if custom_fns is None else custom_fns
    tex_names = {} if tex_names is None else tex_names

    name_map = canonical_identifier_map(model.ids)
    subs = {sympy.Symbol(k): sympy.Symbol(v) for k, v in name_map.items()}
    sr = model_to_symbolic_repr(model, custom_fns=custom_fns)
    if sr.terms:
        msg = f"mxlweb has no generic terms, can't export {sorted(sr.terms)}"
        raise NotImplementedError(msg)
    used: set[str] = set()

    entities: dict[
        str, Parameter | Variable | DiffEq | Derived | Reaction | Readout
    ] = {**model.get_raw_parameters(), **model.get_raw_derived()}
    if isinstance(model, OdeModelBuilder):
        entities |= model.get_raw_diff_eqs() | model.get_raw_readouts()
    elif not isinstance(model, SteadyStateModelBuilder):
        entities |= (
            model.get_raw_variables()
            | model.get_raw_reactions()
            | model.get_raw_readouts()
        )

    def _gen_names(k: str) -> str:
        el = entities.get(k)
        display_name = None if el is None else el.display_name
        if display_name is None and name_map[k] != k:
            display_name = k
        tex_name = None if el is None else el.tex_name
        if tex_name is None:
            tex_name = tex_names.get(k, valid_tex_identifier(k))
        out = f"        texName: {tex_name!r},\n"
        if display_name is not None:
            out = f"        displayName: {display_name!r},\n{out}"
        return out

    def _gen_slider(k: str) -> str:
        if (el := entities.get(k)) is not None and (
            slider := getattr(el, "slider", None)
        ) is not None:
            s = {"min": slider.min, "max": slider.max, "step": slider.step}
            if slider.desc is not None:
                s["desc"] = slider.desc
        else:
            s = sliders.get(k)
        if s is not None:
            return (
                f"        slider: {{\n"
                f'          min: "{s["min"]}",\n'
                f'          max: "{s["max"]}",\n'
                f'          step: "{s["step"]}",\n'
                + (f"          desc: {s['desc']!r},\n" if "desc" in s else "")
                + "        },\n"
            )
        return ""

    # Custom unit kinds (quantities outside the shared registry) the emitted
    # units reference, declared via `.addCustomUnit` ahead of every use.
    unit_customs: dict[str, dict[str, str]] = {}

    def _gen_unit(unit: Quantity | None) -> str:
        if unit is None:
            return ""
        unit_json = json.dumps(unit_to_json(unit, unit_customs))
        return f"        unit: Unit.fromJson({unit_json}),\n"

    def _gen_tail(k: str, unit: Quantity | None) -> str:
        return _gen_unit(unit) + _gen_slider(k)

    def _gen_var(
        k: str,
        el: SymbolicVariable,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        names = _gen_names(k)

        optional_tail = _gen_tail(k, el.unit)

        # FIXME: rewrite mxlweb to only take `Base`
        # then you can use new Num instead of float
        if isinstance(var := el.value, SymbolicFn):
            value = sympy_to_inline_mxlweb(var.expr, used, subs)
        elif isinstance(var, sympy.Float):
            value = str(float(var))
        else:
            value = sympy_to_inline_mxlweb(var, used, subs)

        return (
            f'      .addVariable("{name_map[k]}", {{\n'
            f"        value: {value},\n"
            f"{names}"
            f"{optional_tail}"
            f"      }})"
        )

    def _gen_par(
        k: str,
        el: SymbolicParameter,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        names = _gen_names(k)

        optional_tail = _gen_tail(k, el.unit)

        # FIXME: rewrite mxlweb to only take `Base`
        # then you can use new Num instead of float
        if isinstance(var := el.value, SymbolicFn):
            value = sympy_to_inline_mxlweb(var.expr, used, subs)
        elif isinstance(var, sympy.Float):
            value = str(float(var))
        else:
            value = sympy_to_inline_mxlweb(var, used, subs)
        return (
            f'      .addParameter("{name_map[k]}", {{\n'
            f"        value: {value},\n"
            f"{names}"
            f"{optional_tail}"
            f"      }})"
        )

    def _gen_der(
        k: str,
        el: SymbolicDerived,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        names = _gen_names(k)

        optional_tail = _gen_tail(k, el.unit)

        value = sympy_to_inline_mxlweb(el.fn.expr, used, subs)
        return (
            f'      .addAssignment("{name_map[k]}", {{\n'
            f"        fn: {value},\n"
            f"{names}"
            f"{optional_tail}"
            f"      }})"
        )

    def _gen_rdo(
        k: str,
        el: SymbolicReadout,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        names = _gen_names(k)

        optional_tail = _gen_tail(k, el.unit)

        value = sympy_to_inline_mxlweb(el.fn.expr, used, subs)
        return (
            f'      .addReadout("{name_map[k]}", {{\n'
            f"        fn: {value},\n"
            f"{names}"
            f"{optional_tail}"
            f"      }})"
        )

    def _gen_diff_eq(
        el: SymbolicReaction,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        # `el`'s own dict key (`sr.reactions`' key) is the internal
        # `_ode_diff_eq_rate_name` rate name, not the variable it targets —
        # unlike a real reaction, a diff_eq's stoichiometry always has
        # exactly one entry, keyed by the variable itself, so that's the
        # name `.setDifferential` needs.
        (target,) = el.stoichiometry
        value = sympy_to_inline_mxlweb(el.fn.expr, used, subs)
        return f'      .setDifferential("{name_map[target]}", {value})'

    def _gen_stoich(
        k: str,
        el: sympy.Float | SymbolicFn,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        value = (
            sympy_to_inline_mxlweb(el.expr, used, subs)
            if isinstance(el, SymbolicFn)
            else sympy_to_inline_mxlweb(el, used, subs)
        )
        return f'{{ name: "{name_map[k]}", value: {value} }}'

    def _gen_rxn(
        k: str,
        el: SymbolicReaction,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        names = _gen_names(k)
        fn = sympy_to_inline_mxlweb(el.fn.expr, used, subs)
        stoich = f"[{', '.join(_gen_stoich(k, v, used, subs) for k, v in el.stoichiometry.items())}]"

        optional_tail = _gen_tail(k, el.unit)

        return (
            f'      .addReaction("{name_map[k]}", {{\n'
            f"        fn: {fn},\n"
            f"        stoichiometry: {stoich},\n"
            f"{names}"
            f"{optional_tail}"
            f"      }})"
        )

    def _gen_srg(
        el: SymbolicSurrogate,
        used: set[str],
        subs: dict[sympy.Symbol, sympy.Symbol],
    ) -> str:
        # FIXME: add surrogate to mxlweb

        out = []
        for o, sfn in zip(el.outputs, el.fns, strict=True):
            names = _gen_names(o)
            unit = _gen_unit(el.units.get(o))
            fn = sympy_to_inline_mxlweb(sfn.expr, used, subs)

            if (ss := el.stoichiometry.get(o)) is not None:
                stoich = f"[{', '.join(_gen_stoich(k, v, used, subs) for k, v in ss.items())}]"
                out.append(
                    f'      .addReaction("{name_map[o]}", {{\n'
                    f"        fn: {fn},\n"
                    f"        stoichiometry: {stoich},\n"
                    f"{names}"
                    f"{unit}"
                    f"      }})"
                )
            else:
                out.append(
                    f'      .addAssignment("{name_map[o]}", {{\n'
                    f"        fn: {fn},\n"
                    f"{names}"
                    f"{unit}"
                    f"      }})"
                )
        return "\n".join(out)

    def _gen_event(k: str, el: SymbolicEvent) -> str:
        def expr(v: float | SymbolicFn) -> str:
            return (
                sympy_to_inline_mxlweb(v.expr, used, subs)
                if isinstance(v, SymbolicFn)
                else repr(v)
            )

        assignments = "".join(
            f'          "{name_map[target]}": {expr(fn)},\n'
            for target, fn in el.assignments.items()
        )
        fields = [
            f"trigger: {expr(el.trigger)}",
            f"assignments: {{\n{assignments}        }}",
            f'direction: "{el.direction}"',
        ]
        if el.once:
            fields.append("once: true")
        if isinstance(el.delay, SymbolicFn) or el.delay > 0:
            fields.append(f"delay: {expr(el.delay)}")
        if el.condition is not None:
            fields.append(f"condition: {expr(el.condition)}")
        if el.priority is not None:
            fields.append(f"priority: {expr(el.priority)}")
        if el.fire_at_initial_time:
            fields.append("fireAtInitialTime: true")
        if el.values_at != "trigger":
            fields.append(f'valuesAt: "{el.values_at}"')
        if not el.persistent_trigger:
            fields.append("persistentTrigger: false")
        if name_map[k] != k:
            fields.append(f"displayName: {k!r}")
        body = "".join(f"        {f},\n" for f in fields)
        return f'      .addEvent("{name_map[k]}", {{\n{body}      }})'

    def _gen_data(k: str) -> str:
        name = name_map[k]
        tex_name = tex_names.get(k, valid_tex_identifier(k))
        if tex_name == name:
            return f'      .addData("{name}", data["{name}"])'
        return (
            f'      .addData("{name}", {{\n'
            f'        values: data["{name}"].values,\n'
            f"        texName: {tex_name!r},\n"
            f"      }})"
        )

    data = _model_data(model)
    lines = [_gen_data(k) for k in data]
    lines.extend(_gen_par(k, v, used, subs) for k, v in sr.parameters.items())
    lines.extend(_gen_var(k, v, used, subs) for k, v in sr.variables.items())
    lines.extend(_gen_der(k, v, used, subs) for k, v in sr.derived.items())
    if isinstance(model, OdeModelBuilder):
        lines.extend(_gen_diff_eq(v, used, subs) for v in sr.reactions.values())
    else:
        lines.extend(_gen_rxn(k, v, used, subs) for k, v in sr.reactions.items())
    lines.extend(_gen_srg(v, used, subs) for v in sr.surrogates.values())
    lines.extend(_gen_rdo(k, v, used, subs) for k, v in sr.readouts.items())
    lines.extend(_gen_event(k, v) for k, v in sr.events.items())
    lines[:0] = [
        f'      .addCustomUnit("{k}", {json.dumps(v)})' for k, v in unit_customs.items()
    ]
    uses_units = any("Unit.fromJson(" in line for line in lines)
    core_import = f"{builder_class}, Unit" if uses_units else builder_class

    # Build import list from collected class names
    mathml_import_str = ", ".join(sorted(used))
    model_builder_str = "\n".join(
        (
            f"export function initModel(): {builder_class} {{",
            f"    return new {builder_class}()",
            "\n".join(lines),
            "  }",
        )
    )
    return "\n".join(
        [
            f'import {{ {core_import} }} from "@computational-biology-aachen/mxlweb-core";',
            f'import {{ {mathml_import_str} }} from "@computational-biology-aachen/mxlweb-core/mathml";',
            *([f'import data from "{data_path}";'] if data else []),
            f"\n{docstring}" if docstring else "",
            model_builder_str,
        ]
    )


def _model_data(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
) -> dict[str, pd.Series]:
    """The model's data sets, each checked to be a 1-D numeric series (mxl-schemas ADR 0014)."""
    data = getattr(model, "get_raw_data", dict)()
    for k, v in data.items():
        if not isinstance(v, pd.Series):
            msg = (
                f"data {k!r} is a {type(v).__name__}; only 1-D data (a pd.Series) "
                "can be exported, split a table into one series per column"
            )
            raise TypeError(msg)
    return data


def generate_model_data_mxlweb(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
) -> str | None:
    """Generate the data sidecar `generate_model_code_mxlweb`'s source imports.

    One entry per data set, keyed by its canonical identifier, in the
    mxl-schemas `model-data.schema.json` layout (`{"<id>": {"values": [...]}}`).

    Returns
    -------
    str | None
        The sidecar's JSON, or None if the model has no data.

    """
    if not (data := _model_data(model)):
        return None
    name_map = canonical_identifier_map(model.ids)
    return (
        json.dumps(
            {
                name_map[k]: {"values": [float(x) for x in v.to_numpy()]}
                for k, v in data.items()
            },
            indent=2,
        )
        + "\n"
    )


def generate_model_code_py(
    model: KineticModelBuilder,
    *,
    free_parameters: list[str] | None = None,
    derived_to_calculate: list[str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
    typed: bool = False,
) -> Codegen:
    """Transform the model into Python functions, inlining all function calls.

    Parameters
    ----------
    model
        Model to generate code for.
    free_parameters
        Parameter names to expose as extra function arguments rather than
        inlining their values.
    derived_to_calculate
        Subset of derived component names to emit in the ``derived`` function.
        All transitive dependencies are included automatically. ``None`` emits
        everything.
    custom_fns
        Custom sympy expressions to substitute for named model functions.
    typed
        When ``True`` add ``float`` type annotations to local assignments.

    Returns
    -------
    Codegen
        Generated Python source split into imports, model, derived, and inits.

    """

    def fn_template(name: str, args: list[tuple[str, str]], return_type: str) -> str:
        return (
            f"def {name}({', '.join(f'{k}: {t}' for k, t in args)}) -> {return_type}:"
        )

    def variable_unpacking(variables: list[str], target: str) -> str:
        if len(variables) == 0:
            return ""
        return f"    {', '.join(variables)} = {target}"

    def list_template(elements: list[str]) -> str:
        return f"[{', '.join(elements)}]"

    def tuple_template(elements: list[str]) -> str:
        return f"({', '.join(elements)})"

    def assignment_template(name: str, value: str) -> str:
        if typed:
            return f"    {name}: float = {value}"
        return f"    {name} = {value}"

    def return_template(element: str) -> str:
        return f"    return {element or '()'}"

    return _generate_model_code(
        model,
        free_parameters=[] if free_parameters is None else free_parameters,
        fn_template=fn_template,
        assignment_template=assignment_template,
        expr_template=sympy_to_inline_py,
        variable_unpacking=variable_unpacking,
        derived_to_calculate=derived_to_calculate,
        list_formatter=list_template,
        tuple_formatter=tuple_template,
        return_formatter=return_template,
        custom_fns=custom_fns if custom_fns is not None else {},
        imports=[
            "import math",
            "from collections.abc import Iterable",
        ],
        name_map={name: valid_identifier(name) for name in model.ids},
        ret_type_inits="tuple[Iterable[float], Iterable[float]]",
        ret_type_rest="Iterable[float]",
        arr_type="Iterable[float]",
        float_type="float",
    )


def generate_model_code_jax(
    model: KineticModelBuilder | OdeModelBuilder,
    *,
    parameters_to_fit: list[str] | None = None,
    free_parameters: list[str] | None = None,
    derived_to_calculate: list[str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> Codegen:
    """Transform the model into Python functions, inlining all function calls.

    Parameters
    ----------
    model
        Model to generate code for.
    free_parameters
        Parameter names to expose as extra function arguments rather than
        inlining their values.
    derived_to_calculate
        Subset of derived component names to emit in the ``derived`` function.
        All transitive dependencies are included automatically. ``None`` emits
        everything.
    custom_fns
        Custom sympy expressions to substitute for named model functions.
    typed
        When ``True`` add ``float`` type annotations to local assignments.

    Returns
    -------
    Codegen
        Generated Python source split into imports, model, derived, and inits.

    """

    def fn_template(
        name: str,
        args: list[tuple[str, str]],  # noqa: ARG001 ; API stability
        return_type: str,
    ) -> str:
        # ``nv`` maps a flux vector to state derivatives, so it takes the flux
        # vector as its single argument (matching every other backend), rather
        # than the ``(time, variables, args)`` signature of the other functions.
        if name == "nv":
            return f"def nv(fluxes: jax.Array) -> {return_type}:"
        # ``time`` matches the sympy symbol used internally for the ODE time
        # variable, so expressions that reference it (e.g. explicit time
        # dependence in a rate law) resolve to the actual function parameter
        # instead of an undefined name.
        return f"def {name}(time: jax.Array, variables: jax.Array, args: jax.Array) -> {return_type}:"

    def variable_unpacking(variables: list[str], target: str) -> str:
        if len(variables) == 0:
            return ""
        if len(variables) == 1:
            # Trailing comma forces scalar unpacking. ``x = arr`` would bind the
            # whole array, leaving a spurious leading dimension (e.g. a
            # single-variable model returning shape ``(1, 1)`` instead of ``(1,)``).
            return f"    ({variables[0]},) = {target}"
        return f"    {', '.join(variables)} = {target}"

    def list_template(elements: list[str]) -> str:
        return f"jnp.array([{', '.join(elements)}])"

    def assignment_template(name: str, value: str) -> str:
        return f"    {name} = {value}"

    def tuple_template(elements: list[str]) -> str:
        return f"({', '.join(elements)})"

    def return_template(element: str) -> str:
        return f"    return {element or '()'}"

    free_parameters = [] if free_parameters is None else free_parameters
    parameters_to_fit = [] if parameters_to_fit is None else parameters_to_fit
    args = free_parameters + parameters_to_fit

    return _generate_model_code(
        model,
        free_parameters=args,
        fn_template=fn_template,
        assignment_template=assignment_template,
        expr_template=sympy_to_inline_jax,
        variable_unpacking=variable_unpacking,
        derived_to_calculate=derived_to_calculate,
        list_formatter=list_template,
        tuple_formatter=tuple_template,
        return_formatter=return_template,
        custom_fns=custom_fns if custom_fns is not None else {},
        imports=[
            "import functools",
            "import jax",
            "import jax.numpy as jnp",
            "import jax.scipy.special",
        ],
        name_map={name: valid_identifier(name) for name in model.ids},
        unpacked_args=False,
        ret_type_inits="tuple[jax.Array, jax.Array]",
        ret_type_rest="jax.Array",
        arr_type="jax.Array",
        float_type="jax.Array",
    )


def generate_model_code_ts(
    model: KineticModelBuilder,
    *,
    free_parameters: list[str] | None = None,
    derived_to_calculate: list[str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> Codegen:
    """Transform the model into TypeScript functions, inlining all function calls.

    Parameters
    ----------
    model
        Model to generate code for.
    free_parameters
        Parameter names to expose as extra function arguments.
    derived_to_calculate
        Subset of derived component names to emit. ``None`` emits everything.
    custom_fns
        Custom sympy expressions to substitute for named model functions.

    Returns
    -------
    Codegen
        Generated TypeScript source split into imports, model, derived, and inits.

    """

    def fn_template(name: str, args: list[tuple[str, str]], return_type: str) -> str:
        args_str = ", ".join(f"{k}: {t}" for k, t in args)
        return f"function {name}({args_str}): {return_type} {{"

    def variable_unpacking(variables: list[str], target: str) -> str:
        if len(variables) == 0:
            return ""
        return f"    const [{', '.join(variables)}] = {target};"

    def list_template(elements: list[str]) -> str:
        return f"[{', '.join(elements)}]"

    def tuple_template(elements: list[str]) -> str:
        return f"({', '.join(elements)})"

    def assignment_template(name: str, value: str) -> str:
        return f"    const {name}: number = {value};"

    def return_template(element: str) -> str:
        return f"    return {element};\n}};"

    return _generate_model_code(
        model,
        free_parameters=[] if free_parameters is None else free_parameters,
        fn_template=fn_template,
        assignment_template=assignment_template,
        expr_template=sympy_to_inline_js,
        variable_unpacking=variable_unpacking,
        derived_to_calculate=derived_to_calculate,
        list_formatter=list_template,
        tuple_formatter=tuple_template,
        return_formatter=return_template,
        custom_fns=custom_fns if custom_fns is not None else {},
        imports=[],
        name_map={name: valid_identifier(name) for name in model.ids},
        float_type="number",
        arr_type="number[]",
        ret_type_inits="[number[], number[]]",
        ret_type_rest="number[]",
    )


def generate_model_code_jl(
    model: KineticModelBuilder,
    *,
    free_parameters: list[str] | None = None,
    derived_to_calculate: list[str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> Codegen:
    """Transform the model into Julia functions, inlining all function calls.

    Parameters
    ----------
    model
        Model to generate code for.
    free_parameters
        Parameter names to expose as extra function arguments.
    derived_to_calculate
        Subset of derived component names to emit. ``None`` emits everything.
    custom_fns
        Custom sympy expressions to substitute for named model functions.

    Returns
    -------
    Codegen
        Generated Julia source split into imports, model, derived, and inits.

    """

    def fn_template(name: str, args: list[tuple[str, str]], return_type: str) -> str:  # noqa: ARG001
        args_str = ", ".join(k for k, _ in args)
        return f"function {name}({args_str})"

    def variable_unpacking(variables: list[str], target: str) -> str:
        if len(variables) == 0:
            return ""
        return f"    {', '.join(variables)} = {target}"

    def list_template(elements: list[str]) -> str:
        return f"[{', '.join(elements)}]"

    def tuple_template(elements: list[str]) -> str:
        return f"({', '.join(elements)})"

    def assignment_template(name: str, value: str) -> str:
        return f"    {name} = {value}"

    def return_template(element: str) -> str:
        return f"    return {element or '()'}\nend"

    return _generate_model_code(
        model,
        free_parameters=[] if free_parameters is None else free_parameters,
        fn_template=fn_template,
        assignment_template=assignment_template,
        expr_template=sympy_to_inline_julia,
        variable_unpacking=variable_unpacking,
        derived_to_calculate=derived_to_calculate,
        list_formatter=list_template,
        tuple_formatter=tuple_template,
        return_formatter=return_template,
        custom_fns=custom_fns if custom_fns is not None else {},
        imports=[],
        name_map={name: valid_identifier(name) for name in model.ids},
        arr_type="Vector{Float64}",
        float_type="Float64",
        ret_type_inits="Tuple{Vector{Float64}, Vector{Float64}}",
        ret_type_rest="Vector{Float64}",
    )


def generate_model_code_matlab(
    model: KineticModelBuilder,
    *,
    free_parameters: list[str] | None = None,
    derived_to_calculate: list[str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> Codegen:
    """Transform the model into MATLAB/Octave functions, inlining all function calls.

    The model function uses ``dydt`` as its output variable for compatibility
    with MATLAB ODE solvers (``ode45``, ``ode15s``, etc.). Its first argument
    is ``time``, the name the expressions use (Octave's builtin ``time()``,
    the wall clock, is shadowed).

    Parameters
    ----------
    model
        Model to generate code for.
    free_parameters
        Parameter names to expose as extra function arguments.
    derived_to_calculate
        Subset of derived component names to emit. ``None`` emits everything.
    custom_fns
        Custom sympy expressions to substitute for named model functions.

    Returns
    -------
    Codegen
        Generated MATLAB source split into imports, model, derived, and inits.

    """
    _fn_context: list[str] = ["model"]

    def fn_template(name: str, args: list[tuple[str, str]], return_type: str) -> str:  # noqa: ARG001
        _fn_context[0] = name
        mat_args = ", ".join(k for k, _ in args)
        if name == "model":
            ret_decl = "dydt"
        elif name == "inits":
            ret_decl = "[vars, pars]"
        else:
            ret_decl = "out"
        return f"function {ret_decl} = {name}({mat_args})"

    def variable_unpacking(variables: list[str], target: str) -> str:
        if len(variables) == 0:
            return ""
        return f"    [{', '.join(variables)}] = num2cell({target}){{:}};"

    def list_template(elements: list[str]) -> str:
        return f"[{', '.join(elements)}]"

    def tuple_template(elements: list[str]) -> str:
        return f"({', '.join(elements)})"

    def assignment_template(name: str, value: str) -> str:
        return f"    {name} = {value};"

    def return_template(element: str) -> str:
        ctx = _fn_context[0]
        if ctx == "model":
            return f"    dydt = {element}';\nend"
        if ctx == "inits":
            inner = element[1:-1]
            split_idx = inner.index("], [")
            vars_str = inner[: split_idx + 1]
            pars_str = inner[split_idx + 3 :]
            return f"    vars = {vars_str}';\n    pars = {pars_str}';\nend"
        return f"    out = {element};\nend"

    return _generate_model_code(
        model,
        free_parameters=[] if free_parameters is None else free_parameters,
        fn_template=fn_template,
        assignment_template=assignment_template,
        expr_template=sympy_to_inline_matlab,
        variable_unpacking=variable_unpacking,
        derived_to_calculate=derived_to_calculate,
        list_formatter=list_template,
        tuple_formatter=tuple_template,
        return_formatter=return_template,
        custom_fns=custom_fns if custom_fns is not None else {},
        imports=[],
        name_map={name: valid_identifier(name) for name in model.ids},
        arr_type="double[]",
        float_type="double",
        ret_type_inits="ignored",
        ret_type_rest="ignored",
    )


def generate_model_code_rs(
    model: KineticModelBuilder,
    *,
    free_parameters: list[str] | None = None,
    derived_to_calculate: list[str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> Codegen:
    """Transform the model into Rust functions, inlining all function calls.

    Array sizes are determined at call time and embedded in the function
    signatures as const generics (e.g. ``[f64; N]``).

    Parameters
    ----------
    model
        Model to generate code for.
    free_parameters
        Parameter names to expose as extra function arguments.
    derived_to_calculate
        Subset of derived component names to emit. ``None`` emits everything.
    custom_fns
        Custom sympy expressions to substitute for named model functions.

    Returns
    -------
    Codegen
        Generated Rust source split into imports, model, derived, and inits.

    """
    _free_pars = [] if free_parameters is None else free_parameters
    _custom_fns = {} if custom_fns is None else custom_fns
    n_vars = len(model.get_initial_conditions())
    n_derived = len(_get_extended_returns(model, derived_to_calculate))
    _variable_order = list(model.get_initial_conditions())
    _nsm = _normalized_symbolic_model(
        model, _free_pars, derived_to_calculate, _custom_fns
    )
    n_init_pars = len([i for i, _ in _nsm.inits if i not in _variable_order])

    _fn_context: list[str] = ["model"]

    def fn_template(name: str, args: list[tuple[str, str]], return_type: str) -> str:
        _fn_context[0] = name

        def rs_type(t: str) -> str:
            if "Iterable" in t:
                return f"&[f64; {n_vars}]"
            return "f64"

        args_str = ", ".join(f"{k}: {rs_type(t)}" for k, t in args)
        if name == "model":
            ret_type = f"[f64; {n_vars}]"
        elif name == "derived":
            ret_type = f"[f64; {n_derived}]"
        elif name == "inits":
            ret_type = f"([f64; {n_vars}], [f64; {n_init_pars}])"
        else:
            ret_type = return_type
        return f"fn {name}({args_str}) -> {ret_type} {{"

    def variable_unpacking(variables: list[str], target: str) -> str:
        if len(variables) == 0:
            return ""
        return f"    let [{', '.join(variables)}] = *{target};"

    def tuple_template(elements: list[str]) -> str:
        return f"({', '.join(elements)})"

    def list_template(elements: list[str]) -> str:
        return f"[{', '.join(elements)}]"

    def assignment_template(name: str, value: str) -> str:
        return f"    let {name}: f64 = {value};"

    def return_template(element: str) -> str:
        return f"    return {element or '()'}\n}}"

    return _generate_model_code(
        model,
        free_parameters=_free_pars,
        fn_template=fn_template,
        assignment_template=assignment_template,
        expr_template=sympy_to_inline_rust,
        variable_unpacking=variable_unpacking,
        derived_to_calculate=derived_to_calculate,
        list_formatter=list_template,
        tuple_formatter=tuple_template,
        return_formatter=return_template,
        custom_fns=_custom_fns,
        imports=[],
        name_map={name: valid_identifier(name) for name in model.ids},
        arr_type="Iterable[float]",
        float_type="f64",
        ret_type_inits="ignored",
        ret_type_rest="ignored",
    )


def generate_model_code_cpp(
    model: KineticModelBuilder,
    *,
    free_parameters: list[str] | None = None,
    derived_to_calculate: list[str] | None = None,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> Codegen:
    """Transform the model into C++17 functions, inlining all function calls.

    Uses ``std::array<double, N>`` for fixed-size arrays and
    ``std::pair`` for the inits return. Requires ``<array>``, ``<cmath>``,
    and ``<utility>`` headers (included in ``Codegen.imports``).

    Parameters
    ----------
    model
        Model to generate code for.
    free_parameters
        Parameter names to expose as extra function arguments.
    derived_to_calculate
        Subset of derived component names to emit. ``None`` emits everything.
    custom_fns
        Custom sympy expressions to substitute for named model functions.

    Returns
    -------
    Codegen
        Generated C++ source split into imports, model, derived, and inits.

    """
    _free_pars = [] if free_parameters is None else free_parameters
    _custom_fns = {} if custom_fns is None else custom_fns
    n_vars = len(model.get_initial_conditions())
    n_derived = len(_get_extended_returns(model, derived_to_calculate))
    _variable_order = list(model.get_initial_conditions())
    _nsm = _normalized_symbolic_model(
        model, _free_pars, derived_to_calculate, _custom_fns
    )
    n_init_pars = len([i for i, _ in _nsm.inits if i not in _variable_order])

    _fn_context: list[str] = ["model"]

    def fn_template(name: str, args: list[tuple[str, str]], return_type: str) -> str:
        _fn_context[0] = name

        def cpp_type(t: str) -> str:
            if "Iterable" in t:
                return f"const std::array<double, {n_vars}>&"
            return "double"

        args_str = ", ".join(f"{cpp_type(t)} {k}" for k, t in args)
        if name == "model":
            ret_type = f"std::array<double, {n_vars}>"
        elif name == "derived":
            ret_type = f"std::array<double, {n_derived}>"
        elif name == "inits":
            ret_type = f"std::pair<std::array<double, {n_vars}>, std::array<double, {n_init_pars}>>"
        else:
            ret_type = return_type
        return f"{ret_type} {name}({args_str}) {{"

    def variable_unpacking(variables: list[str], target: str) -> str:
        if len(variables) == 0:
            return ""
        return f"    const auto [{', '.join(variables)}] = {target};"

    def list_template(elements: list[str]) -> str:
        return f"{{{', '.join(elements)}}}"

    def tuple_template(elements: list[str]) -> str:
        return f"{{{', '.join(elements)}}}"

    def assignment_template(name: str, value: str) -> str:
        return f"    double {name} = {value};"

    def return_template(element: str) -> str:
        return f"    return {element};\n}}"

    return _generate_model_code(
        model,
        free_parameters=_free_pars,
        fn_template=fn_template,
        assignment_template=assignment_template,
        expr_template=sympy_to_inline_cxx,
        variable_unpacking=variable_unpacking,
        derived_to_calculate=derived_to_calculate,
        list_formatter=list_template,
        tuple_formatter=tuple_template,
        return_formatter=return_template,
        custom_fns=_custom_fns,
        imports=["#include <array>", "#include <cmath>", "#include <utility>", ""],
        name_map={name: valid_identifier(name) for name in model.ids},
        arr_type="Iterable[float]",
        float_type="double",
        ret_type_inits="ignored",
        ret_type_rest="ignored",
    )


###############################################################################
# Latex codegen
# Different to the other ones in that we return each group of elements seperately
# since there is no need to generate statements in order of execution
###############################################################################


def _sympy_to_latex(expr: sympy.Expr, symbol_names: dict[sympy.Symbol, str]) -> str:
    return sympy.latex(
        expr,
        fold_frac_powers=True,
        fold_func_brackets=True,
        fold_short_frac=True,
        symbol_names=symbol_names,
        mul_symbol="dot",
    )


def _rename_latex(s: str) -> str:
    if s[0].isdigit():
        s = s[1:]
        if s[0] == "-":
            s = s[1:]
    return (
        s.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace("*", "")
    )


def _shorten_long_symbols(
    expr: sympy.Expr,
    cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> tuple[sympy.Expr, list[tuple[str, str]]]:
    """Substitute long unaliased symbol names with short stand-ins.

    For every other ``Symbol`` whose name is at least *cutoff* characters long a
    short placeholder ``x0``, ``x1``, … is created.

    Returns ``(new_expr, annotations)`` where *annotations* is a list of
    ``(short_latex, long_latex)`` pairs (empty when nothing was replaced).
    """
    subs: dict[sympy.Symbol, sympy.Symbol] = {}
    annotations: list[tuple[str, str]] = []
    i = 0
    for sym in sorted(
        (s for s in expr.free_symbols if isinstance(s, sympy.Symbol)),
        key=lambda s: s.name,
    ):
        if sym not in symbol_names and len(sym.name) >= cutoff:
            short = sympy.Symbol(f"x{i}")
            subs[sym] = short
            annotations.append((sympy.latex(short), _math_name(sym.name)))
            i += 1
    return cast(sympy.Expr, expr.subs(subs)), annotations


def _subsection_(s: str) -> str:
    # depth = 2
    return r"\FloatBarrier" + rf"\subsection*{{{s}}}"


def _mathrm(s: str) -> str:
    return rf"\mathrm{{{s}}}"


def _math_name(s: str) -> str:
    return _mathrm(valid_tex_identifier(_rename_latex(s)))


def _tex_lhs(name: str) -> str:
    return rf"\frac{{d\ {name}}}{{dt}}"


def _tex_list_as_sections(rows: Iterable[tuple[str, str]]) -> str:
    return "\n\n".join(
        [
            "\n".join(
                (
                    _subsection_(name),
                    content,
                )
            )
            for name, content in rows
            if len(content) > 0
        ]
    )


def _annotation_block(annotations: list[tuple[str, str]]) -> str:
    """Standalone align* listing symbol abbreviations used in a shortened expression."""
    rows = [r"  &\quad \mathrm{with}"] + [
        rf"  &\qquad {s} :: {lg}" for s, lg in annotations
    ]
    body = " \\\\\n".join(rows)
    return f"\\begin{{align*}}\n{body}\n\\end{{align*}}"


def _render_diff_rhs(
    old_expr: sympy.Expr | None,
    new_expr: sympy.Expr | None,
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> tuple[str, list[tuple[str, str]]]:
    annotations: list[tuple[str, str]] = []
    if old_expr is None:
        if new_expr is None:
            return "", []
        short, ann = _shorten_long_symbols(new_expr, long_name_cutoff, symbol_names)
        annotations.extend(ann)
        return (
            rf"{{\color{{green}} {_sympy_to_latex(short, symbol_names)}}}",
            annotations,
        )
    if new_expr is None:
        short, ann = _shorten_long_symbols(old_expr, long_name_cutoff, symbol_names)
        annotations.extend(ann)
        return (
            rf"{{\color{{red}} \stkout{{{_sympy_to_latex(short, symbol_names)}}}}}",
            annotations,
        )
    if old_expr == new_expr:
        short, ann = _shorten_long_symbols(new_expr, long_name_cutoff, symbol_names)
        annotations.extend(ann)
        return _sympy_to_latex(short, symbol_names), annotations
    short_old, ann_old = _shorten_long_symbols(old_expr, long_name_cutoff, symbol_names)
    short_new, ann_new = _shorten_long_symbols(new_expr, long_name_cutoff, symbol_names)
    annotations.extend(ann_old)
    annotations.extend(ann_new)
    old_rhs = (
        rf"{{\color{{red}} \stkout{{{_sympy_to_latex(short_old, symbol_names)}}}}}"
    )
    new_rhs = rf"{{\color{{green}} {_sympy_to_latex(short_new, symbol_names)}}}"
    return f"{old_rhs} {new_rhs}", annotations


def _tex_align_block(
    rows: list[tuple[str, sympy.Expr]],
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
    relation: str = "=",
) -> str:
    parts = []
    for lhs, expr in rows:
        short_expr, annotations = _shorten_long_symbols(
            expr, long_name_cutoff, symbol_names
        )
        rhs = _sympy_to_latex(short_expr, symbol_names)
        if annotations:
            # Leading \\ terminates the equation row; subsequent lines are
            # continuation rows in the align* block.
            rhs += "\\\\\n  " + r"&\quad \mathrm{with}"
            for s, lg in annotations:
                rhs += "\\\\\n  " + rf"&\qquad {s} :: {lg}"
        parts.append(f"  {lhs} &{relation} {rhs}")
    body = " \\\\\n".join(parts)
    return f"\\begin{{align*}}\n{body}\n\\end{{align*}}"


def _tex_align_block_diff(
    rows: list[tuple[str, sympy.Expr | None, sympy.Expr | None]],
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> str:
    parts = []
    for lhs, old_expr, new_expr in rows:
        rhs, annotations = _render_diff_rhs(
            old_expr, new_expr, long_name_cutoff, symbol_names
        )
        if annotations:
            rhs += "\\\\\n  " + r"&\quad \mathrm{with}"
            for s, lg in annotations:
                rhs += "\\\\\n  " + rf"&\qquad {s} :: {lg}"
        parts.append(f"  {lhs} &= {rhs}")
    body = " \\\\\n".join(parts)
    return f"\\begin{{align*}}\n{body}\n\\end{{align*}}"


def _tex_dmath_blocks(
    rows: list[tuple[str, sympy.Expr]],
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> str:
    parts = []
    for lhs, expr in rows:
        short_expr, annotations = _shorten_long_symbols(
            expr, long_name_cutoff, symbol_names
        )
        rhs = _sympy_to_latex(short_expr, symbol_names)
        block = f"\\begin{{dmath*}}\n  {lhs} = {rhs}\n\\end{{dmath*}}"
        if annotations:
            block += "\n" + _annotation_block(annotations)
        parts.append(block)
    return "\n".join(parts)


def _tex_dmath_blocks_diff(
    rows: list[tuple[str, sympy.Expr | None, sympy.Expr | None]],
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> str:
    parts = []
    for lhs, old_expr, new_expr in rows:
        rhs, annotations = _render_diff_rhs(
            old_expr, new_expr, long_name_cutoff, symbol_names
        )
        block = f"\\begin{{dmath*}}\n  {lhs} = {rhs}\n\\end{{dmath*}}"
        if annotations:
            block += "\n" + _annotation_block(annotations)
        parts.append(block)
    return "\n".join(parts)


def _tex_math_table2(
    headers: tuple[str, str],
    rows: list[tuple[str, sympy.Expr]],
    label: str,
    short_desc: str,
    long_desc: str,
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> str:
    columns = "|".join(["c"] * 2)
    tab = "    "
    all_annotations: dict[str, str] = {}

    def _render(lhs: str, expr: sympy.Expr) -> str:
        short_expr, annotations = _shorten_long_symbols(
            expr, long_name_cutoff, symbol_names
        )
        all_annotations.update(annotations)
        return rf"{tab} ${lhs}$ & ${_sympy_to_latex(short_expr, symbol_names)}$ \\"

    table = "\n".join(
        [
            r"\begin{longtable}" + f"{{{columns}}}",
            tab + " & ".join(headers) + r" \\",
            tab + r"\hline",
            tab + r"\endhead",
        ]
        + [_render(lhs, expr) for lhs, expr in rows]
        + [
            tab + rf"\caption[{short_desc}]{{{long_desc}}}",
            tab + rf"\label{{table:{label}}}",
            r"\end{longtable}",
        ]
    )
    if all_annotations:
        table += "\n" + _annotation_block(list(all_annotations.items()))
    return table


def _tex_math_table2_diff(
    headers: tuple[str, str],
    rows: list[tuple[str, sympy.Expr | None, sympy.Expr | None]],
    label: str,
    short_desc: str,
    long_desc: str,
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> str:
    columns = "|".join(["c"] * 2)
    tab = "    "
    all_annotations: dict[str, str] = {}

    def _render(
        lhs: str, old_expr: sympy.Expr | None, new_expr: sympy.Expr | None
    ) -> str:
        rhs, annotations = _render_diff_rhs(
            old_expr, new_expr, long_name_cutoff, symbol_names
        )
        all_annotations.update(annotations)
        return rf"{tab} ${lhs}$ & ${rhs}$ \\"

    table = "\n".join(
        [
            r"\begin{longtable}" + f"{{{columns}}}",
            tab + " & ".join(headers) + r" \\",
            tab + r"\hline",
            tab + r"\endhead",
        ]
        + [_render(lhs, old, new) for lhs, old, new in rows]
        + [
            tab + rf"\caption[{short_desc}]{{{long_desc}}}",
            tab + rf"\label{{table:{label}}}",
            r"\end{longtable}",
        ]
    )
    if all_annotations:
        table += "\n" + _annotation_block(list(all_annotations.items()))
    return table


def _ode_rate_names(model: KineticModelBuilder | OdeModelBuilder) -> dict[str, str]:
    """Variable of each synthetic `_ode_diff_eq_rate_name` reaction, by rate name."""
    from mxlpy._ode_builder import OdeModelBuilder

    if not isinstance(model, OdeModelBuilder):
        return {}
    return {_ode_diff_eq_rate_name(k): k for k in model.get_raw_diff_eqs()}


def _display_diffeqs(
    sr: SymbolicRepr, rates: Mapping[str, str]
) -> dict[str, sympy.Expr]:
    """Diff eqs from the reaction fluxes, `OdeModelBuilder` rates written inline.

    The synthetic `_ode_diff_eq_rate_name` reactions are an implementation
    detail of the shared reaction machinery, so for display `dS/dt = f`
    replaces the reaction `_dxdt_S = f` and `dS/dt = 1.0 * _dxdt_S`.
    Term contributions are not included.
    """
    fluxes, _ = sr.all_reactions()
    diffeqs = sr.fan_out({k: v for k, v in fluxes.items() if k not in rates})
    for rate, variable in rates.items():
        diffeqs[variable] += fluxes[rate].fn.expr  # pyright: ignore[reportOperatorIssue]
    return diffeqs


@dataclass
class _CompactRepr:
    """A reduced model with terms and hidden-state blocks kept compact."""

    rsr: ReducedSymbolicRepr
    hidden_states: list[HiddenStatesSummary]
    # LaTeX of the stand-in symbols for block terms and networks
    symbol_names: dict[sympy.Symbol, str]
    # dh/dt of every block with hidden states, by block name
    networks: dict[str, sympy.Symbol]


def _compact_repr(
    model: KineticModelBuilder | OdeModelBuilder,
    *,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]],
) -> _CompactRepr:
    """Reduced model for LaTeX, terms acting through their mechanism.

    User terms are derived quantities, shown with their mechanism on their
    target (`+ t`, `(1 + t)`, or the callable written out). Hidden-state
    blocks are stand-in symbols: `s (W h)_x` on each target and one network
    `NN(u / s_u, h)` per block, without their states, nodes and weights.
    """
    sr = model_to_symbolic_repr(
        model, custom_fns=custom_fns, only_warn=True, events=False
    )
    rsr = sr.reduce()
    if rates := _ode_rate_names(model):
        rsr.reactions = {k: v for k, v in rsr.reactions.items() if k not in rates}
    blocks = model.get_raw_hidden_states(as_copy=False)
    user_terms = model.get_raw_terms()
    if not blocks and not user_terms:
        if rates:
            rsr.diffeqs = _display_diffeqs(sr, rates)
        return _CompactRepr(rsr=rsr, hidden_states=[], symbol_names={}, networks={})

    summaries = [v.summary(k) for k, v in blocks.items()]
    symbol_names: dict[sympy.Symbol, str] = {}
    corrections: dict[str, list[tuple[sympy.Expr, Mechanism]]] = {}
    for k, term in user_terms.items():
        corrections.setdefault(term.target, []).append(
            (sympy.Symbol(k), term.mechanism)
        )
    networks: dict[str, sympy.Symbol] = {}
    for summary in summaries:
        for target in summary.targets:
            sym = sympy.Symbol(f"__hidden_states_{summary.name}_{target}")
            symbol_names[sym] = _hidden_states_term_tex(summary, target)
            corrections.setdefault(target, []).append((sym, summary.mechanism))
        if summary.n_hidden > 0:
            sym = sympy.Symbol(f"__hidden_states_{summary.name}")
            symbol_names[sym] = _hidden_states_rhs_tex(summary)
            networks[summary.name] = sym

    hidden = {h for b in summaries for h in b.states}
    weights = set(model.get_weight_names())
    lowered = set(model._hidden_state_nodes()) | set(model._all_terms())  # noqa: SLF001
    derived: dict[str, SymbolicDerived | SymbolicReadout | SymbolicFn] = {
        k: v for k, v in rsr.derived.items() if k not in lowered
    }
    for k, term in user_terms.items():
        derived[k] = _fn_to_symbolic_repr(
            k, term.fn, term.args, only_warn=True, custom_fns=custom_fns
        )

    def _corrected(name: str, expr: sympy.Expr) -> sympy.Expr:
        return _apply_corrections(expr, corrections.get(name, []), origin=name)

    reactions = {
        k: SymbolicFn(fn_name=v.fn_name, expr=_corrected(k, v.expr), args=v.args)
        if k in corrections
        else v
        for k, v in cast(dict[str, SymbolicFn], rsr.reactions).items()
    }
    diffeqs = {
        k: _corrected(k, v)
        for k, v in _display_diffeqs(sr, rates).items()
        if k not in hidden
    }
    return _CompactRepr(
        rsr=ReducedSymbolicRepr(
            variables={k: v for k, v in rsr.variables.items() if k not in hidden},
            parameters={k: v for k, v in rsr.parameters.items() if k not in weights},
            derived=derived,
            reactions=cast(dict[str, SymbolicReaction], reactions),
            diffeqs=diffeqs,
        ),
        hidden_states=summaries,
        symbol_names=symbol_names,
        networks=networks,
    )


def _diff_eq_exprs(compact: _CompactRepr) -> dict[str, sympy.Expr]:
    """Diff eqs and block networks by their LaTeX left-hand side."""
    out: dict[str, sympy.Expr] = {
        _tex_lhs(_math_name(k)): v for k, v in compact.rsr.diffeqs.items()
    }
    for b in compact.hidden_states:
        if (network := compact.networks.get(b.name)) is not None:
            out[_hidden_states_lhs_tex(b)] = network
    return out


def _with_block_tables(section: str, blocks: list[HiddenStatesSummary]) -> str:
    """`section` followed by the table of every hidden-state block."""
    return "\n\n".join(
        [i for i in (section, *map(_hidden_states_table_tex, blocks)) if i]
    )


_TEX_EVENTS_INTRO = (
    "An event fires when its trigger becomes true. Its assignments are then "
    "executed, after the delay if one is given. Events executing at the same "
    "time run in order of descending priority, events without a priority "
    "last, ties in declaration order. Unless stated otherwise, an event fires "
    "on every trigger, but not at the initial time, the assigned values are "
    "computed at trigger time, and a pending execution is kept when the "
    "trigger becomes false again."
)


def _tex_event_trigger(
    ev: SymbolicEvent, symbol_names: dict[sympy.Symbol, str]
) -> list[tuple[str, str]]:
    """Trigger items: the condition, else the crossing of the root function."""
    root = ev.trigger.expr
    if ev.direction == "both":
        items = [
            (
                "Trigger",
                (
                    f"${_sympy_to_latex(root, symbol_names)}$ crosses $0$ in "
                    "either direction"
                ),
            )
        ]
        if ev.condition is not None:
            cond = _sympy_to_latex(ev.condition.expr, symbol_names)
            items.append(("Condition", f"${cond}$"))
        return items
    if ev.condition is not None:
        cond = ev.condition.expr
    elif ev.direction == "rising":
        cond = sympy.StrictGreaterThan(root, 0, evaluate=False)
    else:
        cond = sympy.StrictLessThan(root, 0, evaluate=False)
    return [("Trigger", f"${_sympy_to_latex(cond, symbol_names)}$")]


def _tex_number_or_fn(
    el: float | SymbolicFn, symbol_names: dict[sympy.Symbol, str]
) -> str:
    expr = el.expr if isinstance(el, SymbolicFn) else sympy.Float(el)
    return f"${_sympy_to_latex(expr, symbol_names)}$"


def _tex_event(
    ev: SymbolicEvent,
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> str:
    """One event as a description list (SBML2LaTeX style)."""
    items = _tex_event_trigger(ev, symbol_names)
    items.append(
        (
            "Assignments",
            _tex_align_block(
                [(_math_name(k), v.expr) for k, v in ev.assignments.items()],
                long_name_cutoff=long_name_cutoff,
                symbol_names=symbol_names,
                relation=":=",
            ),
        )
    )
    if isinstance(ev.delay, SymbolicFn) or ev.delay != 0:
        items.append(("Delay", _tex_number_or_fn(ev.delay, symbol_names)))
    if ev.priority is not None:
        items.append(("Priority", _tex_number_or_fn(ev.priority, symbol_names)))
    notes = [
        text
        for flag, text in (
            (ev.once, "Fires only once."),
            (
                ev.fire_at_initial_time,
                "Fires at the initial time if the trigger holds there.",
            ),
            (
                ev.values_at == "execution",
                "The assigned values are computed at execution time.",
            ),
            (
                not ev.persistent_trigger,
                (
                    "A pending execution is cancelled when the trigger becomes "
                    "false before it executes."
                ),
            ),
        )
        if flag
    ]
    if notes:
        items.append(("Notes", " ".join(notes)))
    body = "\n".join(rf"  \item[{label}] {content}" for label, content in items)
    return f"\\begin{{description}}\n{body}\n\\end{{description}}"


def _tex_events(
    events: dict[str, SymbolicEvent],
    long_name_cutoff: int,
    symbol_names: dict[sympy.Symbol, str],
) -> str:
    """Events section: the semantics, then every event."""
    if not events:
        return ""
    return "\n\n".join(
        [
            _TEX_EVENTS_INTRO,
            *(
                rf"\subsubsection*{{\texttt{{{valid_tex_identifier(k)}}}}}"
                f"\n{_tex_event(ev, long_name_cutoff, symbol_names)}"
                for k, ev in events.items()
            ),
        ]
    )


@dataclass
class LatexCodegen:
    """Generated code split into four sections ready for emission.

    Hidden-state blocks are one network equation each, among the diff eqs,
    followed by a table of their structure. Events are their own section
    (`as_events`), part of `full` and `generate_latex_document`.
    """

    parameters: list[tuple[str, sympy.Expr]]
    variables: list[tuple[str, sympy.Expr]]
    derived: list[tuple[str, sympy.Expr]]
    reactions: list[tuple[str, sympy.Expr]]
    diff_eqs: list[tuple[str, sympy.Expr]]
    long_name_cutoff: int
    symbol_names: dict[sympy.Symbol, str]
    hidden_states: list[HiddenStatesSummary] = field(default_factory=list)
    events: dict[str, SymbolicEvent] = field(default_factory=dict)

    def full(self) -> str:
        return "\n\n".join(
            i for i in (*self.as_default(), self.as_events()) if len(i) > 0
        )

    def as_events(self) -> str:
        """The events with their semantics, empty without events."""
        return _tex_events(
            self.events,
            long_name_cutoff=self.long_name_cutoff,
            symbol_names=self.symbol_names,
        )

    def _with_tables(
        self, sections: tuple[str, str, str, str, str]
    ) -> tuple[str, str, str, str, str]:
        *rest, diff_eqs = sections
        return (*rest, _with_block_tables(diff_eqs, self.hidden_states))  # type: ignore[return-value]

    def as_default(self) -> tuple[str, str, str, str, str]:
        """Parameter and variable tables, equations and the block tables."""
        return self._with_tables(self._as_default())

    def as_aligned(self) -> tuple[str, str, str, str, str]:
        """All sections as `align*` blocks, and the block tables."""
        return self._with_tables(self._as_aligned())

    def as_tables(self) -> tuple[str, str, str, str, str]:
        """All sections as tables, and the block tables."""
        return self._with_tables(self._as_tables())

    def _as_default(self) -> tuple[str, str, str, str, str]:
        return (
            _tex_math_table2(
                headers=("Parameter name", "Parameter value"),
                rows=[(k, v) for k, v in sorted(self.parameters)],
                label="model-pars",
                short_desc="Model parameters",
                long_desc="Model parameters",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.parameters) > 0
            else "",
            _tex_math_table2(
                headers=("Model name", "Initial concentration"),
                rows=[(k, v) for k, v in self.variables],
                label="model-vars",
                short_desc="Model variables",
                long_desc="Model variables",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.variables) > 0
            else "",
            _tex_dmath_blocks(
                self.derived,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.derived) > 0
            else "",
            _tex_dmath_blocks(
                self.reactions,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.reactions) > 0
            else "",
            _tex_align_block(
                self.diff_eqs,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.diff_eqs) > 0
            else "",
        )

    def _as_aligned(self) -> tuple[str, str, str, str, str]:
        return (
            _tex_align_block(
                self.parameters,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block(
                self.variables,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block(
                self.derived,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block(
                self.reactions,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block(
                self.diff_eqs,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
        )

    def _as_tables(self) -> tuple[str, str, str, str, str]:
        return (
            _tex_math_table2(
                headers=("Parameter name", "Parameter value"),
                rows=[(k, v) for k, v in sorted(self.parameters)],
                label="model-pars",
                short_desc="Model parameters",
                long_desc="Model parameters",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.parameters) > 0
            else "",
            _tex_math_table2(
                headers=("Model name", "Initial concentration"),
                rows=[(k, v) for k, v in self.variables],
                label="model-vars",
                short_desc="Model variables",
                long_desc="Model variables",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.variables) > 0
            else "",
            _tex_math_table2(
                headers=("Name", "Derived"),
                rows=[(k, v) for k, v in sorted(self.derived)],
                label="model-der",
                short_desc="Model parameters",
                long_desc="Model parameters",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.derived) > 0
            else "",
            _tex_math_table2(
                headers=("Name", "Reaction"),
                rows=[(k, v) for k, v in sorted(self.reactions)],
                label="model-rxn",
                short_desc="Model parameters",
                long_desc="Model parameters",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.reactions) > 0
            else "",
            _tex_math_table2(
                headers=("Lhs", "Rhs"),
                rows=[(k, v) for k, v in sorted(self.diff_eqs)],
                label="model-eqs",
                short_desc="Model parameters",
                long_desc="Model parameters",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if len(self.diff_eqs) > 0
            else "",
        )


def generate_model_code_latex(
    model: KineticModelBuilder | OdeModelBuilder,
    *,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
    gls: dict[str, str] | None = None,
    long_name_cutoff: int = 20,
) -> LatexCodegen:
    r"""Transform the model into LaTeX equations.

    Unlike the other ``generate_model_code_*`` functions, this does not
    produce executable code. The ``model`` field contains the full ODE
    system, ``derived`` contains the computed quantities, and ``inits``
    contains the initial conditions - each as a LaTeX ``align*`` block.

    Parameters
    ----------
    model
        Model to generate equations for.
    custom_fns
        Custom sympy expressions to substitute for named model functions.
    gls
        Optional mapping of model component names to custom LaTeX strings,
        e.g. ``{"km": r"K_m", "vmax": r"V_{\mathrm{max}}"}``.
    long_name_cutoff
        Symbol names with this many characters or more are replaced by short
        stand-ins (``x_0``, ``x_1``, …) in the equation body and annotated
        with a ``where`` clause.  Symbols already renamed via *gls* are
        never shortened.

    Returns
    -------
    LatexCodegen
        Structured LaTeX for parameters, variables, derived quantities,
        reactions, differential equations and events.

    """
    symbol_names: dict[sympy.Symbol, str] = (
        {} if gls is None else {sympy.Symbol(orig): tex for orig, tex in gls.items()}
    )

    _custom = {} if custom_fns is None else custom_fns
    compact = _compact_repr(model, custom_fns=_custom)
    rsr = compact.rsr
    networks = [
        (_hidden_states_lhs_tex(b), compact.networks[b.name])
        for b in compact.hidden_states
        if b.name in compact.networks
    ]

    return LatexCodegen(
        variables=[
            (
                _math_name(k),
                expr.expr if isinstance(expr := v.value, SymbolicFn) else expr,
            )
            for k, v in rsr.variables.items()
        ],
        parameters=[
            (
                _math_name(k),
                expr.expr if isinstance(expr := v.value, SymbolicFn) else expr,
            )
            for k, v in rsr.parameters.items()
        ],
        derived=[
            (
                _math_name(k),
                expr.expr if isinstance(expr := der, SymbolicFn) else expr.fn.expr,
            )
            for k, der in rsr.derived.items()
        ],
        reactions=[(_math_name(k), rxn.expr) for k, rxn in rsr.reactions.items()],
        diff_eqs=[(_tex_lhs(_math_name(k)), eq) for k, eq in rsr.diffeqs.items()]
        + networks,
        long_name_cutoff=long_name_cutoff,
        symbol_names=compact.symbol_names | symbol_names,
        hidden_states=compact.hidden_states,
        events=_events_to_symbolic_repr(
            cast("KineticModelBuilder", model), only_warn=True, custom_fns=_custom
        )
        if _event_names(model)
        else {},
    )


@dataclass
class DiffLatexCodegen:
    """Diff of two models as LaTeX, split into five sections ready for emission."""

    parameters: list[tuple[str, sympy.Expr | None, sympy.Expr | None]]
    variables: list[tuple[str, sympy.Expr | None, sympy.Expr | None]]
    derived: list[tuple[str, sympy.Expr | None, sympy.Expr | None]]
    reactions: list[tuple[str, sympy.Expr | None, sympy.Expr | None]]
    diff_eqs: list[tuple[str, sympy.Expr | None, sympy.Expr | None]]
    long_name_cutoff: int
    symbol_names: dict[sympy.Symbol, str]
    # Blocks of the new model, only the changed ones with `only_changes`
    hidden_states: list[HiddenStatesSummary] = field(default_factory=list)

    def full(self) -> str:
        return "\n\n".join(i for i in self.as_default() if len(i) > 0)

    def _with_tables(
        self, sections: tuple[str, str, str, str, str]
    ) -> tuple[str, str, str, str, str]:
        *rest, diff_eqs = sections
        return (*rest, _with_block_tables(diff_eqs, self.hidden_states))  # type: ignore[return-value]

    def as_default(self) -> tuple[str, str, str, str, str]:
        """Parameter and variable tables, equations and the block tables."""
        return self._with_tables(self._as_default())

    def as_aligned(self) -> tuple[str, str, str, str, str]:
        """All sections as `align*` blocks, and the block tables."""
        return self._with_tables(self._as_aligned())

    def as_tables(self) -> tuple[str, str, str, str, str]:
        """All sections as tables, and the block tables."""
        return self._with_tables(self._as_tables())

    def _as_default(self) -> tuple[str, str, str, str, str]:
        return (
            _tex_math_table2_diff(
                headers=("Parameter name", "Parameter value"),
                rows=sorted(self.parameters, key=lambda x: x[0]),
                label="model-pars",
                short_desc="Model parameters",
                long_desc="Model parameters",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.parameters
            else "",
            _tex_math_table2_diff(
                headers=("Model name", "Initial concentration"),
                rows=self.variables,
                label="model-vars",
                short_desc="Model variables",
                long_desc="Model variables",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.variables
            else "",
            _tex_dmath_blocks_diff(
                self.derived,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.derived
            else "",
            _tex_dmath_blocks_diff(
                self.reactions,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.reactions
            else "",
            _tex_align_block_diff(
                self.diff_eqs,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.diff_eqs
            else "",
        )

    def _as_aligned(self) -> tuple[str, str, str, str, str]:
        return (
            _tex_align_block_diff(
                self.parameters,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block_diff(
                self.variables,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block_diff(
                self.derived,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block_diff(
                self.reactions,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
            _tex_align_block_diff(
                self.diff_eqs,
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            ),
        )

    def _as_tables(self) -> tuple[str, str, str, str, str]:
        return (
            _tex_math_table2_diff(
                headers=("Parameter name", "Parameter value"),
                rows=sorted(self.parameters, key=lambda x: x[0]),
                label="model-pars",
                short_desc="Model parameters",
                long_desc="Model parameters",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.parameters
            else "",
            _tex_math_table2_diff(
                headers=("Model name", "Initial concentration"),
                rows=self.variables,
                label="model-vars",
                short_desc="Model variables",
                long_desc="Model variables",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.variables
            else "",
            _tex_math_table2_diff(
                headers=("Name", "Derived"),
                rows=sorted(self.derived, key=lambda x: x[0]),
                label="model-der",
                short_desc="Model derived",
                long_desc="Model derived",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.derived
            else "",
            _tex_math_table2_diff(
                headers=("Name", "Reaction"),
                rows=sorted(self.reactions, key=lambda x: x[0]),
                label="model-rxn",
                short_desc="Model reactions",
                long_desc="Model reactions",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.reactions
            else "",
            _tex_math_table2_diff(
                headers=("Lhs", "Rhs"),
                rows=sorted(self.diff_eqs, key=lambda x: x[0]),
                label="model-eqs",
                short_desc="Model equations",
                long_desc="Model equations",
                long_name_cutoff=self.long_name_cutoff,
                symbol_names=self.symbol_names,
            )
            if self.diff_eqs
            else "",
        )


def generate_latex_diff(
    old: KineticModelBuilder | OdeModelBuilder,
    new: KineticModelBuilder | OdeModelBuilder,
    *,
    only_changes: bool = False,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
    gls: dict[str, str] | None = None,
    long_name_cutoff: int = 20,
) -> DiffLatexCodegen:
    r"""Generate a LaTeX diff between two models.

    Removals are shown in red with strikethrough (``\sout``), additions in
    green. Events are not compared: they are omitted, with a warning.  Requires ``ulem`` and ``xcolor`` in the document preamble (both
    are included by :func:`generate_latex_document`).

    Parameters
    ----------
    old
        The baseline model.
    new
        The updated model.
    only_changes
        When ``True`` emit only rows that differ between the two models
        (additions, removals, and modifications).  When ``False`` (default)
        emit every row and highlight only the changed ones.
    custom_fns
        Custom sympy expressions to substitute for named model functions.
    gls
        Optional mapping of component names to custom LaTeX strings.
    long_name_cutoff
        Symbol names with this many characters or more are replaced by short
        stand-ins and annotated with a ``where`` clause.

    Returns
    -------
    DiffLatexCodegen
        Structured diff LaTeX for parameters, variables, derived quantities,
        reactions, and differential equations.

    """
    symbol_names: dict[sympy.Symbol, str] = (
        {} if gls is None else {sympy.Symbol(orig): tex for orig, tex in gls.items()}
    )
    _custom = {} if custom_fns is None else custom_fns

    _warn_events_omitted(old, "LaTeX diff")
    _warn_events_omitted(new, "LaTeX diff")
    old_compact = _compact_repr(old, custom_fns=_custom)
    new_compact = _compact_repr(new, custom_fns=_custom)
    old_rsr, new_rsr = old_compact.rsr, new_compact.rsr

    def _build_rows(
        old_items: dict[str, sympy.Expr],
        new_items: dict[str, sympy.Expr],
        get_lhs: Callable[[str], str],
    ) -> list[tuple[str, sympy.Expr | None, sympy.Expr | None]]:
        rows: list[tuple[str, sympy.Expr | None, sympy.Expr | None]] = []
        for k, new_expr in new_items.items():
            old_expr = old_items.get(k)
            if old_expr is None:
                rows.append((get_lhs(k), None, new_expr))
            elif old_expr == new_expr:
                if not only_changes:
                    rows.append((get_lhs(k), old_expr, new_expr))
            else:
                rows.append((get_lhs(k), old_expr, new_expr))
        for k, old_expr in old_items.items():
            if k not in new_items:
                rows.append((get_lhs(k), old_expr, None))
        return rows

    def _var_exprs(
        items: dict[str, SymbolicVariable],
    ) -> dict[str, sympy.Expr]:
        return {
            k: v.value.expr if isinstance(v.value, SymbolicFn) else v.value
            for k, v in items.items()
        }

    def _par_exprs(
        items: dict[str, SymbolicParameter],
    ) -> dict[str, sympy.Expr]:
        return {
            k: v.value.expr if isinstance(v.value, SymbolicFn) else v.value
            for k, v in items.items()
        }

    def _fn_exprs(
        items: Mapping[
            str, SymbolicDerived | SymbolicReadout | SymbolicReaction | SymbolicFn
        ],
    ) -> dict[str, sympy.Expr]:
        # Reduced reactions and surrogate outputs are bare functions
        return {
            k: v.expr if isinstance(v, SymbolicFn) else v.fn.expr
            for k, v in items.items()
        }

    return DiffLatexCodegen(
        parameters=_build_rows(
            _par_exprs(old_rsr.parameters),
            _par_exprs(new_rsr.parameters),
            _math_name,
        ),
        variables=_build_rows(
            _var_exprs(old_rsr.variables),
            _var_exprs(new_rsr.variables),
            _math_name,
        ),
        derived=_build_rows(
            _fn_exprs(old_rsr.derived),
            _fn_exprs(new_rsr.derived),
            _math_name,
        ),
        reactions=_build_rows(
            _fn_exprs(old_rsr.reactions),
            _fn_exprs(new_rsr.reactions),
            _math_name,
        ),
        diff_eqs=_build_rows(
            _diff_eq_exprs(old_compact),
            _diff_eq_exprs(new_compact),
            lambda k: k,
        ),
        long_name_cutoff=long_name_cutoff,
        symbol_names=old_compact.symbol_names | new_compact.symbol_names | symbol_names,
        hidden_states=[
            b
            for b in new_compact.hidden_states
            if not only_changes or b not in old_compact.hidden_states
        ],
    )


def generate_latex_document(
    latex: LatexCodegen | DiffLatexCodegen,
    author: str = "mxlpy",
    title: str = "Model construction",
) -> str:
    headers = (
        "Parameters",
        "Variables",
        "Derived",
        "Reactions",
        "Differential Equations",
    )
    sections: list[tuple[str, str]] = list(
        zip(headers, latex.as_default(), strict=True)
    )
    if isinstance(latex, LatexCodegen):
        sections.append(("Events", latex.as_events()))
    content = _tex_list_as_sections(sections)
    return "\n".join(
        (
            r"\documentclass[fleqn]{article}",
            r"\usepackage[english]{babel}",
            r"\usepackage[a4paper,top=2cm,bottom=2cm,left=2cm,right=2cm,marginparwidth=1.75cm]{geometry}",
            r"\usepackage{amsmath, amssymb, array, booktabs,",
            r"            breqn, caption, longtable, mathtools, placeins,",
            r"            ragged2e, tabularx, titlesec, titling, ulem, xcolor}",
            r"\newcommand{\stkout}[1]{\ifmmode\text{\sout{\ensuremath{#1}}}\else\sout{#1}\fi}",
            r"\newcommand{\sectionbreak}{\clearpage}",
            r"\setlength{\parindent}{0pt}",
            r"\allowdisplaybreaks",
            r"",
            rf"\title{{{title}}}",
            r"\date{} % clear date",
            rf"\author{{{author}}}",
            r"\begin{document}",
            r"\maketitle",
            rf"{content}",
            r"\end{document}",
        )
    )
