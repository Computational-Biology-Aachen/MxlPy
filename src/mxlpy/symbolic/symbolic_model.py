# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Conversions into symbolic representation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import sympy
from wadler_lindig import pformat

from mxlpy.meta._via_sym_repr import (
    SymbolicDerived,
    SymbolicReaction,
    SymbolicReadout,
    _get_dependencies_and_leaves,
    _get_order,
    _warn_events_omitted,
    model_to_symbolic_repr,
)
from mxlpy.symbolic._derivatives import partial_derivatives

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy._kinetic_builder import KineticModelBuilder

__all__ = [
    "SymbolicModel",
    "to_symbolic_model",
]


@dataclass
class SymbolicModel:
    """Symbolic model.

    Attributes
    ----------
    variables
        Variable symbols. `eqs[i]` is the diff eq of the i-th variable
    parameters
        Parameter symbols
    external
        Symbols of model data
    eqs
        Right-hand side of every variable, in the order of `variables`
    initial_conditions
        Initial values of the variables
    parameter_values
        Values of the parameters
    intermediates
        Derived quantities and reactions the `eqs` still refer to by name, in
        evaluation order. Each expression only depends on variables,
        parameters, data, time and earlier intermediates. Empty for a fully
        expanded model, see `expanded`

    """

    variables: dict[str, sympy.Symbol]
    parameters: dict[str, sympy.Symbol]
    external: dict[str, sympy.Symbol]
    eqs: list[sympy.Expr]
    initial_conditions: dict[str, float]
    parameter_values: dict[str, float]
    intermediates: dict[str, sympy.Expr] = field(default_factory=dict)

    def __repr__(self) -> str:
        return pformat(self)

    def substitute_intermediates[T: (sympy.Basic, sympy.MatrixBase)](
        self, expr: T
    ) -> T:
        """Substitute all intermediates into `expr`, e.g. a `jacobian`.

        The result can grow exponentially with the nesting depth of the
        intermediates, e.g. for hidden-state blocks with several layers.
        """
        if not self.intermediates:
            return expr
        values: dict[sympy.Basic, sympy.Basic] = {}
        for name, value in self.intermediates.items():
            values[sympy.Symbol(name)] = value.xreplace(values)
        # Every value is already fully expanded, so one simultaneous structural
        # pass suffices, unlike subs, which re-walks the growing expression
        # once per key.
        return cast(T, expr.xreplace(values))

    def expanded(self) -> SymbolicModel:
        """Model with all intermediates substituted, giving closed-form `eqs`."""
        if not self.intermediates:
            return self
        eqs = self.substitute_intermediates(sympy.Tuple(*self.eqs)).args
        return replace(self, eqs=cast(list[sympy.Expr], list(eqs)), intermediates={})

    def jacobian(self, wrt: Sequence[sympy.Symbol] | None = None) -> sympy.Matrix:
        """Jacobian of `eqs` w.r.t. `wrt`, by default the variables.

        Propagates the derivatives through the intermediates with the chain
        rule, so the result may refer to intermediates. Substituting them
        (see `expanded`) gives the Jacobian of the expanded model. Partial
        derivatives are taken as in the compiled Jacobians, e.g. `k * S ** n`
        has finite derivatives at `S = 0` (see
        `mxlpy.symbolic._derivatives.partial_derivatives`).

        Parameters
        ----------
        wrt
            Symbols of variables and / or parameters to differentiate with
            respect to, e.g. `list(sym.parameters.values())` for the
            parameter sensitivities of the rhs

        Returns
        -------
        sympy.Matrix
            (len(eqs), len(wrt)) Jacobian

        Raises
        ------
        ValueError
            If `wrt` contains an intermediate

        """
        cols = list(self.variables.values()) if wrt is None else list(wrt)
        names = {sympy.Symbol(k) for k in self.intermediates}
        if bad := [str(s) for s in cols if s in names]:
            msg = f"Can't differentiate w.r.t. intermediates {bad}"
            raise ValueError(msg)

        # symbol -> {column: d symbol / d cols[column]}
        grad: dict[sympy.Basic, dict[int, sympy.Expr]] = {
            s: {k: sympy.Integer(1)} for k, s in enumerate(cols)
        }

        def gradient(expr: sympy.Expr) -> dict[int, sympy.Expr]:
            out: dict[int, sympy.Expr] = {}
            args = [s for s in expr.free_symbols & grad.keys() if grad[s]]
            partials = partial_derivatives(expr, cast(list[sympy.Symbol], args))
            for arg, partial in zip(args, partials, strict=True):
                if partial == 0:
                    continue
                for k, dk in grad[arg].items():
                    out[k] = out.get(k, sympy.Integer(0)) + partial * dk
            return out

        for name, expr in self.intermediates.items():
            grad[sympy.Symbol(name)] = gradient(expr)

        jac = sympy.zeros(len(self.eqs), len(cols))
        for i, eq in enumerate(self.eqs):
            for k, dk in gradient(eq).items():
                jac[i, k] = dk
        return jac


def to_symbolic_model(
    model: KineticModelBuilder,
    *,
    expand: bool = True,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> SymbolicModel:
    """Convert model into symbolic representation.

    Parameters
    ----------
    model
        Model to convert
    expand
        Substitute every derived quantity and reaction into the diff eqs, so
        they only depend on variables, parameters, data and time. Otherwise
        they are kept as `SymbolicModel.intermediates`, which keeps the
        expressions linear in the model size, e.g. for hidden-state blocks
        with several layers, whose expanded form grows exponentially with
        their depth
    custom_fns
        Sympy expressions to substitute for functions that cannot be parsed
        from source.

    Returns
    -------
    SymbolicModel
        Symbolic representation with sympy variables, parameters and equations

    """
    _warn_events_omitted(model, "symbolic model")
    sr = model_to_symbolic_repr(
        model,
        only_warn=False,
        custom_fns={} if custom_fns is None else custom_fns,
        events=False,
    )
    rsr = sr.reduce()

    var_names = model.get_variable_names()
    initial_conditions = model.get_initial_conditions()
    parameter_values = model.get_addressable_values()

    variables = {k: sympy.Symbol(k) for k in var_names}
    parameters = {k: sympy.Symbol(k) for k in parameter_values}
    data = {k: sympy.Symbol(k) for k in model._data}  # noqa: SLF001

    # Every derived/reaction/surrogate expression only refers to its own
    # immediate arguments (by name), so walking the components in dependency
    # order gives the intermediates in evaluation order.
    diff_eq_symbols = {
        s.name
        for expr in rsr.diffeqs.values()
        for s in expr.free_symbols
        if isinstance(s, sympy.Symbol)
    }
    deps = _get_dependencies_and_leaves(model, diff_eq_symbols)
    intermediates: dict[str, sympy.Expr] = {}

    def _add(name: str) -> None:
        fn = rsr.derived.get(name) or rsr.reactions.get(name)
        if fn is None:
            return
        if isinstance(fn, (SymbolicDerived, SymbolicReaction, SymbolicReadout)):
            fn = fn.fn
        intermediates[name] = fn.expr

    for name in _get_order(model):
        if name in variables or name in parameters:
            continue
        if (srg := sr.surrogates.get(name)) is not None:
            for output in srg.outputs:
                if output in deps:
                    _add(output)
            continue
        if name in deps:
            _add(name)

    sym = SymbolicModel(
        variables=variables,
        parameters=parameters,
        external=data,
        eqs=[rsr.diffeqs[name] for name in var_names],
        initial_conditions={k: initial_conditions[k] for k in var_names},
        parameter_values=parameter_values,
        intermediates=intermediates,
    )
    return sym.expanded() if expand else sym
