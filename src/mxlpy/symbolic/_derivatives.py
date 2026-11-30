# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Symbolic partial derivatives that stay finite where sympy's aren't."""

from __future__ import annotations

from typing import Any, cast

import sympy

__all__ = ["partial_derivatives", "piecewise_extrema"]


def piecewise_extrema(expr: Any) -> Any:
    """Abs, Max and Min as Piecewise, whose derivatives the codegen can compile.

    Differentiating them directly gives Heaviside and, for symbols that aren't
    declared real, re / im terms.
    """
    if not isinstance(expr, sympy.Basic) or not expr.has(
        sympy.Abs, sympy.Max, sympy.Min
    ):
        return expr
    expr = expr.replace(
        lambda e: isinstance(e, sympy.Abs),
        lambda e: sympy.Piecewise((e.args[0], e.args[0] >= 0), (-e.args[0], True)),
    )
    for cls, cmp in ((sympy.Max, sympy.Ge), (sympy.Min, sympy.Le)):

        def nested(e: Any, cmp: Any = cmp) -> Any:
            first, *rest = e.args
            out = first
            for arg in rest:
                out = sympy.Piecewise((out, cmp(out, arg)), (arg, True))
            return out

        expr = expr.replace(lambda e, cls=cls: isinstance(e, cls), nested)
    return expr


class _Pow(sympy.Function):
    """`base ** exponent` with derivatives that stay finite at `base = 0`.

    sympy differentiates `a ** n` w.r.t. `n` to `a ** n * log(a)`, which is
    `0 * -inf = nan` at `a = 0`, and w.r.t. `a` to `n * a ** n / a`, `0 / 0`
    there. Their limits for `n > 0` are 0 and `n * a ** (n - 1)`.
    """

    nargs = 2

    def fdiff(self, argindex: int = 1) -> sympy.Expr:
        """Derivative w.r.t. the base (1) or the exponent (2)."""
        a, n = cast(tuple[sympy.Expr, sympy.Expr], self.args)
        if argindex == 1:
            return cast(sympy.Expr, n * a ** (n - 1))
        at_zero = cast(Any, sympy.Eq(a, 0)) & (n > 0)
        return cast(
            sympy.Expr,
            sympy.Piecewise((0, at_zero), (a**n * sympy.log(a), True)),
        )


def partial_derivatives(expr: Any, symbols: list[sympy.Symbol]) -> list[Any]:
    """Partial derivatives of `expr` w.r.t. each of `symbols`, for compiling.

    Abs, Max and Min become Piecewise (see `piecewise_extrema`), and powers
    with a symbolic exponent are differentiated zero-safely (see `_Pow`), so
    e.g. `k * S ** n` has finite derivatives at `S = 0`. Other expressions
    differentiate as with sympy.
    """
    if not isinstance(expr, sympy.Basic):
        return [sympy.Integer(0) for _ in symbols]
    expr = piecewise_extrema(expr)
    if not any(map(_needs_guard, expr.atoms(sympy.Pow))):
        return [expr.diff(s) for s in symbols]
    guarded = expr.replace(_needs_guard, lambda e: _Pow(*e.args))
    unguard = (lambda e: isinstance(e, _Pow), lambda e: sympy.Pow(*e.args))
    return [guarded.diff(s).replace(*unguard) for s in symbols]


def _needs_guard(e: Any) -> bool:
    """Whether `e` is a power whose derivatives can be NaN at a zero base."""
    return (
        isinstance(e, sympy.Pow)
        and not e.exp.is_Number
        and not (e.base.is_Number and e.base.is_positive)
    )
