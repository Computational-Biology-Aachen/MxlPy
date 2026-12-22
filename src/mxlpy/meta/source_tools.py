# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Tools for working with python source files."""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import logging
import math
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import dill
import numpy as np
import sympy
from wadler_lindig import pformat

from mxlpy.meta.array_fns import array_fn_from_call, is_array_fn

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from sympy.core.function import Function


class ExtractedSource(NamedTuple):
    """Result of extracting function source with dependencies.

    Attributes
    ----------
    main_source
        Source code of the primary function
    imports
        Set of import statements needed (e.g., "import numpy as np")
    dependencies
        Dict mapping function names to their source code
    """

    main_source: str
    imports: set[str]
    dependencies: dict[str, str]


__all__ = [
    "Context",
    "ExtractedSource",
    "KNOWN_CONSTANTS",
    "KNOWN_FNS",
    "PARSE_ERROR",
    "fn_to_source",
    "fn_to_sympy_expr",
    "fn_to_sympy_exprs",
    "get_fn_ast",
    "get_fn_source",
    "replace_symbols",
]

_LOGGER = logging.getLogger(__name__)
PARSE_ERROR = sympy.Symbol("ERROR")


def _sympy_max(*args: sympy.Expr) -> sympy.Expr:
    # Simplifying a Max/Min compares its arguments symbolically, which is slow
    # for large ones; codegen handles the unsimplified form just as well.
    return sympy.Max(*args, evaluate=all(sympy.sympify(a).is_number for a in args))


def _sympy_min(*args: sympy.Expr) -> sympy.Expr:
    return sympy.Min(*args, evaluate=all(sympy.sympify(a).is_number for a in args))


def _sympy_log10(x: sympy.Expr) -> Function:
    return sympy.log(x, 10)  # type: ignore


def _sympy_log2(x: sympy.Expr) -> Function:
    return sympy.log(x, 2)  # type: ignore


def _sympy_log1p(x: sympy.Expr) -> sympy.Expr:
    return sympy.log(1 + x)  # type: ignore


def _sympy_exp2(x: sympy.Expr) -> sympy.Expr:
    return sympy.Pow(2, x)  # type: ignore


def _sympy_expm1(x: sympy.Expr) -> sympy.Expr:
    return sympy.exp(x) - 1  # type: ignore


def _sympy_degrees(x: sympy.Expr) -> sympy.Expr:
    return x * 180 / sympy.pi  # type: ignore


def _sympy_hypot(x: sympy.Expr, y: sympy.Expr) -> sympy.Expr:
    return sympy.sqrt(x**2 + y**2)  # type: ignore


def _sympy_isqrt(x: sympy.Expr) -> sympy.Expr:
    return sympy.floor(sympy.sqrt(x))


def _sympy_ldexp(x: sympy.Expr, i: sympy.Expr) -> sympy.Expr:
    return x * sympy.Pow(2, i)  # type: ignore


def _sympy_copysign(x: sympy.Expr, y: sympy.Expr) -> sympy.Expr:
    return sympy.Abs(x) * sympy.sign(y)  # type: ignore


def _sympy_perm(n: sympy.Expr, k: sympy.Expr) -> sympy.Expr:
    return sympy.FallingFactorial(n, k)  # type: ignore


def _sympy_square(x: sympy.Expr) -> sympy.Expr:
    return sympy.Pow(x, 2)


def _sympy_subtract(x: sympy.Expr, y: sympy.Expr) -> sympy.Expr:
    return x - y  # type: ignore


def _sympy_true_divide(x: sympy.Expr, y: sympy.Expr) -> sympy.Expr:
    return x / y  # type: ignore


def _sympy_positive(x: sympy.Expr) -> sympy.Expr:
    return x


def _sympy_trunc(x: sympy.Expr) -> sympy.Expr:
    # sympy.trunc is polynomial coefficient truncation, not rounding towards zero
    return sympy.sign(x) * sympy.floor(sympy.Abs(x))  # type: ignore


def _sympy_fmod(x: sympy.Expr, y: sympy.Expr) -> sympy.Expr:
    # sympy.Mod is floored (sign of y); math.fmod is truncated (sign of x)
    return x - y * _sympy_trunc(x / y)  # type: ignore


KNOWN_CONSTANTS: dict[float, sympy.Float] = {
    math.e: sympy.E,
    math.pi: sympy.pi,
    math.nan: sympy.nan,
    math.tau: sympy.pi * 2,
    math.inf: sympy.oo,
    # numpy
    np.e: sympy.E,
    np.pi: sympy.pi,
    np.nan: sympy.nan,
    np.inf: sympy.oo,
}

KNOWN_FNS: dict[Callable, sympy.Expr] = {
    # built-ins
    abs: sympy.Abs,  # type: ignore
    min: _sympy_min,
    max: _sympy_max,
    pow: sympy.Pow,
    # round: sympy
    # divmod
    # math module
    math.acos: sympy.acos,
    math.acosh: sympy.acosh,
    math.asin: sympy.asin,
    math.asinh: sympy.asinh,
    math.atan: sympy.atan,
    math.atan2: sympy.atan2,
    math.atanh: sympy.atanh,
    math.cbrt: sympy.cbrt,
    math.ceil: sympy.ceiling,
    math.comb: sympy.binomial,
    math.copysign: _sympy_copysign,
    math.cos: sympy.cos,
    math.cosh: sympy.cosh,
    math.degrees: _sympy_degrees,
    # math.dist: no scalar sympy equivalent
    math.erf: sympy.erf,
    math.erfc: sympy.erfc,
    math.exp: sympy.exp,
    math.exp2: _sympy_exp2,
    math.expm1: _sympy_expm1,
    math.fabs: sympy.Abs,
    math.factorial: sympy.factorial,
    math.floor: sympy.floor,
    math.fmod: _sympy_fmod,
    # math.frexp: returns tuple, no sympy equivalent
    # math.fsum: takes iterable, no sympy equivalent
    math.gamma: sympy.gamma,
    math.gcd: sympy.gcd,
    math.hypot: _sympy_hypot,
    # math.isclose: boolean, no sympy equivalent
    # math.isfinite: boolean, no sympy equivalent
    # math.isinf: boolean, no sympy equivalent
    # math.isnan: boolean, no sympy equivalent
    math.isqrt: _sympy_isqrt,
    math.lcm: sympy.lcm,
    math.ldexp: _sympy_ldexp,
    math.lgamma: sympy.loggamma,
    math.log: sympy.log,
    math.log10: _sympy_log10,
    math.log1p: _sympy_log1p,
    math.log2: _sympy_log2,
    # math.modf: returns tuple, no sympy equivalent
    # math.nextafter: float-specific, no sympy equivalent
    math.perm: _sympy_perm,
    math.pow: sympy.Pow,
    math.prod: sympy.prod,
    math.radians: sympy.rad,
    # math.remainder: IEEE round-half-even remainder, no sympy equivalent
    # (sympy.rem is polynomial remainder)
    math.sin: sympy.sin,
    math.sinh: sympy.sinh,
    math.sqrt: sympy.sqrt,
    # math.sumprod: takes iterables, no sympy equivalent
    math.tan: sympy.tan,
    math.tanh: sympy.tanh,
    math.trunc: _sympy_trunc,
    # math.ulp: float-specific, no sympy equivalent
    # numpy
    np.abs: sympy.Abs,
    np.acos: sympy.acos,
    np.acosh: sympy.acosh,
    np.asin: sympy.asin,
    np.asinh: sympy.asinh,
    np.atan: sympy.atan,
    np.atanh: sympy.atanh,
    np.atan2: sympy.atan2,
    np.pow: sympy.Pow,
    np.absolute: sympy.Abs,
    np.add: sympy.Add,
    np.arccos: sympy.acos,
    np.arccosh: sympy.acosh,
    np.arcsin: sympy.asin,
    np.arcsinh: sympy.asinh,
    np.arctan2: sympy.atan2,
    np.arctan: sympy.atan,
    np.arctanh: sympy.atanh,
    np.cbrt: sympy.cbrt,
    np.ceil: sympy.ceiling,
    np.conjugate: sympy.conjugate,
    np.cos: sympy.cos,
    np.cosh: sympy.cosh,
    np.exp: sympy.exp,
    np.floor: sympy.floor,
    np.gcd: sympy.gcd,
    np.greater: sympy.Gt,
    np.greater_equal: sympy.Ge,
    # np.invert: bitwise not (sympy.invert is modular inverse), no sympy equivalent
    np.lcm: sympy.lcm,
    np.less: sympy.Lt,
    np.less_equal: sympy.Le,
    np.log: sympy.log,
    np.log10: _sympy_log10,
    np.maximum: _sympy_max,
    np.minimum: _sympy_min,
    np.mod: sympy.Mod,
    np.positive: _sympy_positive,
    np.power: sympy.Pow,
    np.sign: sympy.sign,
    np.sin: sympy.sin,
    np.sinh: sympy.sinh,
    np.sqrt: sympy.sqrt,
    np.square: _sympy_square,
    np.subtract: _sympy_subtract,
    np.tan: sympy.tan,
    np.tanh: sympy.tanh,
    np.true_divide: _sympy_true_divide,
    np.trunc: _sympy_trunc,
    # np.vecdot: vector operation, no scalar sympy equivalent
}


@dataclass
class Context:
    """Context for converting a function to sympy expression."""

    symbols: dict[str, sympy.Symbol | sympy.Expr]
    caller: Callable
    parent_module: ModuleType | None
    origin: str
    modules: dict[str, ModuleType]
    fns: dict[str, Callable]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def namespace(self) -> dict[str, Any]:
        """Names visible to the function: its module's, then its own globals.

        A function compiled from source (e.g. `sympy_tools.compile_fn`) has no
        real module, so its globals are the only place its imports live.
        """
        module_vars = {} if self.parent_module is None else vars(self.parent_module)
        return module_vars | getattr(self.caller, "__globals__", {})

    def namespace_modules(self) -> dict[str, ModuleType]:
        """Modules visible to the function, including its own imports."""
        return {
            k: v for k, v in self.namespace().items() if isinstance(v, ModuleType)
        } | self.modules

    def updated(
        self,
        symbols: dict[str, sympy.Symbol | sympy.Expr] | None = None,
        caller: Callable | None = None,
        parent_module: ModuleType | None = None,
    ) -> Context:
        """Update the context with new values.

        Parameters
        ----------
        symbols
            New symbol mapping, or None to keep existing
        caller
            New caller function, or None to keep existing
        parent_module
            New parent module, or None to keep existing

        Returns
        -------
        Context
            New context with updated values

        """
        return Context(
            symbols=self.symbols if symbols is None else symbols,
            caller=self.caller if caller is None else caller,
            parent_module=self.parent_module
            if parent_module is None
            else parent_module,
            origin=self.origin,
            modules=self.modules,
            fns=self.fns,
        )


def _find_root(value: ast.Attribute | ast.Name, levels: list) -> list[str]:
    if isinstance(value, ast.Attribute):
        return _find_root(
            cast(ast.Attribute, value.value),
            [value.attr, *levels],
        )

    root = str(value.id)
    return [root, *levels]


def get_fn_source(fn: Callable) -> str:
    """Get the string representation of a function.

    Parameters
    ----------
    fn
        The function to extract source from

    Returns
    -------
    str
        String representation of the function's source code

    Examples
    --------
    >>> def example_fn(x): return x * 2
    >>> source = get_fn_source(example_fn)
    >>> print(source)
    def example_fn(x): return x * 2

    """
    try:
        return inspect.getsource(fn)
    except OSError:  # could not get source code
        return dill.source.getsource(fn)


def _lambda_ast(fn: Callable) -> ast.FunctionDef | None:
    """A lambda as a function definition returning its body.

    The source of a lambda is the line(s) it is defined on, usually not
    parseable on its own, so the lambda is found in its whole source file by
    its line and argument names. None if that isn't unique.
    """
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    try:
        lines, _ = inspect.findsource(fn)
        tree = ast.parse("".join(lines))
    except (OSError, SyntaxError):
        return None
    arg_names = list(code.co_varnames[: code.co_argcount])
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Lambda)
        and node.lineno == code.co_firstlineno
        and [a.arg for a in node.args.args] == arg_names
    ]
    if len(candidates) != 1:
        return None
    lam = candidates[0]
    fn_def = ast.FunctionDef(
        name="_lambda",
        args=lam.args,
        body=[ast.Return(value=lam.body)],
        decorator_list=[],
        returns=None,
        type_params=[],
    )
    return ast.fix_missing_locations(fn_def)


def get_fn_ast(fn: Callable, *, strip_docstring: bool = False) -> ast.FunctionDef:
    """Get the source code of a function as an AST.

    Parameters
    ----------
    fn
        The function to convert to AST
    strip_docstring
        If True, remove the docstring node from the function body

    Returns
    -------
    ast.FunctionDef
        Abstract syntax tree representation of the function

    Raises
    ------
    TypeError
        If the input is not a function

    Examples
    --------
    >>> def example_fn(x): return x * 2
    >>> ast_tree = get_fn_ast(example_fn)
    >>> isinstance(ast_tree, ast.FunctionDef)
    True

    """
    if getattr(fn, "__name__", None) == "<lambda>" and (lambda_def := _lambda_ast(fn)):
        return lambda_def
    tree = ast.parse(textwrap.dedent(get_fn_source(fn)))
    if not isinstance(fn_def := tree.body[0], ast.FunctionDef):
        msg = (
            f"Expected a function definition but got {type(fn_def).__name__} - "
            "pass a named function, not a class or bare expression"
        )
        raise TypeError(msg)
    if (
        strip_docstring
        and fn_def.body
        and isinstance(fn_def.body[0], ast.Expr)
        and isinstance(fn_def.body[0].value, ast.Constant)
        and isinstance(fn_def.body[0].value.value, str)
    ):
        fn_def.body = fn_def.body[1:]
    return fn_def


def _handle_fn_body_outputs(
    body: list[ast.stmt], ctx: Context
) -> list[sympy.Expr] | None:
    """Process a function body and return one sympy expr per output.

    Handles assignments (to build up context) and a final ``return``.
    Tuple returns produce one expression per element; scalar returns produce
    a one-element list.  Piecewise / if-else functions are not supported.
    """
    for node in body:
        if isinstance(node, ast.Assign):
            if isinstance(node.targets[0], ast.Tuple):
                target_elements = node.targets[0].elts
                if isinstance(node.value, ast.Tuple):
                    for target, value_expr in zip(
                        target_elements, node.value.elts, strict=True
                    ):
                        if isinstance(target, ast.Name):
                            expr = _handle_expr(value_expr, ctx)
                            if expr is None:
                                return None
                            ctx.symbols[target.id] = expr
            else:
                if not isinstance(target := node.targets[0], ast.Name):
                    msg = (
                        "Only simple 'x = expr' assignments are supported in rate functions"
                        f" - got {type(target).__name__} assignment target at line {node.lineno}"
                    )
                    raise TypeError(msg)
                value = _handle_expr(node.value, ctx)
                if value is None:
                    return None
                ctx.symbols[target.id] = value

        elif isinstance(node, ast.Return):
            if node.value is None:
                return None
            if isinstance(node.value, ast.Tuple):
                result: list[sympy.Expr] = []
                for elt in node.value.elts:
                    expr = _handle_expr(elt, ctx)
                    if expr is None:
                        return None
                    result.append(cast(sympy.Expr, expr))
                return result
            expr = _handle_expr(node.value, ctx)
            if expr is None:
                return None
            return [cast(sympy.Expr, expr)]

        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                ctx.modules[name] = importlib.import_module(name)

        elif isinstance(node, ast.ImportFrom):
            package = cast(str, node.module)
            module = importlib.import_module(package)
            contents = dict(inspect.getmembers(module))
            for alias in node.names:
                name = alias.name
                el = contents[name]
                if isinstance(el, float):
                    ctx.symbols[name] = sympy.Float(el)
                elif callable(el):
                    ctx.fns[name] = el
                elif isinstance(el, ModuleType):
                    ctx.modules[name] = el
                else:
                    _LOGGER.debug("Skipping import %s", node)

    return None


def _handle_fn_body(body: list[ast.stmt], ctx: Context) -> sympy.Expr | None:
    """Convert a function body to a single sympy expression.

    Statements are processed in order, folding straight-line assignments
    into ``ctx.symbols``. An ``if``/``elif``/``else`` chain forks execution:
    each branch is evaluated together with *every* statement that follows
    the chain in the enclosing body -- so a pattern like::

        if cond:
            x = a
        else:
            x = b
        return x * 2

    sees the ``* 2`` applied on both branches, rather than the branches'
    own (implicit) values being taken as the function's return value and
    the trailing statements silently dropped. Each branch gets its own
    copy of the symbol table so bindings made in one branch can't leak
    into the other. The branches are recombined into a ``sympy.Piecewise``
    at the point where they diverge.
    """
    for index, node in enumerate(body):
        if isinstance(node, ast.If):
            rest = body[index + 1 :]
            condition = _handle_expr(node.test, ctx)
            if condition is None:
                return None

            if_result = _handle_fn_body(
                [*node.body, *rest], ctx.updated(symbols=dict(ctx.symbols))
            )
            else_body = [*node.orelse, *rest] if node.orelse else rest
            else_result = _handle_fn_body(
                else_body, ctx.updated(symbols=dict(ctx.symbols))
            )
            if if_result is None or else_result is None:
                return None
            # else_result is itself a Piecewise for elif chains (each nested
            # call hits another ast.If) - splice its pieces in rather than
            # nesting, so e.g. `if a: ... elif b: ... else: ...` still
            # produces one flat 3-piece Piecewise instead of a Piecewise
            # nested inside the 'True' branch of another.
            if isinstance(else_result, sympy.Piecewise):
                return sympy.Piecewise((if_result, condition), *else_result.args)
            return sympy.Piecewise((if_result, condition), (else_result, True))

        if isinstance(node, ast.Return):
            if node.value is None:
                msg = (
                    "Bare 'return' with no value is not supported in rate functions"
                    " - return a float expression"
                )
                raise ValueError(msg)
            return _handle_expr(node.value, ctx)

        if isinstance(node, ast.Assign):
            # Handle tuple assignments like c, d = a, b
            if isinstance(node.targets[0], ast.Tuple):
                # Handle tuple unpacking
                target_elements = node.targets[0].elts

                if isinstance(node.value, ast.Tuple):
                    # Direct unpacking like c, d = a, b
                    value_elements = node.value.elts
                    for target, value_expr in zip(
                        target_elements, value_elements, strict=True
                    ):
                        if isinstance(target, ast.Name):
                            expr = _handle_expr(value_expr, ctx)
                            if expr is None:
                                return None
                            ctx.symbols[target.id] = expr
                else:
                    # Handle potential iterable unpacking
                    _handle_expr(node.value, ctx)
            else:
                # Regular single assignment
                if not isinstance(target := node.targets[0], ast.Name):
                    msg = (
                        f"Only simple 'x = expr' assignments are supported in rate functions"
                        f" - got {type(target).__name__} assignment target at line {node.lineno}"
                    )
                    raise TypeError(msg)
                target_name = target.id
                value = _handle_expr(node.value, ctx)
                if value is None:
                    return None
                ctx.symbols[target_name] = value

        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                ctx.modules[name] = importlib.import_module(name)

        elif isinstance(node, ast.ImportFrom):
            package = cast(str, node.module)
            module = importlib.import_module(package)
            contents = dict(inspect.getmembers(module))
            for alias in node.names:
                name = alias.name
                el = contents[name]
                if isinstance(el, float):
                    ctx.symbols[name] = sympy.Float(el)
                elif callable(el):
                    ctx.fns[name] = el
                elif isinstance(el, ModuleType):
                    ctx.modules[name] = el
                else:
                    _LOGGER.debug("Skipping import %s", node)
        else:
            _LOGGER.debug("Skipping node of type %s", type(node))

    # No return was found on this path - fall back to the last assigned
    # symbol (e.g. a derived-value function that ends in a bare assignment).
    for node in reversed(body):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            return ctx.symbols[node.targets[0].id]

    msg = "Rate function has no return statement - add 'return <float_expr>' at the end of the function"
    raise ValueError(msg)


def _handle_expr(node: ast.expr, ctx: Context) -> sympy.Expr | None:
    """Key dispatch function."""
    if isinstance(node, float):
        return sympy.Float(node)
    if isinstance(node, ast.UnaryOp):
        return _handle_unaryop(node, ctx)
    if isinstance(node, ast.BinOp):
        return _handle_binop(node, ctx)
    if isinstance(node, ast.Name):
        return _handle_name(node, ctx)
    if isinstance(node, ast.Constant):
        if isinstance(val := node.value, (float, int)):
            return sympy.Float(val)
        msg = (
            f"Non-numeric constant {node.value!r} (type {type(node.value).__name__!r}) "
            "not supported in rate functions - only int/float literals are allowed"
        )
        raise NotImplementedError(msg)
    if isinstance(node, ast.Call):
        return _handle_call(node, ctx=ctx)
    if isinstance(node, ast.Attribute):
        return _handle_attribute(node, ctx=ctx)

    if isinstance(node, ast.Compare):
        # Handle chained comparisons like 1 < a < 2
        left = cast(Any, _handle_expr(node.left, ctx))
        comparisons = []

        # Build all individual comparisons from the chain
        prev_value = left
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = cast(Any, _handle_expr(comparator, ctx))

            if isinstance(op, ast.Gt):
                comparisons.append(prev_value > right)
            elif isinstance(op, ast.GtE):
                comparisons.append(prev_value >= right)
            elif isinstance(op, ast.Lt):
                comparisons.append(prev_value < right)
            elif isinstance(op, ast.LtE):
                comparisons.append(prev_value <= right)
            elif isinstance(op, ast.Eq):
                # NOTE: `prev_value == right` would use sympy's structural
                # `__eq__` (a plain Python bool), not a symbolic relational -
                # so e.g. `Symbol('x') == Float(0)` is just `False`, and any
                # Piecewise branch gated on it gets silently eliminated.
                comparisons.append(sympy.Eq(prev_value, right))
            elif isinstance(op, ast.NotEq):
                comparisons.append(sympy.Ne(prev_value, right))

            prev_value = right

        # Combine all comparisons with logical AND
        result = comparisons[0]
        for comp in comparisons[1:]:
            result = sympy.And(result, comp)
        return cast(sympy.Expr, result)

    if isinstance(node, ast.BoolOp):
        op = sympy.And if isinstance(node.op, ast.And) else sympy.Or
        return cast(sympy.Expr, op(*(_handle_condition(v, ctx) for v in node.values)))

    # Handle conditional expressions (ternary operators)
    if isinstance(node, ast.IfExp):
        condition = _handle_expr(node.test, ctx)
        if_true = _handle_expr(node.body, ctx)
        if_false = _handle_expr(node.orelse, ctx)
        return sympy.Piecewise((if_true, condition), (if_false, True))

    msg = (
        f"Expression type {type(node).__name__!r} is not supported in symbolic conversion"
        " - simplify the rate function to use only arithmetic operators and supported math functions"
    )
    raise NotImplementedError(msg)


def _handle_condition(node: ast.expr, ctx: Context) -> Any:
    """An operand of `and`, `or` or `not`: a comparison, not a number (Python returns those)."""
    value = _handle_expr(node, ctx)
    if isinstance(value, sympy.logic.boolalg.Boolean) and not value.is_Symbol:
        return value
    msg = "`and`, `or` and `not` are only supported between comparisons"
    raise NotImplementedError(msg)


def _handle_name(node: ast.Name, ctx: Context) -> sympy.Symbol | sympy.Expr:
    value = ctx.symbols.get(node.id)
    if value is None:
        global_value = ctx.namespace().get(node.id)
        if not isinstance(global_value, float):
            raise KeyError(node.id)
        value = sympy.Float(global_value)
    return value


def _handle_unaryop(node: ast.UnaryOp, ctx: Context) -> sympy.Expr:
    if isinstance(node.op, ast.Not):
        return cast(sympy.Expr, sympy.Not(_handle_condition(node.operand, ctx)))
    left = _handle_expr(node.operand, ctx)
    left = cast(Any, left)  # stupid sympy types don't allow ops on symbols

    match node.op:
        case ast.UAdd():
            return +left
        case ast.USub():
            return -left
        case _:
            msg = (
                f"Unary operator {type(node.op).__name__!r} is not supported"
                " - only +x, -x and `not` are allowed in rate functions"
            )
            raise NotImplementedError(msg)


_SUM_OPS = (ast.Add, ast.Sub)


def _handle_sum(node: ast.BinOp, ctx: Context) -> sympy.Expr | None:
    """Build a whole `a + b - c + ...` chain as one Add.

    Building one Add per operator re-flattens an ever-growing sum (quadratic),
    and recursing per operator overflows the stack for long sums. Products
    stay pairwise: `2 * (x + y)` is only distributed by a two-factor Mul.
    """
    rest: list[tuple[ast.operator, ast.expr]] = []
    current: ast.expr = node
    while isinstance(current, ast.BinOp) and isinstance(current.op, _SUM_OPS):
        rest.append((current.op, current.right))
        current = current.left
    if (first := _handle_expr(current, ctx)) is None:
        return None
    terms: list[Any] = [first]
    for op, operand in reversed(rest):
        if (expr := _handle_expr(operand, ctx)) is None:
            return None
        terms.append(-cast(Any, expr) if isinstance(op, ast.Sub) else expr)
    return sympy.Add(*terms)


def _handle_binop(node: ast.BinOp, ctx: Context) -> sympy.Expr | None:
    if isinstance(node.op, _SUM_OPS):
        return _handle_sum(node, ctx)

    left = _handle_expr(node.left, ctx)
    left = cast(Any, left)  # stupid sympy types don't allow ops on symbols

    right = _handle_expr(node.right, ctx)
    right = cast(Any, right)  # stupid sympy types don't allow ops on symbols

    match node.op:
        case ast.Mult():
            return left * right
        case ast.Div():
            return left / right
        case ast.Pow():
            return left**right
        case ast.Mod():
            return left % right
        case ast.FloorDiv():
            return left // right
        case _:
            msg = (
                f"Binary operator {type(node.op).__name__!r} is not supported in rate functions"
                " - allowed: +, -, *, /, **, %, //"
            )
            raise NotImplementedError(msg)


def _get_inner_object(obj: object, levels: list[str]) -> sympy.Float | None:
    # Check if object is instantiated, otherwise instantiate first
    if isinstance(obj, type):
        obj = obj()

    for level in levels:
        _LOGGER.debug("obj %s, level %s", obj, level)
        obj = getattr(obj, level, None)

    if obj is None:
        return None

    if isinstance(obj, float):
        if (value := KNOWN_CONSTANTS.get(obj)) is not None:
            return value
        return sympy.Float(obj)

    _LOGGER.debug("Inner object not float: %s", obj)
    return None


# FIXME: check if target isn't an object or class
def _handle_attribute(node: ast.Attribute, ctx: Context) -> sympy.Expr | None:
    """Handle an attribute.

    Structures to expect:
        Attribute(Name(id), attr)             | direct
        Attribute(Attribute(Name(id)), attr)  | single layer of nesting
        Attribute(Attribute(...), attr)       | arbitrary nesting

    Targets to expect:
        - modules (both absolute and relative import)
            - import a; a.attr
            - import a; a.b.attr
            - from a import b; b.attr
        - objects, e.g. Parameters().a
        - classes, e.g. Parameters.a

    Watch out for relative imports and the different ways they can be called
    import a
    from a import b
    from a.b import c

    a.attr
    b.attr
    c.attr
    a.b.attr
    b.c.attr
    a.b.c.attr
    """
    name = str(node.attr)
    module: ModuleType | None = None
    modules = ctx.namespace_modules()
    variables = ctx.namespace()

    match node.value:
        case ast.Name(l1):
            module_name = l1
            module = modules.get(module_name)
            if module is None and (var := variables.get(l1)) is not None:
                return _get_inner_object(var, [node.attr])
        case ast.Attribute():
            levels = _find_root(node.value, levels=[])
            _LOGGER.debug("Attribute levels %s", levels)
            module_name = ".".join(levels)

            for idx, level in enumerate(levels[:-1]):
                if (module := modules.get(level)) is not None:
                    modules.update(
                        dict(
                            inspect.getmembers(
                                module,
                                predicate=inspect.ismodule,
                            )
                        )
                    )
                elif (var := variables.get(level)) is not None:
                    _LOGGER.debug("var %s", var)
                    return _get_inner_object(var, [*levels[idx + 1 :], node.attr])

                else:
                    _LOGGER.debug("No target found")

            module = modules.get(levels[-1])
        case _:
            msg = f"Unsupported attribute access pattern in rate function: {ast.dump(node.value)[:100]!r}"
            raise NotImplementedError(msg)

    # Fall-back to absolute import
    if module is None:
        module = importlib.import_module(module_name)

    element = dict(
        inspect.getmembers(
            module,
            predicate=lambda x: isinstance(x, float),
        )
    ).get(name)

    if element is None:
        return None

    if (value := KNOWN_CONSTANTS.get(element)) is not None:
        return value
    return sympy.Float(element)


# FIXME: check if target isn't an object or class
def _handle_call(node: ast.Call, ctx: Context) -> sympy.Expr | None:
    """Handle call expression.

    Variants
        - mass_action(x, k1)
        - fns.mass_action(x, k1)
        - mxlpy.fns.mass_action(x, k1)

    In future think about?
        - object.call
        - Class.call
    """
    model_args: list[sympy.Expr] = []
    for i in node.args:
        if (expr := _handle_expr(i, ctx)) is None:
            return None
        model_args.append(expr)
    _LOGGER.debug("Fn args: %s", model_args)
    model_kwargs: dict[str, sympy.Expr] = {}
    for kw in node.keywords:
        if kw.arg is None or (expr := _handle_expr(kw.value, ctx)) is None:
            return None
        model_kwargs[kw.arg] = expr

    match node.func:
        case ast.Name(id):
            fn_name = str(id)
            fns = (
                {k: v for k, v in ctx.namespace().items() if callable(v)}
                | dict(inspect.getmembers(builtins, predicate=callable))
                | ctx.fns
            )
            py_fn = fns.get(fn_name)

        # FIXME: use _handle_attribute for this
        case ast.Attribute(attr=fn_name):
            module: ModuleType | None = None
            modules = ctx.namespace_modules()

            levels = _find_root(node.func, [])
            module_name = ".".join(levels[:-1])

            _LOGGER.debug("Searching for module %s", module_name)
            for level in levels[:-1]:
                if (submodule := modules.get(level)) is None:
                    break
                modules.update(
                    dict(inspect.getmembers(submodule, predicate=inspect.ismodule))
                )
            else:
                module = modules.get(levels[-2])

            # Fall-back to absolute import. Anything else, e.g. a method of an
            # argument (`data.sum()`), can't be parsed.
            if module is None:
                try:
                    module = importlib.import_module(module_name)
                except ImportError:
                    return None

            fns = dict(inspect.getmembers(module, predicate=callable))
            py_fn = fns.get(fn_name)
        case _:
            msg = f"Unsupported function call pattern in rate function: {ast.dump(node.func)[:100]!r}"
            raise NotImplementedError(msg)

    if py_fn is None:
        return None

    if is_array_fn(py_fn):
        return array_fn_from_call(py_fn, model_args, model_kwargs)

    if model_kwargs:
        # Keyword arguments are only understood for the array functions above.
        return None

    if (fn := KNOWN_FNS.get(py_fn)) is not None:
        result = fn(*model_args)  # type: ignore
        if isinstance(result, (int, float)):
            return sympy.Float(result)
        return cast(sympy.Expr, result)

    return fn_to_sympy_expr(
        py_fn,
        origin=ctx.origin,
        model_args=model_args,
    )


def _lambda_to_def(fn: Callable, source: str, fn_name: str) -> str:
    """Convert a lambda to a named function with the lambda's own arguments.

    The lambda is looked up in its source file (see `_lambda_ast`), else
    the first lambda in `source` is taken.
    """
    if (found := _lambda_ast(fn)) is not None:
        lambda_args = [a.arg for a in found.args.args]
        body = cast(ast.Return, found.body[0]).value
    else:
        lambda_node = next(
            (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Lambda)),
            None,
        )
        lambda_args = (
            [] if lambda_node is None else [a.arg for a in lambda_node.args.args]
        )
        body = None if lambda_node is None else lambda_node.body
    if body is None:
        msg = (
            f"Could not find a lambda expression in the source of '{fn_name}'"
            " - the source may belong to a different statement or the lambda is not at module scope"
        )
        raise ValueError(msg)

    fn_args = ast.arguments(
        posonlyargs=[],
        args=[
            ast.arg(arg=a, annotation=ast.Name(id="float", ctx=ast.Load()))
            for a in lambda_args
        ],
        vararg=None,
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )
    fn_def = ast.FunctionDef(
        name=fn_name,
        args=fn_args,
        body=[ast.Return(value=body)],
        decorator_list=[],
        returns=ast.Name(id="float", ctx=ast.Load()),
        type_params=[],
    )
    ast.fix_missing_locations(fn_def)
    return ast.unparse(fn_def)


def _get_function_source(
    fn: Callable, fn_name: str, *, strip_docstring: bool = False
) -> str:
    """Retrieve source code for a function using inspect or dill.

    Parameters
    ----------
    fn
        The function to extract
    fn_name
        Name of the function (for error messages)
    strip_docstring
        If True, remove the docstring from the returned source

    Returns
    -------
    Str
        Dedented source code

    Raises
    ------
    ValueError
        If source cannot be retrieved
    """
    try:
        raw = inspect.getsource(fn)
    except (OSError, TypeError):
        if dill is None:
            msg = (
                f"Cannot retrieve source for '{fn_name}': "
                "inspect.getsource() failed and dill is not installed."
                " Install dill to support dynamically-defined functions"
            )
            raise ValueError(msg) from None
        try:
            raw = dill.source.getsource(fn)
        except (OSError, TypeError) as exc:
            msg = (
                f"Cannot retrieve source for '{fn_name}': "
                "both inspect.getsource() and dill.source.getsource() failed"
                " - the function may be defined in a REPL or via exec()"
            )
            raise ValueError(msg) from exc

    source = textwrap.dedent(raw)

    if fn.__name__ == "<lambda>":
        source = _lambda_to_def(fn, source, fn_name)

    if strip_docstring:
        tree = ast.parse(source)
        if (
            tree.body
            and isinstance(fn_def := tree.body[0], ast.FunctionDef)
            and fn_def.body
            and isinstance(fn_def.body[0], ast.Expr)
            and isinstance(fn_def.body[0].value, ast.Constant)
            and isinstance(fn_def.body[0].value.value, str)
        ):
            fn_def.body = fn_def.body[1:]
            source = ast.unparse(tree)

    return source


def _extract_names_from_source(source: str) -> set[str]:
    """Extract all referenced names from function source.

    Parameters
    ----------
    source
        Source code string

    Returns
    -------
    Set[str]
        Set of all identifiers referenced in the code
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
            # For module.function calls, extract the base module name
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            names.add(node.value.id)

    return names


def _get_function_module(fn: Callable) -> str | None:
    """Get the module name where a function is defined.

    Parameters
    ----------
    fn
        The function

    Returns
    -------
    Str | None
        Module name or None if not found
    """
    return getattr(fn, "__module__", None)


def fn_to_source(
    fn: Callable,
    fn_name: str,
    *,
    strip_docstring: bool = False,
) -> ExtractedSource:
    """Extract function source with recursive dependency discovery.

    Recursively finds and extracts all user-defined functions called by the
    target function, along with necessary import statements. Avoids infinite
    recursion by tracking visited functions.

    Parameters
    ----------
    fn
        The function to extract
    fn_name
        Name of the function

    Returns
    -------
    ExtractedSource
        Tuple of (main_source, imports, dependencies) where:
        - main_source: dedented source of the primary function
        - imports: set of import statements (e.g., "import numpy as np")
        - dependencies: dict mapping dependency function names to their source

    Raises
    ------
    ValueError
        If source cannot be retrieved for the primary function
    """
    main_source = _get_function_source(fn, fn_name, strip_docstring=strip_docstring)
    imports: set[str] = set()
    dependencies: dict[str, str] = {}
    visited: set[str] = set()

    # Get the module where the main function is defined
    main_module = _get_function_module(fn)

    def _extract_dependencies(
        func: Callable, func_name: str, max_depth: int = 10
    ) -> None:
        """Recursively extract dependencies.

        Parameters
        ----------
        func
            Function to analyze
        func_name
            Name of function
        max_depth
            Maximum recursion depth to prevent infinite loops
        """
        if max_depth <= 0 or func_name in visited:
            return

        visited.add(func_name)

        try:
            source = _get_function_source(
                func, func_name, strip_docstring=strip_docstring
            )
        except ValueError:
            # If we can't get the source, skip this dependency
            return

        # Extract referenced names
        referenced_names = _extract_names_from_source(source)

        # Try to find and recurse into called functions
        func_globals = getattr(func, "__globals__", {})

        for name in referenced_names:
            if name in visited or name in ("self", "cls"):
                continue

            if name in func_globals:
                obj = func_globals[name]

                # Module reference (e.g. `import numpy as np`) - emit import stmt
                if inspect.ismodule(obj):
                    mod_name = getattr(obj, "__name__", None)
                    if mod_name and mod_name not in sys.stdlib_module_names:
                        if name == mod_name:
                            imports.add(f"import {mod_name}")
                        else:
                            imports.add(f"import {mod_name} as {name}")
                # Check if it's a user-defined function (not builtin/stdlib)
                elif callable(obj) and hasattr(obj, "__module__"):
                    obj_module = obj.__module__
                    # Only include if it's from the same module or user code
                    if obj_module == main_module or (
                        obj_module and not obj_module.startswith("builtins")
                    ):
                        try:
                            dep_source = _get_function_source(
                                obj, name, strip_docstring=strip_docstring
                            )
                            if name not in dependencies:
                                dependencies[name] = dep_source
                                # Recurse into this dependency
                                _extract_dependencies(obj, name, max_depth - 1)

                            # Track imports for the dependency module
                            if obj_module and obj_module not in (
                                main_module,
                                "__main__",
                            ):
                                imports.add(f"import {obj_module}")
                        except ValueError:
                            pass

    # Extract dependencies from the main function
    _extract_dependencies(fn, fn_name)

    return ExtractedSource(
        main_source=main_source,
        imports=imports,
        dependencies=dependencies,
    )


def replace_symbols(expr: sympy.Basic, mapping: Mapping[Any, Any]) -> Any:
    """`expr.xreplace(mapping)`, without re-simplifying when only renaming symbols.

    Rebuilding e.g. a `Max` over a large expression re-runs its (expensive)
    argument comparison, although renaming symbols can't change its result.
    """
    if all(isinstance(v, sympy.Symbol) for v in mapping.values()):
        with sympy.evaluate(False):  # noqa: FBT003
            return expr.xreplace(mapping)
    return expr.xreplace(mapping)


def _arg_symbols(
    fn_args: list[str], model_args: list[sympy.Symbol | sympy.Expr] | None
) -> dict[str, sympy.Symbol | sympy.Expr]:
    """The function's arguments, already mapped to the model's.

    Parsing with them in place avoids rebuilding the finished expression with
    `subs`, which re-simplifies it (e.g. every Max/Min).
    """
    if not model_args:
        return {name: sympy.Symbol(name) for name in fn_args}
    return dict(zip(fn_args, model_args, strict=True))


def _stored_expr(
    fn: Callable,
    model_args: list[sympy.Symbol | sympy.Expr] | None,
) -> sympy.Expr | None:
    """The expression a function was compiled from (`sympy_tools.compile_fn`), if any."""
    if (stored := getattr(fn, "__mxlpy_expr__", None)) is None:
        return None
    expr, fn_args = stored
    if not model_args:
        return expr
    return replace_symbols(
        expr, {sympy.Symbol(a): v for a, v in zip(fn_args, model_args, strict=True)}
    )


def fn_to_sympy_expr(
    fn: Callable,
    origin: str,
    model_args: list[sympy.Symbol | sympy.Expr] | None = None,
) -> sympy.Expr | None:
    """Convert a python function to a sympy expression.

    Parameters
    ----------
    fn
        The function to convert
    origin
        Name of the original caller. Used for error messages.
    model_args
        Optional list of sympy symbols to substitute for function arguments

    Returns
    -------
        Sympy expression equivalent to the function

    Examples
    --------
        >>> def square_fn(x):
        ...     return x**2
        >>> import sympy
        >>> fn_to_sympy(square_fn)
        x**2
        >>> # With model_args
        >>> y = sympy.Symbol('y')
        >>> fn_to_sympy(square_fn, [y])
        y**2

    """
    if (stored := _stored_expr(fn, model_args)) is not None:
        return stored
    try:
        fn_def = get_fn_ast(fn)
        fn_args = [str(arg.arg) for arg in fn_def.args.args]

        sympy_expr = _handle_fn_body(
            fn_def.body,
            ctx=Context(
                symbols=_arg_symbols(fn_args, model_args),
                caller=fn,
                parent_module=inspect.getmodule(fn),
                origin=origin,
                modules={},
                fns={},
            ),
        )
        if sympy_expr is None:
            return None
        # Evaluated fns and floats from attributes
        if isinstance(sympy_expr, float):
            return sympy.Float(sympy_expr)
        return cast(sympy.Expr, sympy_expr)

    except (KeyError, TypeError, ValueError, NotImplementedError) as e:
        msg = f"Failed parsing function of {origin}"
        _LOGGER.warning(msg)
        _LOGGER.debug("", exc_info=e)
        return None


def fn_to_sympy_exprs(
    fn: Callable,
    origin: str,
    model_args: list[sympy.Symbol | sympy.Expr] | None = None,
) -> list[sympy.Expr] | None:
    """Convert a multi-output function to a list of sympy expressions.

    Like :func:`fn_to_sympy` but returns one expression per return value.
    Single-output functions return a one-element list.  Tuple-returning
    functions return one element per tuple component.

    Parameters
    ----------
    fn
        The function to convert
    origin
        Name of the original caller. Used for error messages.
    model_args
        Optional list of sympy symbols to substitute for function arguments

    Returns
    -------
    list[sympy.Expr] | None
        List of sympy expressions, one per output, or None on failure

    """
    if (stored := _stored_expr(fn, model_args)) is not None:
        return [stored]
    try:
        fn_def = get_fn_ast(fn)
        fn_args = [str(arg.arg) for arg in fn_def.args.args]

        ctx = Context(
            symbols=_arg_symbols(fn_args, model_args),
            caller=fn,
            parent_module=inspect.getmodule(fn),
            origin=origin,
            modules={},
            fns={},
        )

        exprs = _handle_fn_body_outputs(fn_def.body, ctx)
        if exprs is None:
            return None

    except (TypeError, ValueError, NotImplementedError) as e:
        msg = f"Failed parsing function '{fn.__name__}' of {origin}"
        _LOGGER.warning(msg)
        _LOGGER.debug("", exc_info=e)
        return None
    else:
        return exprs
