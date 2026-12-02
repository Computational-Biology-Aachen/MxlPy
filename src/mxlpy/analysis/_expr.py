# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Evaluation of analysis expressions (mxl-schemas ADR 0014 node trees).

An expression is a dict tree such as
``{"type": "Mul", "children": [{"type": "Name", "value": "wt.x"}, ...]}``.
Element-wise nodes broadcast numbers over equally long arrays, array nodes
(``Sum``, ``Index``, ``At``, ...) reduce or select. A ``Name`` is a dotted
reference (``wt.x``, ``param.k``) handed, split at the dots, to ``resolve``.

This follows mxlweb-core's tree evaluator (``mathml/evaluate.ts``) node for
node, including its IEEE semantics: a division by zero is ``inf``, an
invalid operation ``nan``, never an exception.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from mxlpy.types import Array

__all__: list[str] = []

type Value = float | Array
type Resolve = Callable[[tuple[str, ...]], float | Array]


def _f(x: np.ndarray | float) -> Value:
    """A result as a float64 scalar or a float64 array."""
    out = np.asarray(x, dtype=np.float64)
    if out.ndim == 0:
        return np.float64(out)
    return out


def _b(x: np.ndarray | np.bool_) -> Value:
    return _f(np.asarray(x, dtype=np.float64))


def _broadcast(values: list[Value], node: str) -> None:
    """Raise unless every array in `values` has the same length."""
    length: int | None = None
    for v in values:
        if isinstance(v, np.ndarray):
            if length is not None and len(v) != length:
                msg = f"{node}: array length mismatch: {length} vs {len(v)}"
                raise ValueError(msg)
            length = len(v)


def _array(v: Value, node: str) -> Array:
    if not isinstance(v, np.ndarray):
        msg = f"{node} needs an array"
        raise TypeError(msg)
    return v


def _scalar(v: Value, node: str) -> float:
    if isinstance(v, np.ndarray):
        msg = f"{node} needs a number"
        raise TypeError(msg)
    return v


def _factorial(n: float) -> float:
    # JS: product of 2..Math.round(n); Math.round rounds half up.
    if not math.isfinite(n):
        return math.inf if n > 0 else 1.0
    r = math.floor(n + 0.5)
    if r < 2:  # noqa: PLR2004
        return 1.0
    if r > 170:  # noqa: PLR2004
        return math.inf
    return float(math.factorial(r))


def _inv(f: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda x: f(1 / x)


_UNARY: dict[str, Callable[[Any], Any]] = {
    "Abs": np.abs,
    "Ceiling": np.ceil,
    "Exp": np.exp,
    "Floor": np.floor,
    "Ln": np.log,
    "Sin": np.sin,
    "Cos": np.cos,
    "Tan": np.tan,
    "Sec": lambda x: 1 / np.cos(x),
    "Csc": lambda x: 1 / np.sin(x),
    "Cot": lambda x: 1 / np.tan(x),
    "Asin": np.arcsin,
    "Acos": np.arccos,
    "Atan": np.arctan,
    "Acot": _inv(np.arctan),
    "ArcSec": _inv(np.arccos),
    "ArcCsc": _inv(np.arcsin),
    "Sinh": np.sinh,
    "Cosh": np.cosh,
    "Tanh": np.tanh,
    "Sech": lambda x: 1 / np.cosh(x),
    "Csch": lambda x: 1 / np.sinh(x),
    "Coth": lambda x: 1 / np.tanh(x),
    "ArcSinh": np.arcsinh,
    "ArcCosh": np.arccosh,
    "ArcTanh": np.arctanh,
    "ArcCsch": _inv(np.arcsinh),
    "ArcSech": _inv(np.arccosh),
    "ArcCoth": _inv(np.arctanh),
    "Factorial": np.vectorize(_factorial, otypes=[np.float64]),
}

# Left folds of the children (`a - b - c`, `a / b / c`, ...).
_FOLD: dict[str, Callable[[Any, Any], Any]] = {
    "Add": np.add,
    "Mul": np.multiply,
    "Minus": np.subtract,
    "Divide": np.divide,
    "IntDivide": lambda x, y: np.trunc(x / y),
    "Rem": np.fmod,
    "Max": np.maximum,
    "Min": np.minimum,
    "And": lambda x, y: ((x != 0) & (y != 0)).astype(np.float64),
    "Or": lambda x, y: ((x != 0) | (y != 0)).astype(np.float64),
    "Xor": lambda x, y: ((x != 0) != (y != 0)).astype(np.float64),
}

# Chained comparisons: `a < b < c` holds if every adjacent pair does.
_COMPARE: dict[str, Callable[[Any, Any], Any]] = {
    "Eq": np.equal,
    "NotEqual": np.not_equal,
    "GreaterThan": np.greater,
    "GreaterEqual": np.greater_equal,
    "LessThan": np.less,
    "LessEqual": np.less_equal,
}


def _resolved(v: object, path: tuple[str, ...]) -> Value:
    if isinstance(v, np.ndarray | list | tuple):
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim != 1:
            msg = f"Reference {'.'.join(path)!r} is not one-dimensional"
            raise ValueError(msg)
        return arr
    return np.float64(cast("float", v))


def _piecewise(children: list[Mapping[str, Any]], ev: Callable[..., Value]) -> Value:
    # value, condition, value, condition, ..., [otherwise]
    pairs = [
        (ev(children[i]), ev(children[i + 1])) for i in range(0, len(children) - 1, 2)
    ]
    otherwise = ev(children[-1]) if len(children) % 2 == 1 else np.float64(np.nan)
    # Scalar conditions select a whole branch (which may be an array) ...
    if all(not isinstance(c, np.ndarray) for _, c in pairs):
        for value, cond in pairs:
            if cond != 0:
                return value
        return otherwise
    # ... array conditions select element by element.
    _broadcast([v for pair in pairs for v in pair] + [otherwise], "Piecewise")
    out = otherwise
    for value, cond in reversed(pairs):
        out = np.where(np.asarray(cond) != 0, value, out)
    return _f(out)


def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def _basic_simpson(y: Array, x: Array, stop: int) -> float:
    total = 0.0
    for i in range(0, stop, 2):
        h0 = x[i + 1] - x[i]
        h1 = x[i + 2] - x[i + 1]
        hsum = h0 + h1
        hprod = h0 * h1
        h0divh1 = _safe_div(h0, h1)
        total += (hsum / 6) * (
            y[i] * (2 - _safe_div(1, h0divh1))
            + y[i + 1] * (hsum * _safe_div(hsum, hprod))
            + y[i + 2] * (2 - h0divh1)
        )
    return total


def _simpson(y: Array, x: Array) -> float:
    """`scipy.integrate.simpson(y, x=x)` (SciPy >= 1.11)."""
    n = len(y)
    if len(x) != n:
        msg = f"Simpson: y has {n} samples but x has {len(x)}"
        raise ValueError(msg)
    if n < 2:  # noqa: PLR2004
        return 0.0
    if n % 2 == 1:
        return _basic_simpson(y, x, n - 2)
    if n == 2:  # noqa: PLR2004
        return 0.5 * (x[1] - x[0]) * (y[1] + y[0])
    h0 = x[n - 2] - x[n - 3]
    h1 = x[n - 1] - x[n - 2]
    alpha = _safe_div(2 * h1**2 + 3 * h0 * h1, 6 * (h1 + h0))
    beta = _safe_div(h1**2 + 3 * h0 * h1, 6 * h0)
    eta = _safe_div(h1**3, 6 * h0 * (h0 + h1))
    return (
        _basic_simpson(y, x, n - 3)
        + alpha * y[n - 1]
        + beta * y[n - 2]
        - eta * y[n - 3]
    )


def _index(xs: Array, i: float) -> float:
    if not math.isfinite(i):
        msg = f"Index {i} out of range for length {len(xs)}"
        raise IndexError(msg)
    k = math.trunc(i)
    j = len(xs) + k if k < 0 else k
    if j < 0 or j >= len(xs):
        msg = f"Index {i} out of range for length {len(xs)}"
        raise IndexError(msg)
    return xs[j]


def _std(xs: Array) -> float:
    if len(xs) == 0:
        return math.nan
    m = np.sum(xs) / len(xs)
    return math.sqrt(np.sum((xs - m) ** 2) / (len(xs) - 1))


def _eval(node: Mapping[str, Any], resolve: Resolve) -> Value:
    def ev(n: Mapping[str, Any]) -> Value:
        return _eval(n, resolve)

    t = node["type"]
    children: list[Mapping[str, Any]] = node.get("children", [])
    match t:
        case "Num":
            return np.float64(node["value"])
        case "Bool":
            return np.float64(1.0 if node["value"] else 0.0)
        case "Name":
            path = tuple(node["value"].split("."))
            return _resolved(resolve(path), path)
        case "Pi":
            return np.float64(math.pi)
        case "E":
            return np.float64(math.e)
        case "Pow":
            x, y = ev(node["left"]), ev(node["right"])
            _broadcast([x, y], t)
            return _f(np.power(x, y))
        case "Implies":
            x, y = ev(node["left"]), ev(node["right"])
            _broadcast([x, y], t)
            return _b((np.asarray(x) == 0) | (np.asarray(y) != 0))
        case "Log":
            x, y = ev(node["child"]), ev(node["base"])
            _broadcast([x, y], t)
            # Exact for the common bases (ln(1000) / ln(10) is 2.9999...).
            return _f(
                np.where(
                    np.asarray(y) == 10,  # noqa: PLR2004
                    np.log10(x),
                    np.where(np.asarray(y) == 2, np.log2(x), np.log(x) / np.log(y)),  # noqa: PLR2004
                )
            )
        case "Sqrt":
            x, y = ev(node["child"]), ev(node["base"])
            _broadcast([x, y], t)
            return _f(np.where(np.asarray(y) == 2, np.sqrt(x), np.power(x, 1 / y)))  # noqa: PLR2004
        case "Not":
            return _b(np.asarray(ev(children[0])) == 0)
        case "Piecewise":
            return _piecewise(children, ev)
        case "Sum":
            return np.float64(np.sum(_array(ev(children[0]), t)))
        case "Mean":
            xs = _array(ev(children[0]), t)
            return np.float64(np.sum(xs) / len(xs) if len(xs) else math.nan)
        case "Std":
            return np.float64(_std(_array(ev(children[0]), t)))
        case "MaxOf":
            xs = _array(ev(children[0]), t)
            return np.float64(np.max(xs) if len(xs) else -math.inf)
        case "MinOf":
            xs = _array(ev(children[0]), t)
            return np.float64(np.min(xs) if len(xs) else math.inf)
        case "Index":
            xs = _array(ev(children[0]), t)
            return np.float64(_index(xs, _scalar(ev(children[1]), t)))
        case "Slice":
            xs = _array(ev(children[0]), t)
            start = math.trunc(_scalar(ev(children[1]), t))
            stop = math.trunc(_scalar(ev(children[2]), t))
            return xs[start:stop].copy()
        case "At":
            a, at, times = (ev(c) for c in children)
            ts = _array(times, t)
            i = int(np.argmin(np.abs(ts - _scalar(at, t)))) if len(ts) else 0
            return np.float64(_array(a, t)[i])
        case "Simpson":
            y = _array(ev(children[0]), t)
            return np.float64(_simpson(y, _array(ev(children[1]), t)))
        case _:
            pass

    if (unary := _UNARY.get(t)) is not None:
        return _f(unary(ev(node["child"])))
    if (fold := _FOLD.get(t)) is not None:
        values = [ev(c) for c in children]
        if not values:
            msg = f"{t} needs at least one operand"
            raise ValueError(msg)
        _broadcast(values, t)
        if t == "Minus" and len(values) == 1:
            return _f(np.negative(values[0]))
        out: Any = values[0]
        for v in values[1:]:
            out = fold(out, v)
        return _f(out)
    if (compare := _COMPARE.get(t)) is not None:
        values = [ev(c) for c in children]
        _broadcast(values, t)
        holds: Any = np.True_
        for x, y in itertools.pairwise(values):
            holds = holds & compare(x, y)
        return _b(holds)
    msg = f"Cannot evaluate a {t} node"
    raise ValueError(msg)


def evaluate(node: Mapping[str, Any], resolve: Resolve) -> Value:
    """Evaluate the expression tree `node`.

    Parameters
    ----------
    node
        An ADR 0014 node tree as a dict.
    resolve
        Maps a reference's dotted path, split at the dots, to a number or a
        one-dimensional array; raises for an unknown reference.

    Returns
    -------
    float | Array
        A float64 scalar or a one-dimensional float64 array.

    """
    with np.errstate(all="ignore"):
        return _eval(node, resolve)


def column(node: Mapping[str, Any], resolve: Resolve) -> Array:
    """Evaluate `node` to an array; a number is an error."""
    v = evaluate(node, resolve)
    if not isinstance(v, np.ndarray):
        msg = f"{describe(node)!r} is not a column"
        raise TypeError(msg)
    return v


def _subtrees(node: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    yield node
    for key in ("child", "base", "left", "right"):
        if (sub := node.get(key)) is not None:
            yield from _subtrees(sub)
    for child in node.get("children", []):
        yield from _subtrees(child)


def names(node: Mapping[str, Any]) -> set[str]:
    """Every reference in `node`, as its dotted path."""
    return {n["value"] for n in _subtrees(node) if n["type"] == "Name"}


def describe(node: Mapping[str, Any]) -> str:
    """A short readable form of `node` for error messages."""
    if node["type"] == "Name":
        return str(node["value"])
    if node["type"] == "Num":
        return repr(node["value"])
    operands = [
        describe(node[k]) for k in ("child", "left", "right", "base") if k in node
    ] + [describe(c) for c in node.get("children", [])]
    return f"{node['type']}({', '.join(operands)})"
