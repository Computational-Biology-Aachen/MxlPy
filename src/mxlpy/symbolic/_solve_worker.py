# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Sympy solve stages of `analytical_steady_state`, runnable in a child process.

Run as a script (`python -P _solve_worker.py`), this module reads a request
from stdin and writes the result to stdout, both as `sympy.srepr` strings. It
deliberately imports only sympy, so the child neither imports mxlpy nor
re-imports the caller's `__main__` (as `multiprocessing` spawn would), and a
timeout can kill it mid-solve.
"""

from __future__ import annotations

import sys
from typing import Literal, cast

import sympy

type Kind = Literal["solve", "linsolve"]


def solve(
    kind: Kind,
    eqs: list[sympy.Expr],
    unknowns: list[sympy.Symbol],
) -> list[dict[sympy.Symbol, sympy.Expr]]:
    """Solve `eqs = 0` for `unknowns`.

    Parameters
    ----------
    kind
        `"solve"`: every branch of `sympy.solve`. `"linsolve"`: the solution
        of the linear system, as zero (inconsistent) or one branch, whose
        values may still contain `unknowns` if it is not unique
    eqs
        Expressions that vanish at the solution
    unknowns
        Symbols to solve for

    Returns
    -------
    list[dict[sympy.Symbol, sympy.Expr]]
        One mapping per solution branch

    """
    if kind == "solve":
        return sympy.solve(eqs, unknowns, dict=True)
    out: list[dict[sympy.Symbol, sympy.Expr]] = []
    for sol in sympy.linsolve(eqs, unknowns):
        values = cast(sympy.Tuple, sol).args
        out.append(
            dict(zip(unknowns, cast(tuple[sympy.Expr, ...], values), strict=True))
        )
    return out


def _main() -> None:
    kind, eqs_src, unknowns_src = sys.stdin.read().split("\n", 2)
    namespace = dict(vars(sympy))
    eqs = eval(eqs_src, namespace)  # noqa: S307  # payload from the parent process
    unknowns = eval(unknowns_src, namespace)  # noqa: S307
    result = solve(kind, eqs, unknowns)  # type: ignore[arg-type]
    sys.stdout.write(sympy.srepr([sympy.Tuple(*d.items()) for d in result]))


if __name__ == "__main__":
    _main()
