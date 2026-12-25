# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Forward- and reverse-mode differentiation of lowered models.

The derivatives are new outputs (and assignments) of a `Lowered`, so every
backend compiles them like a model: forward sensitivities and derived-target
gradients for the compiled Levenberg-Marquardt loop, the adjoint function for
compiled adjoint gradients.

References
----------
- Forward- and reverse-mode differentiation: Griewank & Walther (2008). Evaluating
  derivatives: principles and techniques of algorithmic differentiation, 2nd ed. SIAM.
  https://doi.org/10.1137/1.9780898717761
"""

from __future__ import annotations

from typing import Any

import sympy

from mxlpy.integrators._native.lower import Lowered
from mxlpy.symbolic._derivatives import partial_derivatives

__all__ = ["adjoint", "augmented", "gradients", "jacobian", "time_derivatives"]


type _Seed = dict[sympy.Symbol, Any]


def _differentiate(
    low: Lowered, seeds: list[_Seed], outputs: list[Any], *, steps: bool = False
) -> tuple[list[tuple[str, Any]], list[list[Any]]]:
    """Directional derivatives of `outputs` along each seed.

    A seed maps input symbols (`y0`, `p0`, ...) to their nonzero derivative along
    that direction. Returns the assignments with their derivatives interleaved and
    the derivative of every output along every seed.

    Every nonzero partial derivative that isn't an atom is its own assignment,
    shared by all seeds, so the tangents are sums of products of atoms: cheap to
    build in sympy, and the compiled code evaluates each partial once, not once
    per seed. `steps`: see `partial_derivatives`.
    """
    assignments: list[tuple[str, Any]] = []
    tangents = [dict(seed) for seed in seeds]
    counter = len(low.assignments)

    def assign(expr: Any) -> sympy.Symbol:
        nonlocal counter
        new = sympy.Symbol(f"a{counter}")
        counter += 1
        assignments.append((new.name, expr))
        return new

    # expr -> its nonzero partial derivatives, shared by all seeds. All before the
    # tangents, which would evict the sympy cache that similar expressions share.
    partials: dict[Any, dict[sympy.Symbol, Any]] = {}
    for expr in [*(e for _, e in low.assignments), *outputs]:
        if expr in partials:
            continue
        symbols = list(getattr(expr, "free_symbols", set()))
        partials[expr] = {
            s: sympy.S.One if d == 1 else sympy.S.NegativeOne if d == -1 else d
            for s, d in zip(
                symbols, partial_derivatives(expr, symbols, steps=steps), strict=True
            )
            if d != 0
        }

    # (expr, symbol) -> its partial derivative as an atom, assigned on first use
    atoms: dict[tuple[Any, sympy.Symbol], Any] = {}

    def term(expr: Any, s: sympy.Symbol, ts: Any) -> Any:
        d = partials[expr][s]
        if d is sympy.S.One:
            return ts
        if d is sympy.S.NegativeOne:
            return -ts
        if (expr, s) not in atoms:
            atoms[expr, s] = d if d.is_Atom else assign(d)
        return atoms[expr, s] if ts is sympy.S.One else atoms[expr, s] * ts

    def tangent(expr: Any, t: _Seed) -> Any:
        terms = [term(expr, s, t[s]) for s in partials[expr] if s in t]
        return sympy.Add(*terms) if terms else sympy.Integer(0)

    for name, expr in low.assignments:
        assignments.append((name, expr))
        symbol = sympy.Symbol(name)
        for t in tangents:
            d = tangent(expr, t)
            if d != 0:
                t[symbol] = assign(d)
    return assignments, [[tangent(out, t) for t in tangents] for out in outputs]


def augmented(low: Lowered, theta: list[int], n_free: int = 0) -> Lowered:
    """States and their sensitivities to the parameters `theta` (indices into pars).

    The sensitivities are inputs `y{n}`, ... and outputs after the states,
    parameter-major, as mxl-solvers' jacobian_wrapper.c reads them. `n_free`
    more directions follow the parameter ones, seeded by the states only
    (`dS/dt = J S`): the sensitivities to initial values.
    """
    n = low.n
    seeds: list[_Seed] = [
        {sympy.Symbol(f"y{i}"): sympy.Symbol(f"y{n + j * n + i}") for i in range(n)}
        | ({sympy.Symbol(f"p{k}"): sympy.Integer(1)} if k is not None else {})
        for j, k in enumerate([*theta, *[None] * n_free])
    ]
    assignments, d = _differentiate(low, seeds, low.dydt)
    m = len(seeds)
    sens = [d[i][j] for j in range(m) for i in range(n)]
    return Lowered(
        n=n * (1 + m),
        par_names=low.par_names,
        assignments=assignments,
        dydt=[*low.dydt, *sens],
    )


def gradients(low: Lowered, theta: list[int]) -> Lowered:
    """Per output: its derivatives to every state, then to the parameters `theta`."""
    seeds: list[_Seed] = [
        {sympy.Symbol(f"y{i}"): sympy.Integer(1)} for i in range(low.n)
    ]
    seeds += [{sympy.Symbol(f"p{k}"): sympy.Integer(1)} for k in theta]
    assignments, d = _differentiate(low, seeds, low.dydt)
    return Lowered(
        n=low.n,
        par_names=low.par_names,
        assignments=assignments,
        dydt=[g for row in d for g in row],
    )


def time_derivatives(low: Lowered) -> Lowered | None:
    """Per output: its derivative to time at fixed states and parameters, None if all are 0.

    Functions of time with jumps are differentiated almost everywhere.
    """
    seed: _Seed = {sympy.Symbol("t"): sympy.Integer(1)}
    assignments, d = _differentiate(low, [seed], low.dydt, steps=True)
    if all(row[0] == 0 for row in d):
        return None
    return Lowered(
        n=low.n,
        par_names=low.par_names,
        assignments=assignments,
        dydt=[row[0] for row in d],
    )


def jacobian(low: Lowered) -> Lowered:
    """The Jacobian df/dy as n x n outputs, column-major (output `i + j n` is df_i/dy_j).

    The layout the solvers' analytic-Jacobian hooks and mxl-solvers' discrete adjoint
    read (RADAU5's DFY, LSODA's PD, SUNDIALS' dense matrices).
    """
    n = low.n
    seeds: list[_Seed] = [{sympy.Symbol(f"y{j}"): sympy.Integer(1)} for j in range(n)]
    assignments, d = _differentiate(low, seeds, low.dydt)
    return Lowered(
        n=n,
        par_names=low.par_names,
        assignments=assignments,
        dydt=[d[i][j] for j in range(n) for i in range(n)],
    )


def adjoint(low: Lowered, theta: list[int]) -> Lowered:
    """mxl-solvers' adjoint function of the model, by reverse-mode differentiation.

    Inputs are the states `y0..y{n-1}`, then the adjoint states `y{n}..y{2n-1}`.
    Outputs are `dlam/dt = -(df/dy)ᵀ lam`, then `-lamᵀ df/dp_k` for the parameters
    `theta` (indices into pars), as `llvm_backend.compile_model(..., adjoint=n)` emits
    them. Each assignment's adjoint is accumulated from its consumers, so the cost
    doesn't grow with the number of parameters.
    """
    n = low.n
    bars: dict[sympy.Symbol, list[Any]] = {}

    def push(expr: Any, bar: Any) -> None:
        symbols = list(getattr(expr, "free_symbols", set()))
        for s, d in zip(symbols, partial_derivatives(expr, symbols), strict=True):
            if d != 0:
                bars.setdefault(s, []).append(d * bar)

    # Seeded with -lam, so the outputs are the negative products
    for i, f in enumerate(low.dydt):
        push(f, -sympy.Symbol(f"y{n + i}"))
    assignments = list(low.assignments)
    for k, (name, expr) in enumerate(reversed(low.assignments)):
        if (terms := bars.get(sympy.Symbol(name))) is None:
            continue
        bar = sympy.Symbol(f"r{k}")
        assignments.append((bar.name, sympy.Add(*terms)))
        push(expr, bar)

    def total(name: str) -> Any:
        return sympy.Add(*bars.get(sympy.Symbol(name), [sympy.Integer(0)]))

    return Lowered(
        n=2 * n,
        par_names=low.par_names,
        assignments=assignments,
        dydt=[total(f"y{i}") for i in range(n)] + [total(f"p{k}") for k in theta],
    )
