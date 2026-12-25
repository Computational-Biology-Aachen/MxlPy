# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Closed-form (analytical) steady states.

Solves `N·v(x, p) = 0` together with the conservation laws of the model
symbolically, either for the states or for a set of parameters (Rosenblatt et
al. 2016, Front. Cell Dev. Biol. 4:41, as D2D's `arSteadyStateAnalytical`).

References
----------
- Analytical steady states: Rosenblatt, Timmer & Kaschek (2016). Customized steady-state
  constraints for parameter estimation in non-linear ordinary differential equation
  models. Front. Cell Dev. Biol. 4, 41. https://doi.org/10.3389/fcell.2016.00041
"""

from __future__ import annotations

import copy
import math
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import sympy

from mxlpy.meta.source_tools import fn_to_sympy_expr
from mxlpy.meta.sympy_tools import compile_fn, list_of_symbols
from mxlpy.symbolic import _solve_worker
from mxlpy.symbolic.symbolic_model import to_symbolic_model
from mxlpy.types import InitialAssignment

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from mxlpy._kinetic_builder import KineticModelBuilder

__all__ = [
    "AnalyticalSteadyState",
    "PositivityCheck",
    "analytical_steady_state",
]

_RTOL = 1e-9  # exactness criterion: |rhs_i| <= _RTOL * max(1, largest |flux term|)
_N_EXACTNESS_SAMPLES = 5
_EXACTNESS_SPREAD = 10.0


###############################################################################
# Results
###############################################################################


@dataclass(frozen=True, kw_only=True)
class PositivityCheck:
    """Outcome of `AnalyticalSteadyState.check_positivity`.

    Attributes
    ----------
    fraction_positive
        Fraction of the samples at which every solved quantity is real,
        finite and > 0
    fraction_exact
        Fraction of the samples at which the closed form solves the steady
        state equations, i.e. `|rhs_i| <= 1e-9 · max(1, largest |flux term|
        of rhs_i)` for every equation
    failures
        The samples failing either check: the inputs of the closed form and
        the solved values (NaN where complex)

    """

    fraction_positive: float
    fraction_exact: float
    failures: pd.DataFrame


@dataclass(frozen=True, kw_only=True)
class _Problem:
    """What the checks and `apply` need beyond the public result."""

    eqs: tuple[sympy.Expr, ...]  # every balance, with `zero` substituted
    terms: tuple[tuple[sympy.Expr, ...], ...]  # flux terms of each of `eqs`
    unknowns: tuple[str, ...]
    inputs: tuple[str, ...]  # free symbols of the closed form and the eqs
    nominal: dict[str, float]  # values of `inputs`
    total_assignments: dict[str, tuple[sympy.Expr, list[str]]]


@dataclass(frozen=True, kw_only=True)
class AnalyticalSteadyState:
    """Closed-form steady state of a model (states or parameters solved for).

    The steady state is the one of the model with every name in `zero` set to
    0 (e.g. a stimulus switched off), the model's other values untouched.

    Attributes
    ----------
    expressions
        The selected closed form: solved state (or parameter) name -> its
        expression in the remaining parameters, the totals of `conserved`
        and the constant states (parameter mode: the states)
    solutions
        Every solution branch sympy found, `expressions` is one of them
    solved_for
        Whether states or parameters were solved for
    conserved
        Conservation laws used: total name -> species coefficients. The
        total of a law is `sum(coefficient * species)`
    totals
        Nominal value of every total, from the model's initial conditions.
        Empty in parameter mode, where the states stay free
    zero
        Names set to 0 for the solve

    """

    expressions: dict[str, sympy.Expr]
    solutions: list[dict[str, sympy.Expr]]
    solved_for: Literal["states", "parameters"]
    conserved: dict[str, dict[str, int]]
    totals: dict[str, float]
    zero: tuple[str, ...]
    _problem: _Problem = field(repr=False, compare=False)

    def check_positivity(
        self, n_samples: int = 1000, *, spread: float = 10.0, seed: int | None = None
    ) -> PositivityCheck:
        """Sample parameters log-uniformly around nominal; check positivity and the residual.

        Every input of the closed form (parameters, totals, constant states;
        in parameter mode also the states) is drawn log-uniformly within a
        factor `spread` of its nominal value. Inputs that are 0 stay 0, a
        negative input keeps its sign.

        Parameters
        ----------
        n_samples
            Number of samples
        spread
            Factor around the nominal values, > 1
        seed
            Seed of the random number generator

        Returns
        -------
        PositivityCheck
            Fractions of positive and exact samples, plus the failing ones

        """
        if spread <= 1:
            msg = f"spread must be > 1, got {spread}"
            raise ValueError(msg)
        p = self._problem
        rng = np.random.default_rng(seed)
        samples = _sample(p.nominal, p.inputs, n_samples, spread, rng)
        values = _evaluate(self.expressions, p.inputs, samples, n_samples)
        positive = _positive(values, n_samples)
        exact = _exact(p, self.expressions, samples, values, n_samples)
        failed = ~(positive & exact)
        failures = pd.DataFrame(
            {k: v[failed] for k, v in samples.items()}
            | {k: _real_or_nan(v)[failed] for k, v in values.items()}
        )
        return PositivityCheck(
            fraction_positive=float(positive.mean()) if n_samples else math.nan,
            fraction_exact=float(exact.mean()) if n_samples else math.nan,
            failures=failures,
        )

    def apply(self, model: KineticModelBuilder) -> KineticModelBuilder:
        """Copy of `model` whose ICs (or solved parameters) are initial assignments of the closed form.

        The totals of `conserved` are added as parameters (as initial
        assignments if they derive from initial assignments), so fit them
        instead of the initial values of the eliminated states, which are no
        longer free. Names in `zero` keep their model values: the applied
        model starts at the steady state of the zeroed system and then runs
        with its nominal values. A later `update_variable` (or
        `update_parameter`) of a solved name replaces its closed form by a
        number, as usual.

        Parameters
        ----------
        model
            Model to apply the closed form to, usually the one it was
            derived from

        Returns
        -------
        KineticModelBuilder
            Updated deep copy of `model`

        Raises
        ------
        ValueError
            If `model` lacks a name the closed form reads, or already has a
            name of a total

        """
        p = self._problem
        out = copy.deepcopy(model)
        ids = set(out.ids)
        if taken := sorted(set(self.totals) & ids):
            msg = f"The model already has names of the totals {taken}"
            raise ValueError(msg)
        needed = {
            str(s) for expr in self.expressions.values() for s in expr.free_symbols
        } | {a for _, args in p.total_assignments.values() for a in args}
        if missing := sorted(needed - ids - set(self.totals)):
            msg = f"The model lacks {missing}, which the closed form reads"
            raise ValueError(msg)
        if absent := sorted(set(self.expressions) - ids):
            msg = f"The model lacks the solved names {absent}"
            raise ValueError(msg)

        for name, value in self.totals.items():
            if (assignment := p.total_assignments.get(name)) is not None:
                expr, args = assignment
                out.add_parameter(
                    name,
                    InitialAssignment(
                        fn=compile_fn(expr, args, name=f"ss_{name}"), args=args
                    ),
                )
            else:
                out.add_parameter(name, value)

        order = [
            *out.get_parameter_names(),
            *out.get_variable_names(),
            *out.get_raw_data(),
        ]
        for name, expr in self.expressions.items():
            args = _ordered_args(expr, order)
            assignment = InitialAssignment(
                fn=compile_fn(expr, args, name=f"ss_{name}"), args=args
            )
            if self.solved_for == "states":
                out.update_variable(name, assignment)
            else:
                out.update_parameter(name, assignment)
        return out


###############################################################################
# Numerics: sampling, evaluation, checks
###############################################################################


def _sample(
    nominal: Mapping[str, float],
    names: Iterable[str],
    n: int,
    spread: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    return {k: nominal[k] * spread ** rng.uniform(-1.0, 1.0, size=n) for k in names}


def _lambdify(exprs: Sequence[sympy.Expr], args: Sequence[str]) -> Callable[..., list]:
    return sympy.lambdify(
        list_of_symbols(args), list(exprs), modules="numpy", dummify=True
    )


def _call(
    exprs: Sequence[sympy.Expr],
    args: Sequence[str],
    values: Mapping[str, np.ndarray],
    n: int,
) -> list[np.ndarray]:
    """Evaluate `exprs` on complex inputs, so negative radicands give complex values."""
    with np.errstate(all="ignore"):
        out = _lambdify(exprs, args)(
            *(np.asarray(values[a], dtype=np.complex128) for a in args)
        )
    return [np.broadcast_to(np.asarray(v, dtype=np.complex128), (n,)) for v in out]


def _evaluate(
    expressions: Mapping[str, sympy.Expr],
    inputs: Sequence[str],
    samples: Mapping[str, np.ndarray],
    n: int,
) -> dict[str, np.ndarray]:
    values = _call(list(expressions.values()), inputs, samples, n)
    return dict(zip(expressions, values, strict=True))


def _is_real(v: np.ndarray) -> np.ndarray:
    return np.isfinite(v) & (np.abs(np.imag(v)) <= _RTOL * np.abs(np.real(v)))


def _real_or_nan(v: np.ndarray) -> np.ndarray:
    return np.where(_is_real(v), np.real(v), np.nan)


def _positive(values: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    ok = np.ones(n, dtype=bool)
    for v in values.values():
        ok &= _is_real(v) & (np.real(v) > 0)
    return ok


def _exact(
    problem: _Problem,
    expressions: Mapping[str, sympy.Expr],
    samples: Mapping[str, np.ndarray],
    values: Mapping[str, np.ndarray],
    n: int,
) -> np.ndarray:
    """Whether every balance vanishes at the solved values, relative to its flux terms."""
    args = [*problem.inputs, *expressions]
    point = {**samples, **values}
    flat = [t for terms in problem.terms for t in terms]
    residuals = _call(problem.eqs, args, point, n)
    term_values = iter(_call(flat, args, point, n)) if flat else iter(())
    ok = np.ones(n, dtype=bool)
    for residual, terms in zip(residuals, problem.terms, strict=True):
        scale = np.ones(n)
        for _ in terms:
            scale = np.fmax(scale, np.abs(next(term_values)))
        ok &= np.abs(residual) <= _RTOL * scale  # NaN compares False
    return ok


def _exactness_samples(problem: _Problem) -> tuple[dict[str, np.ndarray], int]:
    """Nominal values plus a few log-uniform samples (fixed seed)."""
    rng = np.random.default_rng(0)
    n = 1 + _N_EXACTNESS_SAMPLES
    samples = _sample(
        problem.nominal, problem.inputs, _N_EXACTNESS_SAMPLES, _EXACTNESS_SPREAD, rng
    )
    return {k: np.concatenate([[problem.nominal[k]], v]) for k, v in samples.items()}, n


###############################################################################
# Sympy helpers
###############################################################################


def _rational(expr: sympy.Expr) -> sympy.Expr:
    """Exact rationals instead of floats, which make sympy's solvers unreliable."""
    floats = expr.atoms(sympy.Float)
    if not floats:
        return expr
    return _xreplace(expr, {f: sympy.nsimplify(f, rational=True) for f in floats})


def _xreplace(expr: sympy.Expr, rule: Mapping[Any, sympy.Basic]) -> sympy.Expr:
    return cast(sympy.Expr, expr.xreplace(dict(rule)))


def _names(expr: sympy.Basic) -> set[str]:
    return {str(s) for s in expr.free_symbols}


def _ordered_args(expr: sympy.Expr, order: Sequence[str]) -> list[str]:
    names = _names(expr)
    return [k for k in order if k in names]


def _terms(eq: sympy.Expr) -> tuple[sympy.Expr, ...]:
    return tuple(sympy.Add.make_args(sympy.expand(eq)))


def _is_zero(expr: sympy.Expr) -> bool:
    if expr == 0 or sympy.expand(expr) == 0:
        return True
    return sympy.simplify(expr) == 0


def _run_solve(
    kind: _solve_worker.Kind,
    eqs: list[sympy.Expr],
    unknowns: list[sympy.Symbol],
    timeout: float | None,
) -> list[dict[sympy.Symbol, sympy.Expr]]:
    """Run a sympy solve stage, in a killable child process if `timeout` is set."""
    if timeout is None:
        return _solve_worker.solve(kind, eqs, unknowns)
    payload = f"{kind}\n{sympy.srepr(eqs)}\n{sympy.srepr(unknowns)}"
    try:
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-P", str(Path(_solve_worker.__file__))],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        msg = f"sympy.{kind} did not finish within {timeout} s"
        raise TimeoutError(msg) from e
    if proc.returncode != 0:
        last = (proc.stderr.strip().splitlines() or [""])[-1]
        if last.startswith("NotImplementedError"):
            raise NotImplementedError(last)
        msg = f"sympy.{kind} failed in the child process: {last}"
        raise RuntimeError(msg)
    result = eval(proc.stdout, dict(vars(sympy)))  # noqa: S307  # srepr from our child
    return [
        {
            cast(sympy.Symbol, pair.args[0]): cast(sympy.Expr, pair.args[1])
            for pair in cast(sympy.Tuple, b).args
        }
        for b in result
    ]


###############################################################################
# Problem setup
###############################################################################


class _NoStateSolution(ValueError):
    """The states solve gave no usable branch, `solve_for="auto"` falls back."""


@dataclass(frozen=True, kw_only=True)
class _Laws:
    conserved: dict[str, dict[str, int]]
    eliminated: list[str]  # one per law, in the order of `conserved`


@dataclass(kw_only=True)
class _Setup:
    model: KineticModelBuilder
    variables: list[str]
    parameters: list[str]  # every model parameter, incl. initial assignments
    data: list[str]
    eqs: dict[str, sympy.Expr]  # expanded, rational, zeroed; per variable
    stoich: list[sympy.Expr]  # unexpanded zeroed eqs, in terms of the reactions
    reactions: list[sympy.Symbol]
    constant: list[str]  # variables with rhs ≡ 0
    nominal: dict[str, float]  # every parameter, data and variable
    reads: dict[str, set[str]]  # initial assignment -> names it reads, transitively
    zero: tuple[str, ...]


def _check_names(kind: str, names: Iterable[str], allowed: Iterable[str]) -> None:
    if unknown := sorted(set(names) - set(allowed)):
        msg = f"Unknown names in {kind}: {unknown}"
        raise ValueError(msg)


def _setup(
    model: KineticModelBuilder,
    *,
    zero: Sequence[str],
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None,
) -> _Setup:
    if surrogates := list(model.get_raw_surrogates(as_copy=False)):
        msg = f"Surrogates {surrogates} have no closed form"
        raise ValueError(msg)
    if hidden := list(model.get_raw_hidden_states(as_copy=False)):
        msg = f"Hidden states / NN blocks {hidden} have no closed form"
        raise ValueError(msg)

    variables = model.get_variable_names()
    parameters = model.get_parameter_names()
    data = list(model.get_raw_data())
    _check_names("zero", zero, [*parameters, *data])

    sym = to_symbolic_model(model, expand=True, custom_fns=custom_fns)
    raw = to_symbolic_model(model, expand=False, custom_fns=custom_fns)
    raw_eqs = {k: _rational(eq) for k, eq in zip(variables, sym.eqs, strict=True)}

    time = sympy.Symbol("time")
    if reads_time := [k for k, eq in raw_eqs.items() if time in eq.free_symbols]:
        msg = f"The rhs of {reads_time} reads time, so there is no steady state"
        raise ValueError(msg)
    read_data = set().union(*(_names(eq) for eq in raw_eqs.values())) & set(data)
    if unzeroed := sorted(read_data - set(zero)):
        msg = f"The rhs reads the data {unzeroed}; list them in `zero`"
        raise ValueError(msg)

    zeros = {sympy.Symbol(k): sympy.Integer(0) for k in zero}
    eqs = {k: _xreplace(eq, zeros) for k, eq in raw_eqs.items()}
    constant = [k for k, eq in eqs.items() if _is_zero(eq)]

    stoich = [_rational(eq) for eq in raw.eqs]
    intermediates = {sympy.Symbol(k) for k in raw.intermediates}
    reactions = sorted(
        set().union(*(eq.free_symbols for eq in stoich)) & intermediates, key=str
    )
    # reactions that `zero` switches off don't count for the conservation
    # laws: the zeroed system can conserve more than the model
    off = {
        r: sympy.Integer(0)
        for r in reactions
        if _is_zero(
            _xreplace(
                _rational(cast(sympy.Expr, raw.substitute_intermediates(r))), zeros
            )
        )
    }
    stoich = [_xreplace(eq, off) for eq in stoich]
    reactions = [r for r in reactions if r not in off]

    # `get_args` can't hold array data, the cache has every parameter value,
    # initial assignments included
    cache = model._cache or model._create_cache()  # noqa: SLF001
    nominal = (
        {k: float(cache.all_parameter_values[k]) for k in parameters}
        | {k: float(v) for k, v in model.get_initial_conditions().items()}
        | dict.fromkeys(data, 0.0)
    )
    return _Setup(
        model=model,
        variables=variables,
        parameters=parameters,
        data=data,
        eqs=eqs,
        stoich=stoich,
        reactions=cast(list[sympy.Symbol], reactions),
        constant=constant,
        nominal=nominal,
        reads=_initial_assignment_reads(model),
        zero=tuple(zero),
    )


def _initial_assignment_reads(model: KineticModelBuilder) -> dict[str, set[str]]:
    """Every name each initial assignment depends on, through derived values too."""
    direct: dict[str, set[str]] = {
        k: set(d.args) for k, d in model.get_raw_derived(as_copy=False).items()
    } | {k: set(r.args) for k, r in model.get_raw_reactions(as_copy=False).items()}
    assignments: list[str] = []
    for k, p in model.get_raw_parameters(as_copy=False).items():
        if isinstance(p.value, InitialAssignment):
            direct[k] = set(p.value.args)
            assignments.append(k)
    for k, v in model.get_raw_variables(as_copy=False).items():
        if isinstance(v.initial_value, InitialAssignment):
            direct[k] = set(v.initial_value.args)
            assignments.append(k)

    def closure(name: str) -> set[str]:
        seen: set[str] = set()
        todo = list(direct[name])
        while todo:
            if (k := todo.pop()) not in seen:
                seen.add(k)
                todo.extend(direct.get(k, ()))
        return seen

    return {k: closure(k) for k in assignments}


def _refuse_cycles(s: _Setup, solved: Iterable[str], readers: Iterable[str]) -> None:
    """The closed form can't feed an initial assignment it reads itself."""
    solved = set(solved)
    for k in readers:
        if bad := sorted(s.reads.get(k, set()) & solved):
            msg = (
                f"The initial assignment of {k!r} reads the solved {bad}, which "
                "would make the closed form circular"
            )
            raise ValueError(msg)


def _stoichiometry(s: _Setup, species: list[str]) -> sympy.Matrix:
    """Stoichiometric matrix of `species` (rows) w.r.t. the model's reactions."""
    idx = [s.variables.index(k) for k in species]
    rows = sympy.Matrix([s.stoich[i] for i in idx])
    if not s.reactions:
        return sympy.zeros(len(species), 0)
    n = rows.jacobian(s.reactions)
    remainder = rows - n * sympy.Matrix(s.reactions)
    if any(not _is_zero(r) for r in remainder):
        msg = (
            "The rhs isn't a linear combination of the reactions, so the "
            "conservation laws can't be detected; pass `conserved=`"
        )
        raise ValueError(msg)
    return n


def _unique_name(base: str, taken: set[str]) -> str:
    name, i = base, 1
    while name in taken:
        i += 1
        name = f"{base}_{i}"
    return name


def _integer_row(row: Sequence[sympy.Rational]) -> list[int]:
    lcm = sympy.ilcm(1, *(int(sympy.denom(c)) for c in row))
    ints = [int(c * lcm) for c in row]
    gcd = math.gcd(*ints) or 1
    return [c // gcd for c in ints]


def _conservation_basis(n: sympy.Matrix) -> list[tuple[int, list[int]]]:
    """Integer basis of the left null space of the numeric stoichiometry `n`.

    Returns `(eliminated, coefficients)` per law: the rref is taken with the
    species reversed, so every law eliminates its last species (row index of
    `n`), which no other law contains. Coefficients are primitive integers.
    """
    basis = n.T.nullspace()
    if not basis:
        return []
    laws = sympy.Matrix.hstack(*basis).T[:, ::-1]
    reduced, pivots = laws.rref()
    reduced = reduced[:, ::-1]
    n_species = n.rows
    return [
        (n_species - 1 - pivot, _integer_row(list(reduced.row(i))))
        for i, pivot in enumerate(pivots)
    ]


def _auto_laws(s: _Setup, species: list[str]) -> _Laws:
    n = _stoichiometry(s, species)
    if n.free_symbols:
        msg = (
            "The stoichiometries depend on parameters or states, so the "
            "conservation laws can't be detected; pass `conserved=`"
        )
        raise ValueError(msg)
    taken = set(s.model.ids)
    conserved: dict[str, dict[str, int]] = {}
    eliminated: list[str] = []
    for pivot, row in _conservation_basis(n):
        elim = species[pivot]
        name = _unique_name(f"{elim}_tot", taken)
        taken.add(name)
        conserved[name] = {k: c for k, c in zip(species, row, strict=True) if c}
        eliminated.append(elim)
    return _Laws(conserved=conserved, eliminated=eliminated)


def _user_laws(s: _Setup, species: list[str], user: dict[str, list[str]]) -> _Laws:
    ids = set(s.model.ids)
    if taken := sorted(set(user) & ids):
        msg = f"Names of conserved totals {taken} already exist in the model"
        raise ValueError(msg)
    for name, members in user.items():
        _check_names(f"conserved[{name!r}]", members, s.variables)
        if constant := sorted(set(members) & set(s.constant)):
            msg = f"conserved[{name!r}]: {constant} have rhs ≡ 0; leave them out"
            raise ValueError(msg)
        if len(set(members)) != len(members) or not members:
            msg = f"conserved[{name!r}] must list distinct species"
            raise ValueError(msg)
        total = sympy.Add(*(s.eqs[k] for k in members))
        if not _is_zero(total):
            msg = f"conserved[{name!r}]: the rhs of {members} doesn't sum to 0"
            raise ValueError(msg)

    coefficients = sympy.Matrix(
        [[int(k in members) for k in species] for members in user.values()]
    )
    expected = len(species) - _stoichiometry(s, species).rank(simplify=True)
    if len(user) != expected or (user and coefficients.rank() != len(user)):
        msg = (
            f"`conserved` must give {expected} independent laws (number of "
            f"non-constant states minus the rank of the stoichiometric matrix), "
            f"got {len(user)}" + (f" of rank {coefficients.rank()}" if user else "")
        )
        raise ValueError(msg)

    eliminated: list[str] = []
    for members in user.values():
        free = [k for k in species if k in members and k not in eliminated]
        eliminated.append(free[-1])
    cols = [species.index(k) for k in eliminated]
    if user and coefficients.extract(list(range(len(user))), cols).det() == 0:
        msg = (
            f"The laws in `conserved` can't each eliminate their last species "
            f"{eliminated}; reorder or recombine them"
        )
        raise ValueError(msg)
    return _Laws(
        conserved={name: dict.fromkeys(members, 1) for name, members in user.items()},
        eliminated=eliminated,
    )


def _totals(
    s: _Setup, laws: _Laws
) -> tuple[dict[str, float], dict[str, tuple[sympy.Expr, list[str]]]]:
    """Nominal totals, plus closed forms of those reading initial assignments."""
    raw = s.model.get_raw_variables(as_copy=False)
    allowed = set(s.parameters) | set(s.data)
    totals: dict[str, float] = {}
    assignments: dict[str, tuple[sympy.Expr, list[str]]] = {}
    for name, coefficients in laws.conserved.items():
        totals[name] = sum(c * s.nominal[k] for k, c in coefficients.items())
        if not any(
            isinstance(raw[k].initial_value, InitialAssignment) for k in coefficients
        ):
            continue
        expr = sympy.Integer(0)
        for k, c in coefficients.items():
            init = raw[k].initial_value
            if not isinstance(init, InitialAssignment):
                expr += c * _rational(sympy.Float(init))
                continue
            if bad := sorted(set(init.args) - allowed):
                msg = (
                    f"The initial assignment of {k!r} reads {bad}; the total "
                    f"{name!r} can only derive from parameters and data"
                )
                raise ValueError(msg)
            parsed = fn_to_sympy_expr(
                init.fn, origin=k, model_args=list_of_symbols(init.args)
            )
            if parsed is None:
                msg = f"Can't parse the initial assignment of {k!r} for {name!r}"
                raise ValueError(msg)
            expr += c * _rational(parsed)
        order = [*s.parameters, *s.data]
        assignments[name] = (expr, _ordered_args(expr, order))
    return totals, assignments


def _symbol(name: str, value: float) -> sympy.Symbol:
    return (
        sympy.Symbol(name, positive=True)
        if value > 0
        else sympy.Symbol(name, real=True)
    )


###############################################################################
# Solves
###############################################################################


def _select(
    problem: _Problem,
    solutions: list[dict[str, sympy.Expr]],
    branch: int | None,
) -> dict[str, sympy.Expr]:
    samples, n = _exactness_samples(problem)
    if branch is not None:
        if not 0 <= branch < len(solutions):
            msg = f"branch={branch}, but there are {len(solutions)} solutions"
            raise ValueError(msg)
        chosen = solutions[branch]
        values = _evaluate(chosen, problem.inputs, samples, n)
        if not _exact(problem, chosen, samples, values, n).all():
            msg = f"Solution branch {branch} doesn't solve the steady state"
            raise ValueError(msg)
        return chosen

    candidates: list[int] = []
    for i, sol in enumerate(solutions):
        values = _evaluate(sol, problem.inputs, samples, n)
        if not _exact(problem, sol, samples, values, n).all():
            continue
        if _positive({k: v[:1] for k, v in values.items()}, 1).all():
            candidates.append(i)
    if not candidates:
        msg = (
            f"None of the {len(solutions)} solution branches is exact and "
            "positive at the nominal values"
        )
        raise _NoStateSolution(msg)
    if len(candidates) > 1:
        listing = "\n".join(f"  branch={i}: {solutions[i]}" for i in candidates)
        msg = f"Several positive solution branches, pick one with `branch=`:\n{listing}"
        raise ValueError(msg)
    return solutions[candidates[0]]


def _solve_states(
    s: _Setup,
    laws: _Laws,
    totals: dict[str, float],
    total_assignments: dict[str, tuple[sympy.Expr, list[str]]],
    species: list[str],
    *,
    branch: int | None,
    timeout: float | None,
) -> AnalyticalSteadyState:
    if not species:
        msg = "Every state has rhs ≡ 0, there is nothing to solve for"
        raise _NoStateSolution(msg)
    eqs = [s.eqs[k] for k in species if k not in laws.eliminated]
    eqs += [
        sympy.Add(*(c * sympy.Symbol(k) for k, c in coefficients.items()))
        - sympy.Symbol(name)
        for name, coefficients in laws.conserved.items()
    ]

    used = set().union(*(_names(eq) for eq in [*eqs, *s.eqs.values()])) - set(species)
    order = [*s.parameters, *totals, *s.variables]
    inputs = tuple(k for k in order if k in used)
    nominal = {k: totals[k] if k in totals else s.nominal[k] for k in inputs}

    assumed = {sympy.Symbol(k): sympy.Symbol(k, positive=True) for k in species} | {
        sympy.Symbol(k): _symbol(k, nominal[k]) for k in inputs
    }
    plain = {v: k for k, v in assumed.items()}
    _refuse_cycles(s, species, inputs)
    unknowns = [assumed[sympy.Symbol(k)] for k in species]
    try:
        raw = _run_solve(
            "solve", [_xreplace(eq, assumed) for eq in eqs], unknowns, timeout
        )
    except NotImplementedError as e:
        raise _NoStateSolution(str(e)) from e

    solutions: list[dict[str, sympy.Expr]] = []
    for sol in raw:
        if set(sol) != set(unknowns):
            continue  # a parametric family, not a closed form
        values = {str(k): sympy.cancel(v.xreplace(plain)) for k, v in sol.items()}
        if any(_names(v) & set(species) for v in values.values()):
            continue
        solutions.append({k: values[k] for k in species})
    if not solutions:
        msg = "sympy found no closed form for the states"
        raise _NoStateSolution(msg)

    problem = _Problem(
        eqs=tuple(s.eqs[k] for k in s.variables),
        terms=tuple(_terms(s.eqs[k]) for k in s.variables),
        unknowns=tuple(species),
        inputs=inputs,
        nominal=nominal,
        total_assignments=total_assignments,
    )
    return AnalyticalSteadyState(
        expressions=_select(problem, solutions, branch),
        solutions=solutions,
        solved_for="states",
        conserved=laws.conserved,
        totals=totals,
        zero=s.zero,
        _problem=problem,
    )


def _affine_in(eq: sympy.Expr, p: sympy.Symbol) -> bool:
    return p in eq.free_symbols and p not in sympy.diff(eq, p).free_symbols


def _auto_parameters(
    s: _Setup, eqs: list[sympy.Expr], exclude: Sequence[str]
) -> list[str]:
    """One parameter per balance, preferring those only in its consumption terms.

    A parameter costs 0 for a balance if it only appears in that balance's
    negative (consumption) terms, else 1 (AlyssaPetit's outflux preference,
    which gives non-negative closed forms); its terms in other balances don't
    count. Parameters read by initial assignments are skipped (circular).
    """
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415  # scipy loads lazily

    raw = s.model.get_raw_parameters(as_copy=False)
    used = set().union(*(_names(eq) for eq in eqs))
    eligible = [
        k
        for k in s.parameters
        if k in used
        and k not in exclude
        and not isinstance(raw[k].value, InitialAssignment)
        and not any(k in reads for reads in s.reads.values())
        and s.nominal[k] != 0
    ]
    if len(eligible) < len(eqs):
        msg = (
            f"Only {len(eligible)} parameters ({eligible}) can be solved for "
            f"{len(eqs)} balances; pass `solve_for=[...]`"
        )
        raise ValueError(msg)

    infeasible = float(len(eqs) * len(eligible) + 1)
    eps = 1.0 / infeasible  # tie-break by model order, sums stay below 1
    cost = np.full((len(eqs), len(eligible)), infeasible)
    for i, eq in enumerate(eqs):
        terms = _terms(eq)
        for j, k in enumerate(eligible):
            p = sympy.Symbol(k)
            if not _affine_in(eq, p):
                continue
            signs = [
                bool(t.as_coeff_Mul()[0].is_negative)
                for t in terms
                if p in t.free_symbols
            ]
            cost[i, j] = (0.0 if all(signs) else 1.0) + j * eps
    rows, cols = linear_sum_assignment(cost)
    if (cost[rows, cols] >= infeasible).any():
        msg = (
            f"No assignment of one parameter per balance in which each balance "
            f"is affine in its parameter (candidates {eligible}); pass "
            "`solve_for=[...]`"
        )
        raise ValueError(msg)
    chosen = {eligible[j] for j in cols}
    return [k for k in s.parameters if k in chosen]


def _solve_parameters(
    s: _Setup,
    laws: _Laws,
    species: list[str],
    solve_for: Sequence[str] | None,
    *,
    exclude: Sequence[str],
    timeout: float | None,
) -> AnalyticalSteadyState:
    eqs = [s.eqs[k] for k in species if k not in laws.eliminated]
    if not eqs:
        msg = "There is no independent balance to solve for parameters"
        raise ValueError(msg)
    auto = solve_for is None
    names = _auto_parameters(s, eqs, exclude) if solve_for is None else list(solve_for)
    unknowns = [sympy.Symbol(k) for k in names]

    _refuse_cycles(s, names, s.reads)
    jac = sympy.Matrix(eqs).jacobian(unknowns)
    if nonlinear := sorted(set(names) & _names(jac)):
        msg = f"The balances are not jointly linear in {nonlinear}"
        raise ValueError(msg)
    raw = _run_solve("linsolve", eqs, unknowns, timeout)
    if not raw:
        msg = f"The balances have no solution for {names}"
        raise ValueError(msg)
    expressions = {k: sympy.cancel(raw[0][sympy.Symbol(k)]) for k in names}
    if free := sorted(
        set().union(*(_names(v) for v in expressions.values())) & set(names)
    ):
        msg = f"The solution for {names} is not unique, {free} stay free"
        raise ValueError(msg)

    used = set().union(*(_names(eq) for eq in s.eqs.values())) - set(names)
    inputs = tuple(k for k in [*s.parameters, *s.variables] if k in used)
    problem = _Problem(
        eqs=tuple(s.eqs[k] for k in s.variables),
        terms=tuple(_terms(s.eqs[k]) for k in s.variables),
        unknowns=tuple(names),
        inputs=inputs,
        nominal={k: s.nominal[k] for k in inputs},
        total_assignments={},
    )
    samples, n = _exactness_samples(problem)
    values = _evaluate(expressions, inputs, samples, n)
    if not _exact(problem, expressions, samples, values, n).all():
        msg = f"The solution for {names} doesn't solve the steady state"
        raise ValueError(msg)
    if not _positive({k: v[:1] for k, v in values.items()}, 1).all():
        nominal = {k: complex(v[0]) for k, v in values.items()}
        msg = f"The solved parameters aren't all positive at the nominal values: {nominal}"
        if auto:
            raise ValueError(msg + "; pass `solve_for=[...]`")
        warnings.warn(msg, stacklevel=3)

    return AnalyticalSteadyState(
        expressions=expressions,
        solutions=[expressions],
        solved_for="parameters",
        conserved=laws.conserved,
        totals={},
        zero=s.zero,
        _problem=problem,
    )


###############################################################################
# Entry point
###############################################################################


def analytical_steady_state(
    model: KineticModelBuilder,
    *,
    conserved: dict[str, list[str]] | None = None,
    zero: Sequence[str] = (),
    exclude: Sequence[str] = (),
    solve_for: Literal["auto", "states"] | Sequence[str] = "auto",
    branch: int | None = None,
    timeout: float | None = 60.0,
    custom_fns: dict[str, sympy.Expr | list[sympy.Expr]] | None = None,
) -> AnalyticalSteadyState:
    """Solve N·v(x, p) = 0 plus conservation laws symbolically.

    With the states solved for, `AnalyticalSteadyState.apply` makes the
    initial conditions closed-form initial assignments, so every simulation
    starts at the steady state (no pre-equilibration). The conservation laws
    replace one balance each; their totals (computed from the initial
    conditions) become new parameters. If sympy finds no positive closed form
    for the states, a set of parameters can be solved for instead, which then
    become functions of the other parameters and the states' initial values.

    Parameters
    ----------
    model
        Model to solve. Surrogates, hidden states, a rhs reading time and
        data not listed in `zero` are refused
    conserved
        Conservation laws as total name -> species with coefficient 1. If
        given, exactly these laws are used: they must number the non-constant
        states minus the rank of the stoichiometric matrix. By default they
        are detected from the (numeric) stoichiometric matrix, each named
        after the species it eliminates (`<species>_tot`)
    zero
        Parameter or data names set to 0 for the solve, e.g. a stimulus.
        `apply` keeps their model values, so the applied model starts at the
        steady state without the stimulus and then runs with it
    exclude
        Parameters never solved for
    solve_for
        `"states"`, a list of parameters to solve for, or `"auto"`: states
        first, then (no closed form, no positive branch or timeout) one
        automatically chosen parameter per independent balance
    branch
        Index into `AnalyticalSteadyState.solutions`, if several branches
        are positive at the nominal values
    timeout
        Seconds per sympy solve, run in a child process that is killed on
        expiry. `"auto"` can take up to twice as long. None solves in-process
        without a limit
    custom_fns
        Sympy expressions for functions that can't be parsed from source

    Returns
    -------
    AnalyticalSteadyState
        The closed form. A UserWarning is emitted if it isn't positive and
        exact at all of 100 samples around the nominal values (see
        `AnalyticalSteadyState.check_positivity`)

    Raises
    ------
    ValueError
        If the model is unsupported, a name is unknown, the conservation laws
        are invalid, or no (unique) positive closed form was found
    TimeoutError
        If `solve_for="states"` and sympy didn't finish within `timeout`

    """
    _check_names("exclude", exclude, model.get_parameter_names())
    if isinstance(solve_for, str) and solve_for not in ("auto", "states"):
        msg = f"solve_for must be 'auto', 'states' or a list of parameters, got {solve_for!r}"
        raise ValueError(msg)
    params: list[str] | None = None
    if not isinstance(solve_for, str):
        params = list(solve_for)
        _check_names("solve_for", params, model.get_parameter_names())
        if branch is not None:
            msg = "`branch` selects a state solution, it can't be combined with parameters"
            raise ValueError(msg)
        if clash := sorted(set(params) & (set(zero) | set(exclude))):
            msg = f"Can't solve for {clash}, they are in `zero` / `exclude`"
            raise ValueError(msg)
        raw = model.get_raw_parameters(as_copy=False)
        if assigned := [
            k for k in params if isinstance(raw[k].value, InitialAssignment)
        ]:
            msg = f"Can't solve for {assigned}, they are initial assignments"
            raise ValueError(msg)

    s = _setup(model, zero=zero, custom_fns=custom_fns)
    species = [k for k in s.variables if k not in s.constant]
    laws = (
        _auto_laws(s, species)
        if conserved is None
        else _user_laws(s, species, conserved)
    )

    if params is not None:
        result = _solve_parameters(
            s, laws, species, params, exclude=exclude, timeout=timeout
        )
    else:
        totals, total_assignments = _totals(s, laws)
        try:
            result = _solve_states(
                s,
                laws,
                totals,
                total_assignments,
                species,
                branch=branch,
                timeout=timeout,
            )
        except _NoStateSolution as e:
            if solve_for == "states":
                raise ValueError(str(e)) from None
            result = _solve_parameters(
                s, laws, species, None, exclude=exclude, timeout=timeout
            )
        except TimeoutError:
            if solve_for == "states":
                raise
            result = _solve_parameters(
                s, laws, species, None, exclude=exclude, timeout=timeout
            )

    check = result.check_positivity(n_samples=100, seed=0)
    if len(check.failures):
        warnings.warn(
            f"The closed form is not positive and exact at "
            f"{len(check.failures)} of 100 samples around the nominal values "
            "(see `check_positivity`)",
            stacklevel=2,
        )
    return result
