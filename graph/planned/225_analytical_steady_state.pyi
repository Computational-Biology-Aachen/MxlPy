"""Closed-form (analytical) steady state: solve N·v(x, p) = 0 plus conservation laws symbolically.

Module: mxlpy.symbolic
Issue: 225
Title: analytical_steady_state

Spec: misc/mxlpy-research/features/accepted/analytical_steady_state.md (D2D arSteadyStateAnalytical /
AlyssaPetit, Rosenblatt et al. 2016, Front. Cell Dev. Biol. 4:41). No skeleton in src yet: the symbols
below are the planned API (stub syntax); the implementation lives in a new `src/mxlpy/symbolic/_steady_state.py`,
exported from `mxlpy.symbolic` (`__all__`).

Grill decisions (2026-12-08, auto):
- Scope / modes: `solve_for="states"` = sympy.solve for the states; a list = solve for exactly those parameters;
  `"auto"` = states first, on failure / timeout / no positive branch the automatic parameter solve below. Input is a
  `KineticModelBuilder` (to_symbolic_model's constraint), eqs from `to_symbolic_model(model, expand=True,
  custom_fns=...)`. SIGNATURE (fresh API, vs the issue): keyword-only `custom_fns` (passthrough, needed for
  unparseable fns), `branch`, `exclude` (parameters never solved for, AlyssaPetit's `neglect`; not `fixed`,
  which clashes with fit's `fixed: Mapping[str, float]` in graph lint); `timeout: float | None = 60.0`; the
  spec's `neglect=` example means the issue's `zero=`. (auto)
- Refuse (ValueError, one test each): surrogates, hidden states / NN blocks, eqs that read `time`, data (external)
  symbols not listed in `zero`, unknown names in `zero` / `exclude` / `solve_for` / `conserved`. (auto)
- `zero` (parameter or data names) is substituted with 0 for the solve and for every check (exactness, positivity),
  and only there: `apply` leaves their model values untouched, so the applied model starts at the stimulus-off
  steady state and runs with its nominal stimulus (D2D `replacements`). Docs state that `expressions` are the
  steady state of the zeroed system, not of the applied model's nominal parameters. (auto, researched: D2D
  replacements / AlyssaPetit injections / PEtab preequilibration conditions all do exactly this)
- Symbol assumptions before solving: states `positive=True`; parameters `positive=True` if their nominal value is
  > 0, else `real=True` (zeroed ones are gone). This prunes non-physical branches inside sympy. (auto, from DA)
- Conservation laws, auto: N = Jacobian of the unexpanded eqs (`expand=False`) w.r.t. the reaction symbols. Must
  be numeric for auto-detection (parameter / dynamic stoichiometries → ValueError asking for `conserved=`).
  Exact rational left null space, rref with the species columns REVERSED, scaled to integers: each law eliminates
  its last species in model order, which has coefficient 0 in every other law. Totals named
  `<eliminated species>_tot` (suffix `_2`, `_3`… on collision with any model name). A single-species law (rhs ≡ 0)
  adds no total: that state keeps its IC and is just substituted as a constant. (auto, researched: AlyssaPetit /
  dMod2 / Catalyst eliminate the last (non-pivot) species; AMICI names totals by the eliminated species `tcl_<x>`,
  which is collision-free by construction unlike `<first species>_tot`)
- Conservation laws, user `conserved={name: [species]}`: coefficients 1, validated exactly (sum of the rhs
  simplifies to 0, else ValueError). If given, ONLY these laws are used (no span merge with auto laws); ValueError
  if their count / rank differs from n_states - rank(N) (system would be under- or overdetermined). Eliminated
  species per user law = its last species in model order not eliminated by an earlier law. (auto, from DA: the
  merge logic is complexity for a rare case)
- Totals' values: c·x0 with x0 from `model.get_initial_conditions()`. If an IC entering a total is itself an
  InitialAssignment, the total becomes an InitialAssignment too: c · (sympy form of those ICs, via the existing
  fn→sympy parser), compiled with `compile_fn`; ValueError if that fn can't be parsed. (auto, DA: a frozen float
  would go stale when the IC's parameters are fitted. Rejected DA's "total = InitialAssignment of the variables'
  ICs": circular, the ICs are themselves set from the total.)
- States solve: `sympy.solve(independent eqs + laws, states, dict=True)`. All returned branches are kept in
  `solutions` (each `dict[str, sympy.Expr]`, post-processed with `sympy.cancel` only, never `simplify`).
  Candidates = branches that pass the exactness check and are real and > 0 at the nominal values. `expressions` =
  the unique candidate; several → ValueError listing them unless `branch=` (index into `solutions`) picks one;
  none → ValueError ("auto": go to the parameter solve). After selection, `analytical_steady_state` runs
  `check_positivity(n_samples=100, seed=0)` and emits a UserWarning if any sample fails, so a branch that is only
  locally positive doesn't pass silently. (auto, researched: Catalyst hc_steady_states drops negative / complex
  roots; no tool raises on several positive ones; DA: nominal-only selection is local → the built-in sample check)
- Parameter solve (list or "auto"): equations = the n - n_laws independent balances (laws contain no parameters,
  states stay free). "auto" picks one parameter per equation by `scipy.optimize.linear_sum_assignment` over
  equations × eligible parameters (eligible: in the expanded eqs, nominal ≠ 0, not in `zero` / `exclude`, not a
  total, the equation is affine in it); cost 0 if the parameter appears only in that state's consumption
  (negative) terms (AlyssaPetit's outflux preference → non-negative closed forms), 1 if it also appears elsewhere,
  ties broken by model order; infeasible assignment → ValueError suggesting `solve_for=[...]`. Then require joint
  linearity (Jacobian of the equations w.r.t. the chosen parameters is free of them) and solve with
  `sympy.linsolve`; a unique solution is required. "auto" also requires every solved parameter > 0 at the nominal
  values (ValueError suggesting an explicit list otherwise); an explicit list only warns. Solved parameters become
  functions of the remaining parameters and the states' initial values (InitialAssignments may read variable ICs,
  `_ode_builder.py` ~410-500), so the states' ICs are the free steady-state values (AlyssaPetit's `init_X`).
  (auto, researched: AlyssaPetit cuts dependency-graph cycles with a type 1/2/3 ranking, not matching; the
  assignment with the outflux cost is a cheap deterministic approximation. DA argued for dropping "auto" parameter
  selection from v1 (issue rates robust AlyssaPetit "high effort") — kept because the issue asks for automatic
  choice, but restricted to the assignment above with loud failures; rejected: full AlyssaPetit cycle cutting,
  ratio parameters, LP.)
- Exactness check (inside the solve, per branch): float evaluation of the residual of all eqs (with `zero`) at the
  nominal values plus 5 log-uniform samples (factor 10, seed 0); pass if |rhs_i| ≤ 1e-9 · max(1, largest |flux
  term| of eq i) for every i. One code path. (auto, DA: rejected the Schwartz–Zippel exact-rational path, brittle
  on radicals and a second code path)
- Timeout: `timeout=None` solves in-process; otherwise each sympy solve stage runs in a killable child process:
  `multiprocessing.get_context("spawn")` Process + Queue, `join(timeout)`, `terminate()` on expiry. Payload and
  result are plain strings (`sympy.srepr`), rebuilt in the parent; the worker function lives in a module that
  imports only sympy (measure the spawn start-up; if mxlpy's package import makes it > ~1 s, keep the worker out of
  the mxlpy import chain). Not `parallel.parallelise_keyless` (it returns an empty list on timeout, would land in
  a user's active `Pool`, and pickles custom_fns closures). On expiry: "states" → TimeoutError; "auto" → parameter
  solve with its own `timeout`, so "auto" can take up to 2 × timeout (documented). (auto, researched: D2D /
  AlyssaPetit / AMICI have no timeout, dMod2's walltime is cooperative and can't stop one sympy call; DA: the
  parallel-module pitfalls above)
- `check_positivity(n_samples=1000, *, spread=10.0, seed=None) -> PositivityCheck`: parameters log-uniform within
  factor `spread` around nominal (zero-valued and zeroed parameters stay 0; negative nominal: same factor on |p|,
  sign kept); for parameter mode the states' ICs are sampled the same way. Checks the solved quantities (states or
  parameters) > 0 and the exactness criterion above. `PositivityCheck`: `fraction_positive`, `fraction_exact`,
  `failures` (DataFrame of the failing samples: inputs + solved values). (auto, researched: log-uniform is the
  PEtab / pyPESTO convention; a decade is narrower than fit bounds, hence the parameter)
- `apply(model) -> KineticModelBuilder`: a deep copy; totals added as parameters (float or InitialAssignment, see
  above); every solved variable's initial value (states mode) or solved parameter's value (parameter mode) =
  `InitialAssignment(fn=meta.sympy_tools.compile_fn(expr, args, name=f"ss_{name}"), args=<free symbols in model
  order>)` — introspectable, so serialize / codegen / LaTeX keep working. Raises if `model` lacks a name the
  expressions read. Docs: the eliminated / solved states' ICs are no longer free (fit the totals instead); a later
  `update_variable` on such a state replaces the closed form with a float (normal MxlPy semantics, pinned by a
  test). Sensitivities flow through the existing initial-assignment chain rule; no exact symbolic steady-state
  sensitivity API in v1 (the closed form makes it exact up to that machinery). (auto)
- Result `AnalyticalSteadyState` (frozen dataclass): `expressions: dict[str, sympy.Expr]`, `solutions:
  list[dict[str, sympy.Expr]]`, `solved_for: Literal["states", "parameters"]`, `conserved: dict[str, dict[str,
  int]]` (total name → species coefficients), `totals: dict[str, float]`, `zero: tuple[str, ...]`, plus private
  fields for the symbolic model needed by the checks. (auto)
- Tests: closed form vs numeric steady state (`scan.steady_state`) at sampled parameters, relative error ≤ 1e-6
  (max over states of |x_closed - x_num| / max(|x_num|, 1e-12)); a model with a conserved moiety (auto names,
  collision suffix); user `conserved` (valid, invalid, wrong count); an IC that is an InitialAssignment before
  apply; quadratic with two positive branches (ValueError, `branch=`); timeout actually killing a hard solve
  (small timeout); parameter mode (list + auto, negative-solution refusal); applied model has rhs ≈ 0 at t=0,
  survives serialize round trip, and fits with a few free parameters; each refusal above. A docs section next to
  the existing symbolic docs. (auto)
Fold-ins:
- none. `qa._n_conservation_relations` (qa.py:124) stays a numpy rank count: the QA report wants speed, the exact
  rational null space is only needed here.
Devil's advocate: frozen totals → InitialAssignment totals when ICs are assignments; parameter-mode greedy
  selection → assignment with outflux cost + nominal positivity check + loud failures (kept "auto" over dropping
  it, overturnable); parallelise_keyless timeout → dedicated spawn process with srepr payloads; nominal-only branch
  selection → positive symbol assumptions + built-in 100-sample positivity warning; Schwartz–Zippel exactness →
  single float residual check; conserved span merge → user laws only; documented that `expressions` are the
  zeroed-system steady state and that solved ICs are no longer free.
Start here:
- src/mxlpy/symbolic/_steady_state.py (new) — analytical_steady_state, AnalyticalSteadyState, PositivityCheck;
  export from src/mxlpy/symbolic/__init__.py; delete this file's stub symbols once implemented (keep the header
  until the issue closes).
- src/mxlpy/symbolic/symbolic_model.py:156 — to_symbolic_model (expand=True for eqs, expand=False for N).
- src/mxlpy/meta/sympy_tools.py:300 — compile_fn for the InitialAssignments.
- Dependents to keep working: none planned; fit / forward_sensitivities / serialize on the applied model.
- Files to read: symbolic/symbolic_model.py (35-260), symbolic/__init__.py, meta/sympy_tools.py (105-345),
  _ode_builder.py (410-500 initial assignments, 1533 update_variable), _kinetic_builder.py:2065
  get_stoichiometries, scan.py:300-420 (numeric steady state oracle), forward_sensitivities/_core.py:236-300
  (initial-assignment sensitivities), qa.py:118-135.
"""

from collections.abc import Sequence
from typing import Literal

import pandas as pd
import sympy

from mxlpy._kinetic_builder import KineticModelBuilder

class PositivityCheck:
    """Outcome of `AnalyticalSteadyState.check_positivity`.

    Module: mxlpy.symbolic
    """

    fraction_positive: float
    fraction_exact: float
    failures: pd.DataFrame

class AnalyticalSteadyState:
    """Closed-form steady state of a model (states or parameters solved for).

    Module: mxlpy.symbolic
    Calls: symbolic.to_symbolic_model, meta.sympy_tools.compile_fn
    """

    expressions: dict[str, sympy.Expr]
    solutions: list[dict[str, sympy.Expr]]
    solved_for: Literal["states", "parameters"]
    conserved: dict[str, dict[str, int]]
    totals: dict[str, float]
    zero: tuple[str, ...]

    def check_positivity(
        self, n_samples: int = 1000, *, spread: float = 10.0, seed: int | None = None
    ) -> PositivityCheck:
        """Sample parameters log-uniformly around nominal; check positivity and the residual."""

    def apply(self, model: KineticModelBuilder) -> KineticModelBuilder:
        """Copy of `model` whose ICs (or solved parameters) are initial assignments of the closed form."""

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

    Module: mxlpy.symbolic
    Calls: symbolic.to_symbolic_model
    """
