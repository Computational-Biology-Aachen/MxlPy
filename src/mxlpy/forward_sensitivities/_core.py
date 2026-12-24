# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Forward and finite-difference sensitivities, see the package docstring."""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from mxlpy._computed_names import (
    _assigned_parameters,
    _check_not_computed,
    _computed_from,
    _free_parameters,
)
from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy.integrators import DefaultIntegrator, resolve_integrator
from mxlpy.integrators._events import event_parameters, model_events
from mxlpy.integrators._native.compiled import NativeBackendUnusable
from mxlpy.parallel import parallelise
from mxlpy.simulation import _own_parameters
from mxlpy.simulator import Simulator
from mxlpy.symbolic.jacobian import (
    CompiledDerivatives,
    all_parameter_values,
    compile_derivatives,
    constant_values,
)
from mxlpy.types import InitialAssignment, Result

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from mxlpy.integrators import IntegratorType
    from mxlpy.simulation import OdeSimulation, Simulation
    from mxlpy.types import Array, ArrayLike, DynamicModel, Rhs

__all__ = ["ForwardMethod", "ForwardSensitivities", "steady_state", "time_course"]

_LOGGER = logging.getLogger(__name__)
_WARNED: set[str] = set()

type ForwardMethod = Literal["auto", "forward", "finite_difference"]


@dataclass(slots=True)
class ForwardSensitivities:
    """Sensitivities of a simulation.

    Attributes
    ----------
    simulated
        Simulated values (time x variables, derived quantities and reactions)
    derivatives
        For every parameter / variable initial value, the derivative of
        `simulated` w.r.t. it, with the same shape as `simulated`
    method
        How the derivatives were computed

    """

    simulated: pd.DataFrame
    derivatives: dict[str, pd.DataFrame]
    method: Literal["forward", "finite_difference"]

    @property
    def wrt(self) -> list[str]:
        """Names of the parameters / variables differentiated w.r.t."""
        return list(self.derivatives)

    def to_array(self) -> Array:
        """Derivatives as array of shape (time, column, parameter)."""
        if not self.derivatives:
            return np.zeros((*self.simulated.shape, 0))
        return np.stack([s.to_numpy() for s in self.derivatives.values()], axis=-1)


###############################################################################
# Helpers
###############################################################################


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        _LOGGER.warning(msg)


def _step(value: float, rel: float) -> float:
    return rel * abs(value) if value != 0 else rel


def _values(model: DynamicModel, variables: pd.DataFrame) -> pd.DataFrame:
    """Variables, derived quantities and reactions, excluding parameters."""
    if isinstance(model, KineticModelBuilder):
        return model.get_args_time_course(
            variables=variables,
            include_variables=True,
            include_parameters=False,
            include_derived_parameters=False,
            include_derived_variables=True,
            include_reactions=True,
            include_surrogate_variables=True,
            include_surrogate_fluxes=True,
            include_readouts=True,
        )
    args = model.get_args_time_course(
        variables=variables,
        include_parameters=False,
        include_derived_parameters=False,
        include_derived_variables=True,
        include_diff_eqs=False,
        include_surrogate_variables=True,
        include_surrogate_targets=False,
        include_readouts=True,
    )
    extra = [c for c in args.columns if c not in variables.columns]
    return pd.concat([variables, args.loc[:, extra]], axis=1)


def _select_times(time: Array, time_points: Array) -> NDArray[np.bool_]:
    """Mask of the rows of `time` that are one of the requested time points."""
    return np.isclose(time[:, None], time_points[None, :], rtol=1e-12, atol=1e-12).any(
        axis=1
    )


def _check_names(model: DynamicModel, wrt: list[str]) -> tuple[list[str], list[str]]:
    """Split `wrt` into parameters and variables (initial values)."""
    _check_not_computed(model, wrt)
    variables = set(model.get_variable_names())
    parameters = set(_free_parameters(model))
    known = variables | parameters
    if unknown := [k for k in wrt if k not in known]:
        msg = f"Unknown parameters / variables {unknown}"
        raise ValueError(msg)
    if len(set(wrt)) != len(wrt):
        msg = "Duplicate names in parameters"
        raise ValueError(msg)
    return [k for k in wrt if k in parameters], [k for k in wrt if k in variables]


def _parameter_fd(
    model: DynamicModel, parameter: str, displacement: float, read: Callable[[], Array]
) -> Array:
    """Central difference of `read()` w.r.t. a parameter, restoring it after."""
    value = all_parameter_values(model)[parameter]
    h = _step(value, displacement)
    try:
        model.update_addressable({parameter: value + h})
        up = read()
        model.update_addressable({parameter: value - h})
        down = read()
    finally:
        model.update_addressable({parameter: value})
    return (up - down) / (2 * h)


###############################################################################
# Forward sensitivities
###############################################################################


@dataclass
class _Derivatives:
    """Evaluates the compiled derivatives for the current model parameters."""

    model: DynamicModel
    compiled: CompiledDerivatives
    _cache: object = None
    _params: Array = field(default_factory=lambda: np.empty(0))
    _consts: Array = field(default_factory=lambda: np.empty(0))

    def __post_init__(self) -> None:
        c = self.compiled
        self.n = len(self.model.get_variable_names())
        self.m = len(c.wrt)
        self.n_rhs = len(c.rhs_nonzero)
        self.rhs_idx = (
            tuple(np.array(i, dtype=np.intp) for i in zip(*c.rhs_nonzero, strict=True))
            if c.rhs_nonzero
            else None
        )
        self.out_idx = (
            tuple(np.array(i, dtype=np.intp) for i in zip(*c.out_nonzero, strict=True))
            if c.out_nonzero
            else None
        )

    def _eval(self, t: float, x: Array) -> Array:
        # Every model change replaces its cache, see `jacobian_fn`
        if (current := self.model._cache) is None or current is not self._cache:  # noqa: SLF001
            values = all_parameter_values(self.model)
            self._cache = self.model._cache  # noqa: SLF001
            self._params = np.array(
                [values[k] for k in self.model.get_addressable_names()], dtype=float
            )
            self._consts = constant_values(self.model, self.compiled.constant_names)
        with np.errstate(all="ignore"):
            out = self.compiled.fn(t, x, self._params, self._consts)
        return np.asarray(out, dtype=float)

    def rhs(self, t: float, x: Array) -> tuple[Array, Array]:
        """D rhs / d x and d rhs / d wrt."""
        full = np.zeros((self.n, self.n + self.m))
        if self.rhs_idx is not None:
            full[self.rhs_idx] = self._eval(t, x)[: self.n_rhs]
        return full[:, : self.n], full[:, self.n :]

    def outputs(self, t: float, x: Array) -> tuple[Array, Array]:
        """D outputs / d x and d outputs / d wrt."""
        full = np.zeros((len(self.compiled.outputs), self.n + self.m))
        if self.out_idx is not None:
            full[self.out_idx] = self._eval(t, x)[self.n_rhs :]
        return full[:, : self.n], full[:, self.n :]


def _time_derivatives(model: DynamicModel, outputs: list[str]) -> _Derivatives:
    """`outputs(t, x)` gives d outputs / d x and, as its one column, ∂ outputs / ∂ time."""
    from mxlpy.symbolic.jacobian import compile_derivatives  # noqa: PLC0415

    return _Derivatives(
        model, compile_derivatives(model, wrt=["time"], outputs=outputs)
    )


@dataclass
class _Setup:
    """Everything needed to integrate the forward sensitivities."""

    derivs: _Derivatives
    # The parameters the derivatives are compiled for
    compiled_wrt: list[str]
    # d (compiled wrt) / d (requested), constant in time
    chain: Array
    # d x0 / d (requested)
    s0: Array
    var_names: list[str]
    outputs: list[str]


def _raw_initial_values(model: DynamicModel) -> dict[str, float | InitialAssignment]:
    """Initial values of all states, including those of hidden-state blocks."""
    hidden: dict[str, float | InitialAssignment] = {
        **model._hidden_state_initial_values(),  # noqa: SLF001
        **model._hidden_state_initial_assignments(),  # noqa: SLF001
    }
    if isinstance(model, KineticModelBuilder):
        return {
            k: v.initial_value
            for k, v in model.get_raw_variables(as_copy=False).items()
        } | hidden
    return {
        k: v.initial_value for k, v in model.get_raw_diff_eqs(as_copy=False).items()
    } | hidden


def _initial_sources(model: DynamicModel, *, y0_from_model: bool) -> set[str] | None:
    """Free parameters initial assignments depend on, None if unknown.

    Of parameters and, if the initial values come from the model, of
    variables. Only these need the (numerical) chain-rule factors.
    """
    sources = _computed_from(model)
    out: set[str] = set()
    for k in _assigned_parameters(model):
        out |= set(sources[k])
    if not y0_from_model:
        return out
    free = set(_free_parameters(model))
    for v in _raw_initial_values(model).values():
        if not isinstance(v, InitialAssignment):
            continue
        for a in v.args:
            if a in free:
                out.add(a)
            elif a in sources:
                out |= set(sources[a])
            else:
                return None
    return out


def _chain_factors(
    model: DynamicModel,
    wrt: list[str],
    *,
    y0_from_model: bool,
    displacement: float,
) -> tuple[list[str], Array, Array]:
    """Constant chain-rule factors of the requested parameters / initial values.

    Initial assignments of parameters and variables are computed once from
    the parameters, so their derivatives are constant and taken numerically.
    Returns the parameters to compile derivatives for (the requested ones,
    then those set by initial assignments), d (compiled) / d (requested) and
    d x0 / d (requested).
    """
    pars, _ = _check_names(model, wrt)
    var_names = model.get_variable_names()
    derived = _assigned_parameters(model)
    compiled_wrt = pars + derived

    m = len(wrt)
    chain = np.zeros((len(compiled_wrt), m))
    s0 = np.zeros((len(var_names), m))
    sources = _initial_sources(model, y0_from_model=y0_from_model)

    def read() -> Array:
        values = all_parameter_values(model)
        x0 = model.get_initial_conditions()
        return np.array(
            [values[k] for k in derived]
            + [x0[k] for k in var_names] * int(y0_from_model),
            dtype=float,
        )

    # Dicts, not list.index: with hundreds of parameters the lookups were O(P^2)
    var_index = {k: i for i, k in enumerate(var_names)}
    par_index = {k: i for i, k in enumerate(compiled_wrt)}
    for j, name in enumerate(wrt):
        if name in var_index:
            s0[var_index[name], j] = 1.0
            continue
        chain[par_index[name], j] = 1.0
        if sources is None or name in sources:
            d = _parameter_fd(model, name, displacement, read)
            chain[len(pars) :, j] = d[: len(derived)]
            if y0_from_model:
                s0[:, j] = d[len(derived) :]
    return compiled_wrt, chain, s0


def _setup(
    model: DynamicModel,
    wrt: list[str],
    outputs: list[str],
    *,
    y0_from_model: bool,
    displacement: float,
    also: Sequence[str] = (),
) -> _Setup:
    """Compile the derivatives and the constant chain-rule factors.

    `also` are parameters the derivatives are compiled for in addition, with
    zero chain rows: those an op tree sets, whose rows `ForwardCarrier`
    replaces by the derivatives of their values.
    """
    compiled_wrt, chain, s0 = _chain_factors(
        model, wrt, y0_from_model=y0_from_model, displacement=displacement
    )
    if extra := [k for k in dict.fromkeys(also) if k not in compiled_wrt]:
        compiled_wrt = [*compiled_wrt, *extra]
        chain = np.vstack([chain, np.zeros((len(extra), chain.shape[1]))])
    compiled = compile_derivatives(model, wrt=compiled_wrt, outputs=outputs)
    return _Setup(
        derivs=_Derivatives(model, compiled),
        compiled_wrt=compiled_wrt,
        chain=chain,
        s0=s0,
        var_names=model.get_variable_names(),
        outputs=outputs,
    )


@dataclass
class _AugmentedRhs:
    """Model rhs plus `dS/dt = J S + df/dtheta` for the flattened `S`."""

    model: DynamicModel
    setup: _Setup
    # Model time at the integrator's t = 0 (resuming a run at a later time)
    t0: float = 0.0

    def __post_init__(self) -> None:
        self.n = len(self.setup.var_names)
        self.m = self.setup.chain.shape[1]

    def __call__(self, t: float, z: Array) -> Array:
        t = t + self.t0
        x = np.asarray(z[: self.n], dtype=float)
        s = np.asarray(z[self.n :], dtype=float).reshape(self.n, self.m)
        jac, dfdp = self.setup.derivs.rhs(t, x)
        f = np.asarray(self.model(t, x), dtype=float)
        return np.concatenate([f, (jac @ s + dfdp @ self.setup.chain).ravel()])

    def jacobian(self, t: float, z: Array) -> Array:
        """Block-diagonal approximation, ignoring the second derivatives.

        Only used for the Newton iterations of implicit solvers, so this
        affects their convergence, not the accuracy of the solution.
        """
        jac, _ = self.setup.derivs.rhs(
            t + self.t0, np.asarray(z[: self.n], dtype=float)
        )
        size = self.n * (1 + self.m)
        out = np.zeros((size, size))
        out[: self.n, : self.n] = jac
        out[self.n :, self.n :] = np.kron(jac, np.eye(self.m))
        return out


def _assemble(
    setup: _Setup,
    wrt: list[str],
    values: pd.DataFrame,
    x: Array,
    s: Array,
    *,
    s_time: Array | None = None,
) -> dict[str, pd.DataFrame]:
    """Combine variable sensitivities `s` (time, n, m) with output ones.

    `s_time`: d (the model's time at every row) / d wrt, if the rows are at
    fixed output times of a run whose start moves (`s` includes it already).
    """
    n_out = len(setup.outputs)
    s_out = np.zeros((len(values), n_out, len(wrt)))
    if n_out > 0:
        for i, t in enumerate(values.index):
            gx, gp = setup.derivs.outputs(float(t), x[i])
            s_out[i] = gx @ s[i] + gp @ setup.chain
        if s_time is not None:
            by_time = _time_derivatives(setup.derivs.model, setup.outputs)
            # (∂h/∂t may be infinite, e.g. of sqrt(time) at 0: nothing for the others)
            moving = s_time != 0
            for i, t in enumerate(values.index):
                dt = by_time.outputs(float(t), x[i])[1]
                s_out[i][:, moving] += dt @ s_time[None, moving]

    columns = setup.var_names + setup.outputs
    position = {k: i for i, k in enumerate(setup.var_names)}
    out_position = {k: i for i, k in enumerate(setup.outputs)}
    result = {}
    for j, name in enumerate(wrt):
        data = np.column_stack(
            [
                s[:, position[c], j] if c in position else s_out[:, out_position[c], j]
                for c in columns
            ]
        )
        result[name] = pd.DataFrame(data, index=values.index, columns=columns)
    return result


class _NativeFallback(Exception):
    """Native can't compile the forward sensitivities of this model.

    `slow` if it could, but finite differences are faster.
    """

    def __init__(self, msg: str, *, slow: bool = False) -> None:
        super().__init__(msg)
        self.slow = slow


def _native_time_course(
    model: DynamicModel,
    time_points: Array,
    x0: Array,
    integrator: IntegratorType,
    setup: _Setup,
    *,
    capped: bool,
) -> tuple[Array, Array, Array] | Exception:
    from mxlpy.forward_sensitivities import _native  # noqa: PLC0415

    try:
        return _native.time_course(
            model,
            time_points,
            x0=x0,
            compiled_wrt=setup.compiled_wrt,
            chain=setup.chain,
            s0=setup.s0,
            integrator=integrator,
            capped=capped,
        )
    except _native.TooLarge as e:
        raise _NativeFallback(str(e), slow=True) from e
    except _native.NativeUnsupported as e:
        raise _NativeFallback(str(e)) from e


def _native_too_large(
    model: DynamicModel, wrt: list[str], integrator: IntegratorType | None
) -> str | None:
    """Why `auto` would use finite differences for a Native time course, if it would.

    For callers forcing `forward` so failures raise, e.g. `mca`, which then
    computes finite differences in parallel.
    """
    from mxlpy.forward_sensitivities import _native  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import native_options  # noqa: PLC0415

    if integrator is None:
        return None
    try:
        _, get = native_options(integrator)
    except _native.NativeUnsupported:
        return None
    compiled_wrt, _, s0 = _chain_factors(
        model, wrt, y0_from_model=True, displacement=1e-3
    )
    return _native.too_large(
        str(get("method")),
        len(model.get_variable_names()),
        len(compiled_wrt) + len(_native.free_directions(s0)),
    )


def _is_sundials(integrator: IntegratorType) -> bool:
    """Whether the integrator is `Sundials` (CVODES), which has its own sensitivities."""
    base = _base_integrator(integrator)
    try:
        from mxlpy.integrators.int_sundials import Sundials  # noqa: PLC0415
    except ImportError:  # sundials4py isn't installed
        return False
    return isinstance(base, type) and issubclass(base, Sundials)


def _cvodes_time_course(
    model: DynamicModel,
    time_points: Array,
    x0: Array,
    integrator: IntegratorType,
    setup: _Setup,
    *,
    t0: float,
) -> tuple[Array, Array, Array] | Exception:
    """States and sensitivities by CVODES' own corrector (`Sundials`).

    The model is integrated with its analytic Jacobian; the sensitivity
    right-hand side `J S + df/dtheta chain` evaluates the compiled derivatives
    once per call for all directions.
    """
    derivs, chain = setup.derivs, setup.chain

    def rhs(t: float, x: Array) -> Array:
        return np.asarray(model(t + t0, x), dtype=float)

    def jacobian(t: float, x: Array) -> Array:
        return derivs.rhs(t + t0, np.asarray(x, dtype=float))[0]

    def sens_rhs(t: float, x: Array, s: Array) -> Array:
        jac, dfdp = derivs.rhs(t + t0, np.asarray(x, dtype=float))
        return jac @ s + dfdp @ chain

    solver = cast(
        "Any",
        _augmented_integrator(integrator)(cast("Rhs", rhs), tuple(x0), jacobian),
    )
    res = solver.integrate_time_course_sensitivities(
        time_points=np.asarray(time_points, dtype=float) - t0,
        s0=setup.s0,
        sens_rhs=sens_rhs,
    )
    if isinstance(out := res.value, Exception):
        return out
    tc, s = out
    time = np.asarray(tc.time, dtype=float) + t0
    return time, np.asarray(tc.values, dtype=float), np.asarray(s, dtype=float)


def _python_time_course(
    model: DynamicModel,
    time_points: Array,
    x0: Array,
    integrator: IntegratorType,
    setup: _Setup,
    *,
    t0: float = 0.0,
) -> tuple[Array, Array, Array] | Exception:
    """States and sensitivities with a Python integrator, from model time `t0`.

    `Sundials` integrates the sensitivities with CVODES' own corrector, every
    other integrator the augmented system of n (1 + m) equations.
    """
    if _is_sundials(integrator) and setup.chain.shape[1] > 0:
        return _cvodes_time_course(model, time_points, x0, integrator, setup, t0=t0)
    n, m = x0.size, setup.chain.shape[1]
    rhs = _AugmentedRhs(model, setup, t0=t0)
    z0 = np.concatenate([x0, setup.s0.ravel()])
    # Integrators accept arrays as rhs return values, not only tuples
    res = _augmented_integrator(integrator)(
        cast("Rhs", rhs), tuple(z0), rhs.jacobian
    ).integrate_time_course(time_points=np.asarray(time_points, dtype=float) - t0)
    if isinstance(tc := res.value, Exception):
        return tc
    z = np.asarray(tc.values, dtype=float)
    time = np.asarray(tc.time, dtype=float) + t0
    return time, z[:, :n], z[:, n:].reshape(len(z), n, m)


def _resume(
    model: DynamicModel,
    setup: _Setup,
    integrator: IntegratorType,
    *,
    x0: Array,
    s0: Array,
    t0: float,
    time_points: Array,
) -> tuple[Array, Array, Array] | Exception:
    """States and sensitivities from (`x0`, `s0`) at model time `t0`.

    `s0` is d x / d (requested names); returns the time points (`t0`
    prepended if missing), states (time x states) and sensitivities (time x
    states x requested), or the solver's failure. Raises `_NativeFallback`
    if Native can't compile the augmented system.
    """
    setup = replace(setup, s0=s0)
    if getattr(_base_integrator(integrator), "compiles_model", False):
        from mxlpy.forward_sensitivities import _native  # noqa: PLC0415

        try:
            return _native.time_course(
                model,
                time_points,
                x0=x0,
                compiled_wrt=setup.compiled_wrt,
                chain=setup.chain,
                s0=setup.s0,
                integrator=integrator,
                t0=t0,
            )
        except _native.NativeUnsupported as e:
            raise _NativeFallback(str(e)) from e
    return _python_time_course(model, time_points, x0, integrator, setup, t0=t0)


def _steady_state_sensitivities(
    setup: _Setup, x: Array, s_pre: Array, t: float
) -> Array:
    """Implicit function theorem at the steady state `x` reached from `s_pre`.

    J dx*/dθ = -df/dθ, and L dx*/dθ = L s_pre for the conserved quantities
    (left null space L of J), whose totals the start state fixes.
    """
    jac, dfdp = setup.derivs.rhs(t, x)
    left_null = _left_null_space(jac)
    a = np.vstack([jac, left_null])
    b = np.vstack([-dfdp @ setup.chain, left_null @ s_pre])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _forward_time_course(
    model: DynamicModel,
    time_points: Array,
    *,
    wrt: list[str],
    y0: dict[str, float],
    integrator: IntegratorType,
    setup: _Setup,
    capped: bool = False,
) -> Result[ForwardSensitivities]:
    """Integrate the sensitivity equations.

    Raises `_NativeFallback` if Native can't compile them, or if `capped` and
    finite differences are faster.
    """
    x0 = np.array([y0[k] for k in setup.var_names], dtype=float)
    if getattr(_base_integrator(integrator), "compiles_model", False):
        out = _native_time_course(
            model, time_points, x0, integrator, setup, capped=capped
        )
    else:
        out = _python_time_course(model, time_points, x0, integrator, setup)
    if isinstance(out, Exception):
        return Result(out)
    time, x, s = out
    mask = _select_times(time, time_points)
    time, x, s = time[mask], x[mask], s[mask]
    values = _values(model, pd.DataFrame(x, index=time, columns=setup.var_names))
    return Result(
        ForwardSensitivities(
            simulated=values,
            derivatives=_assemble(setup, wrt, values, x, s),
            method="forward",
        )
    )


def _forward_steady_state(
    model: DynamicModel,
    wrt: list[str],
    y0: dict[str, float],
    integrator: IntegratorType,
    setup: _Setup,
    *,
    tolerance: float,
    rel_norm: bool,
) -> Result[ForwardSensitivities]:
    """Implicit function theorem: J dx*/dtheta = -df/dtheta.

    J is singular for models with conserved quantities, whose totals are
    fixed by the initial values instead: L dx*/dtheta = L dx0/dtheta for the
    left null space L of J.
    """
    res = (
        Simulator(model, y0=y0, integrator=integrator)
        .simulate_to_steady_state(tolerance=tolerance, rel_norm=rel_norm)
        .get_result()
    )
    if isinstance(sim := res.value, Exception):
        return Result(sim)
    variables = sim.get_variables(
        include_derived_variables=False,
        include_surrogate_variables=False,
        include_readouts=False,
    )
    variables = variables.loc[:, setup.var_names].iloc[[-1]]
    t = float(variables.index[0])
    x = variables.to_numpy(dtype=float)[0]

    s = _steady_state_sensitivities(setup, x, setup.s0, t)

    values = _values(model, variables)
    return Result(
        ForwardSensitivities(
            simulated=values,
            derivatives=_assemble(setup, wrt, values, x[None, :], s[None, :, :]),
            method="forward",
        )
    )


###############################################################################
# Finite differences
###############################################################################


def _perturbed(
    task: tuple[dict[str, float], dict[str, float] | None],
    model: DynamicModel,
    y0: dict[str, float] | None,
    simulate: Callable[[dict[str, float]], Result[pd.DataFrame]],
) -> Array | Exception:
    """One perturbed simulation: parameters to set and initial values (None for the defaults)."""
    parameters, start = task
    restore = {k: all_parameter_values(model)[k] for k in parameters}
    try:
        model.update_addressable(parameters)
        if start is None:
            start = model.get_initial_conditions() if y0 is None else dict(y0)
        res = simulate(start)
    except Exception as e:  # noqa: BLE001
        return e
    finally:
        model.update_addressable(restore)
    if isinstance(v := res.value, Exception):
        return v
    return v.to_numpy(dtype=float)


def _fd(
    model: DynamicModel,
    wrt: list[str],
    y0: dict[str, float] | None,
    simulate: Callable[[dict[str, float]], Result[pd.DataFrame]],
    displacement: float,
    *,
    parallel: bool = False,
    max_workers: int | None = None,
) -> Result[ForwardSensitivities]:
    """Central differences of whole simulations.

    `simulate(y0)` returns the values for the current model parameters. The
    two perturbed simulations of every name are independent, so they can run
    in parallel, each worker on its own copy of the model.
    """
    pars, _ = _check_names(model, wrt)

    def initial() -> dict[str, float]:
        return model.get_initial_conditions() if y0 is None else dict(y0)

    base = simulate(initial())
    if isinstance(values := base.value, Exception):
        return Result(values)

    steps: dict[str, float] = {}
    tasks: list[
        tuple[tuple[str, int], tuple[dict[str, float], dict[str, float] | None]]
    ] = []
    for name in wrt:
        if name in pars:
            value = all_parameter_values(model)[name]
            steps[name] = h = _step(value, displacement)
            tasks.append(((name, 1), ({name: value + h}, None)))
            tasks.append(((name, -1), ({name: value - h}, None)))
        else:
            x0 = initial()
            steps[name] = h = _step(x0[name], displacement)
            tasks.append(((name, 1), ({}, x0 | {name: x0[name] + h})))
            tasks.append(((name, -1), ({}, x0 | {name: x0[name] - h})))

    runs = dict(
        parallelise(
            functools.partial(_perturbed, model=model, y0=y0, simulate=simulate),
            tasks,
            parallel=parallel and len(tasks) > 1,
            max_workers=max_workers,
            disable_tqdm=True,
        )
    )

    result: dict[str, pd.DataFrame] = {}
    for name in wrt:
        up, down = runs[(name, 1)], runs[(name, -1)]
        if isinstance(up, Exception):
            return Result(up)
        if isinstance(down, Exception):
            return Result(down)
        diff = (up - down) / (2 * steps[name])
        result[name] = pd.DataFrame(diff, index=values.index, columns=values.columns)

    return Result(
        ForwardSensitivities(
            simulated=values, derivatives=result, method="finite_difference"
        )
    )


def _simulated_values(
    model: DynamicModel, sim: Simulation | OdeSimulation
) -> pd.DataFrame:
    """`_values` of a simulation, each part with its parameters.

    Protocol steps and events change them.
    """
    names = model.get_variable_names()
    with _own_parameters(model):
        return pd.concat(
            [
                _values(model.update_addressable(p), variables.loc[:, names])
                for variables, p in zip(
                    sim.raw_variables, sim.raw_parameters, strict=True
                )
                if len(variables) > 0
            ]
        )


###############################################################################
# Public API
###############################################################################


def _output_names(model: DynamicModel) -> list[str]:
    """Derived quantities and reactions sensitivities can be computed for."""
    names = model.get_variable_names()
    y0 = model.get_initial_conditions()
    frame = pd.DataFrame([[y0[k] for k in names]], index=[0.0], columns=names)
    return [c for c in _values(model, frame).columns if c not in names]


def _unwrap(integrator: IntegratorType) -> tuple[object, dict[str, object]]:
    """The integrator class and the keywords of e.g. functools.partial(Native, rtol=...)."""
    base: object = integrator
    kwargs: dict[str, object] = {}
    while isinstance(base, functools.partial):
        kwargs = base.keywords | kwargs
        base = base.func
    return base, kwargs


# CVODE's own default; integrators keep 1 to fail fast in fits (#284)
_AUGMENTED_MAXNCF = 10


def _augmented_integrator(integrator: IntegratorType) -> IntegratorType:
    """Allow CVODE more convergence failures per step in the augmented solve.

    The augmented system meets more failed Newton iterations than the model
    itself, and with a single allowed failure CVODE can't reduce the step
    (#284). An explicitly set `maxncf` is kept.
    """
    base, kwargs = _unwrap(integrator)
    if "maxncf" in kwargs or not (
        is_dataclass(base) and any(f.name == "maxncf" for f in fields(base))
    ):
        return integrator
    # partial of a dataclass checks its fields, not the protocol IntegratorType
    return functools.partial(cast("Any", integrator), maxncf=_AUGMENTED_MAXNCF)


def _base_integrator(integrator: IntegratorType) -> object:
    """The integrator class, unwrapping e.g. functools.partial(Native, rtol=...)."""
    return _unwrap(integrator)[0]


def _left_null_space(jac: Array) -> Array:
    """Rows spanning the left null space of the Jacobian (the conserved quantities)."""
    u, sv, _ = np.linalg.svd(jac)
    tol = max(jac.shape) * np.finfo(float).eps * (sv.max() if sv.size else 0.0)
    return u[:, sv <= max(tol, 1e-12)].T


def _unsupported(
    model: DynamicModel, integrator: IntegratorType, *, steady_state: bool
) -> str | None:
    """Why forward sensitivities can't be computed with the integrator, if they can't.

    Steady states only need the integrator to simulate. Time courses with
    integrators compiling the model need `Native`, which compiles the
    sensitivity equations too.
    """
    from mxlpy.forward_sensitivities import _native  # noqa: PLC0415

    if model_events(model):
        # only mxl-solvers' op-tree executor carries sensitivities through them
        from mxlpy.analysis._native_tree import solver_settings  # noqa: PLC0415
        from mxlpy.integrators._native.compiled import (  # noqa: PLC0415
            NativeUnsupported,
        )

        try:
            solver_settings(integrator)
        except NativeUnsupported as e:
            return f"the model has events, which need the Native integrator ({e})"
        return None
    base = _base_integrator(integrator)
    if (
        not steady_state
        and getattr(base, "compiles_model", False)
        and not _native.supports(integrator)
    ):
        name = getattr(base, "__name__", type(base).__name__)
        return f"the {name} integrator compiles the model itself"
    return None


def _resolve(
    model: DynamicModel,
    wrt: list[str],
    outputs: list[str] | None,
    integrator: IntegratorType,
    method: ForwardMethod,
    *,
    y0_from_model: bool,
    displacement: float,
    steady_state: bool,
) -> tuple[_Setup | None, list[str]]:
    """Validate the inputs, then compile the forward sensitivities if possible.

    Returns no setup if finite differences are needed instead.
    """
    _check_names(model, wrt)
    available = _output_names(model)
    if outputs is None:
        outputs = available
    elif unknown := [k for k in outputs if k not in available]:
        msg = f"Unknown outputs {unknown}, choose from {available}"
        raise ValueError(msg)

    if method == "finite_difference":
        return None, outputs

    if (
        reason := _unsupported(model, integrator, steady_state=steady_state)
    ) is not None:
        if method == "forward":
            msg = f"Forward sensitivities aren't supported, as {reason}"
            raise ValueError(msg)
        _warn_once(f"Using finite-difference sensitivities, as {reason}")
        return None, outputs

    try:
        return _setup(
            model,
            wrt,
            outputs,
            y0_from_model=y0_from_model,
            displacement=displacement,
            also=event_parameters(model),
        ), outputs
    except NativeBackendUnusable:
        raise  # the user named the backend: no silent fallback
    except Exception as e:
        if method == "forward":
            raise
        _warn_once(
            f"Using finite-difference sensitivities, as the model can't be differentiated symbolically: {e}"
        )
        return None, outputs


def _through_events(
    model: DynamicModel,
    ops: list[Any],
    wrt: list[str],
    *,
    setup: _Setup,
    integrator: IntegratorType,
    columns: list[str],
    y0: dict[str, float] | None,
    method: ForwardMethod,
    tolerance: float = 1e-6,
    rel_norm: bool = False,
) -> Result[ForwardSensitivities] | None:
    """Sensitivities of a model with events, in C; None: finite differences are needed."""
    from mxlpy.analysis._conditions import run_sensitivities  # noqa: PLC0415
    from mxlpy.analysis._ops import NoEventSensitivities  # noqa: PLC0415

    try:
        res = run_sensitivities(
            model,
            ops,
            setup,
            wrt,
            integrator,
            y0=y0,
            tolerance=tolerance,
            rel_norm=rel_norm,
        )
    except NoEventSensitivities as e:
        if method == "forward":
            msg = f"Forward sensitivities aren't supported, as {e}"
            raise ValueError(msg) from e
        _warn_once(f"Using finite-difference sensitivities, as {e}")
        return None
    if isinstance(sens := res.value, Exception):
        return res
    return Result(
        ForwardSensitivities(
            simulated=sens.simulated.loc[:, columns],
            derivatives={k: v.loc[:, columns] for k, v in sens.derivatives.items()},
            method="forward",
        )
    )


def time_course(
    model: DynamicModel,
    time_points: ArrayLike,
    wrt: list[str],
    *,
    y0: dict[str, float] | None = None,
    integrator: IntegratorType | None = None,
    outputs: list[str] | None = None,
    method: ForwardMethod = "auto",
    displacement: float = 1e-3,
    parallel: bool = False,
    max_workers: int | None = None,
) -> Result[ForwardSensitivities]:
    """Sensitivities of a time course.

    Examples
    --------
        >>> sens = forward_sensitivities.time_course(model, [1, 2, 5], ["k1", "x"])
        >>> sens.unwrap_or_err().derivatives["k1"]

    Parameters
    ----------
    model
        Model to simulate
    time_points
        Time points at which the sensitivities are returned
    wrt
        Parameters and variables (for their initial values) to differentiate w.r.t.
    y0
        Initial values. If None, they are taken from the model, so initial
        assignments depending on the parameters are differentiated, too
    integrator
        Integrator, defaults to the default integrator
    outputs
        Derived quantities and reactions to include. Defaults to all
    method
        `forward` integrates the sensitivity equations (in compiled code with
        `Native`, whose solver then differences the Jacobian of the whole
        augmented system, ignoring `jacobian_method`), `finite_difference`
        perturbs every parameter and simulates again, `auto` uses forward
        sensitivities unless the model can't be differentiated symbolically,
        has events and the integrator isn't `Native`, Native can't compile the
        sensitivity equations or another integrator compiles the model (e.g.
        `Diffrax`): finite differences then, with a warning. `forward` raises
        in these cases. `auto` also
        uses finite differences, without a warning, for Native with Radau when
        the augmented system has more than 300 states and sensitivities, where
        they are faster (Radau factorises the whole system nearly every step;
        LSODA doesn't)
    displacement
        Relative step for the finite differences. Too small steps amplify the
        integration error, ~ (integrator tolerance) ** (1/3) works well. Too
        large steps straddle switches narrower than the step (e.g. steep
        sigmoids around a threshold), which can make the derivatives w.r.t.
        the parameters driving them wrong by orders of magnitude: models with
        such switches need a smaller step (e.g. 1e-5)
    parallel
        Whether to run the perturbed simulations of finite differences in
        parallel. Starting the worker processes takes ~1 s, so this only pays
        off for slow simulations or many parameters
    max_workers
        Maximum number of worker processes with `parallel`

    Returns
    -------
    Result[ForwardSensitivities]
        Values and their sensitivities at `time_points`

    """
    time_points = np.asarray(time_points, dtype=float)
    integrator = resolve_integrator(integrator or DefaultIntegrator, model)
    setup, outputs = _resolve(
        model,
        wrt,
        outputs,
        integrator,
        method,
        y0_from_model=y0 is None,
        displacement=displacement,
        steady_state=False,
    )
    columns = model.get_variable_names() + outputs

    if setup is not None and model_events(model):
        from mxlpy.analysis._ops import Emit, IntegrateTo  # noqa: PLC0415

        times = tuple(float(t) for t in np.unique(time_points))
        res = _through_events(
            model,
            [IntegrateTo(times[-1], t_eval=times), Emit("time_course", times)],
            wrt,
            setup=setup,
            integrator=integrator,
            columns=columns,
            y0=y0,
            method=method,
        )
        if res is not None:
            return res
    elif setup is not None:
        start = model.get_initial_conditions() if y0 is None else y0
        try:
            res = _forward_time_course(
                model,
                time_points,
                wrt=wrt,
                y0=start,
                integrator=integrator,
                setup=setup,
                capped=method == "auto",
            )
        except _NativeFallback as e:
            if e.slow:
                _LOGGER.debug("Using finite-difference sensitivities, as %s", e)
            else:
                reason = f"Native can't compile them ({e})"
                if method == "forward":
                    msg = f"Forward sensitivities aren't supported, as {reason}"
                    raise ValueError(msg) from e
                _warn_once(f"Using finite-difference sensitivities, as {reason}")
        else:
            if isinstance(sens := res.value, Exception):
                return res
            sens.simulated = sens.simulated.loc[:, columns]
            sens.derivatives = {
                k: v.loc[:, columns] for k, v in sens.derivatives.items()
            }
            return res

    def simulate(start: dict[str, float]) -> Result[pd.DataFrame]:
        res = (
            Simulator(model, y0=start, integrator=integrator)  # noqa: SLF001
            ._one_row_per_time()
            .simulate_time_course(time_points)
            .get_result()
        )
        if isinstance(sim := res.value, Exception):
            return Result(sim)
        values = _simulated_values(model, sim)
        mask = _select_times(values.index.to_numpy(dtype=float), time_points)
        return Result(values.loc[mask, columns])

    return _fd(
        model,
        wrt,
        y0,
        simulate,
        displacement,
        parallel=parallel,
        max_workers=max_workers,
    )


def steady_state(
    model: DynamicModel,
    wrt: list[str],
    *,
    y0: dict[str, float] | None = None,
    integrator: IntegratorType | None = None,
    outputs: list[str] | None = None,
    method: ForwardMethod = "auto",
    displacement: float = 1e-3,
    parallel: bool = False,
    max_workers: int | None = None,
    tolerance: float = 1e-6,
    rel_norm: bool = False,
) -> Result[ForwardSensitivities]:
    """Sensitivities of the steady state.

    Examples
    --------
        >>> sens = forward_sensitivities.steady_state(model, ["k1", "k2"])
        >>> sens.unwrap_or_err().derivatives["k1"]

    Parameters
    ----------
    model
        Model to simulate
    wrt
        Parameters and variables (for their initial values) to differentiate
        w.r.t. Initial values only matter for conserved quantities
    y0
        Initial values. If None, they are taken from the model, so initial
        assignments depending on the parameters are differentiated, too
    integrator
        Integrator, defaults to the default integrator
    outputs
        Derived quantities and reactions to include. Defaults to all
    method
        `forward` uses the implicit function theorem at the steady state the
        integrator finds (any integrator, but only `Native` for models with
        events), `finite_difference` perturbs every parameter and simulates
        again, `auto` uses forward sensitivities unless the model can't be
        differentiated symbolically or has events and the integrator isn't
        `Native`: finite differences then, with a warning. `forward` raises
        in these cases
    displacement
        Relative step for the finite differences. Too small steps amplify the
        integration error, ~ (integrator tolerance) ** (1/3) works well. Too
        large steps straddle switches narrower than the step (e.g. steep
        sigmoids around a threshold), which can make the derivatives w.r.t.
        the parameters driving them wrong by orders of magnitude: models with
        such switches need a smaller step (e.g. 1e-5)
    parallel
        Whether to run the perturbed simulations of finite differences in
        parallel. Starting the worker processes takes ~1 s, so this only pays
        off for slow simulations or many parameters
    max_workers
        Maximum number of worker processes with `parallel`
    tolerance
        Steady-state tolerance
    rel_norm
        Whether to use the relative norm for the steady-state check

    Returns
    -------
    Result[ForwardSensitivities]
        Steady-state values and their sensitivities (a single row)

    """
    integrator = resolve_integrator(integrator or DefaultIntegrator, model)
    setup, outputs = _resolve(
        model,
        wrt,
        outputs,
        integrator,
        method,
        y0_from_model=y0 is None,
        displacement=displacement,
        steady_state=True,
    )
    columns = model.get_variable_names() + outputs

    if setup is not None and model_events(model):
        from mxlpy.analysis._ops import Emit, ToSteadyState  # noqa: PLC0415

        res = _through_events(
            model,
            [ToSteadyState(), Emit("steady_state")],
            wrt,
            setup=setup,
            integrator=integrator,
            columns=columns,
            y0=y0,
            method=method,
            tolerance=tolerance,
            rel_norm=rel_norm,
        )
        if res is not None:
            return res
    elif setup is not None:
        start = model.get_initial_conditions() if y0 is None else y0
        res = _forward_steady_state(
            model,
            wrt,
            start,
            integrator,
            setup,
            tolerance=tolerance,
            rel_norm=rel_norm,
        )
        if isinstance(sens := res.value, Exception):
            return res
        sens.simulated = sens.simulated.loc[:, columns]
        sens.derivatives = {k: v.loc[:, columns] for k, v in sens.derivatives.items()}
        return res

    def simulate(start: dict[str, float]) -> Result[pd.DataFrame]:
        res = (
            Simulator(model, y0=start, integrator=integrator)
            .simulate_to_steady_state(tolerance=tolerance, rel_norm=rel_norm)
            .get_result()
        )
        if isinstance(sim := res.value, Exception):
            return Result(sim)
        return Result(_simulated_values(model, sim).iloc[[-1]].loc[:, columns])

    return _fd(
        model,
        wrt,
        y0,
        simulate,
        displacement,
        parallel=parallel,
        max_workers=max_workers,
    )
