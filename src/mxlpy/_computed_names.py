# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Which parameters are computed from others, and checks against setting them.

Setting the value of a derived parameter or of one set by an initial
assignment would silently replace its assignment with a constant, so the
routines that set values by name (scans, fits, sensitivities, MCA) reject them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mxlpy.types import InitialAssignment

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy._ode_builder import OdeModelBuilder
    from mxlpy._steady_state_builder import SteadyStateModelBuilder

    type _AnyModel = KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder

__all__: list[str] = []


def _assigned_parameters(model: _AnyModel) -> list[str]:
    """Parameters computed from other parameters by an initial assignment."""
    return [
        k
        for k, v in model.get_raw_parameters(as_copy=False).items()
        if isinstance(v.value, InitialAssignment)
    ]


def _free_parameters(model: _AnyModel) -> list[str]:
    """Parameters that can be perturbed: not computed from other parameters."""
    assigned = set(_assigned_parameters(model))
    return [k for k in model.get_addressable_names() if k not in assigned]


def _computed_from(model: _AnyModel) -> dict[str, list[str]]:
    """Derived and assigned parameters with the free parameters they depend on.

    Resolved transitively through other derived and assigned parameters.
    """
    args = {
        k: v.value.args
        for k, v in model.get_raw_parameters(as_copy=False).items()
        if isinstance(v.value, InitialAssignment)
    } | {k: v.args for k, v in model.get_derived_parameters().items()}
    free = set(_free_parameters(model))

    def resolve(name: str, seen: frozenset[str]) -> list[str]:
        out: list[str] = []
        for a in args[name]:
            if a in free:
                out.append(a)
            elif a in args and a not in seen:
                out.extend(resolve(a, seen | {a}))
        return list(dict.fromkeys(out))

    return {k: resolve(k, frozenset({k})) for k in args}


def _check_not_computed(model: _AnyModel, names: Iterable[str]) -> None:
    """Raise for derived and assigned parameters, pointing to their sources.

    Setting their value is ill-defined: it replaces the assignment with a
    constant instead of changing what it is computed from.
    """
    names = list(names)
    if not names:
        return
    sources = _computed_from(model)
    if bad := {k: sources[k] for k in names if k in sources}:
        computed = ", ".join(f"{k!r} (from {v})" for k, v in bad.items())
        msg = f"Can't set derived parameters or those set by initial assignments: {computed}. Use the parameters they are computed from instead"
        raise ValueError(msg)


def _check_parameters(model: _AnyModel, names: list[str]) -> None:
    """Raise unless `names` are distinct parameters that can be perturbed."""
    _check_not_computed(model, names)
    free = set(_free_parameters(model))
    if unknown := [k for k in names if k not in free]:
        msg = f"Unknown parameters {unknown}"
        raise ValueError(msg)
    if len(set(names)) != len(names):
        msg = "Duplicate names in parameters"
        raise ValueError(msg)
