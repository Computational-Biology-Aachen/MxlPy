# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

import re
import sys
import types
import unicodedata
from importlib import util
from typing import TYPE_CHECKING, cast

import libsbml
import pysbml
import sympy

from mxlpy.meta._via_sym_repr import (
    SymbolicEvent,
    SymbolicFn,
    SymbolicParameter,
    SymbolicReaction,
    SymbolicRepr,
    SymbolicVariable,
)
from mxlpy.paths import default_tmp_dir
from mxlpy.sbml._export import BQB_QUALIFIERS, BQM_QUALIFIERS
from mxlpy.types import Annotation

__all__ = [
    "free_symbols",
    "import_from_path",
    "read",
    "valid_filename",
]

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mxlpy._kinetic_builder import KineticModelBuilder


def free_symbols(expr: sympy.Expr) -> list[str]:
    """Extract free symbol names from a sympy expression.

    Parameters
    ----------
    expr
        Sympy expression to extract symbols from

    Returns
    -------
    list[str]
        Names of the free symbols in the expression

    """
    return [i.name for i in expr.free_symbols if isinstance(i, sympy.Symbol)]


def _transform_stoichiometry(
    k: str,
    v: pysbml.transform.data.Expr,
) -> SymbolicFn | sympy.Float:
    if isinstance(v, sympy.Float):
        return v
    if isinstance(v, sympy.Symbol):
        return SymbolicFn(v.name, expr=v, args=[v.name])

    return SymbolicFn(k, expr=v, args=free_symbols(v))


def _continuous_root(cond: sympy.Basic) -> sympy.Expr | None:
    """Continuous function rising through zero where ``cond`` turns true.

    None if ``cond`` isn't built from relationals with And / Or / Not only.
    """
    if isinstance(cond, (sympy.StrictGreaterThan, sympy.GreaterThan)):
        return cast(sympy.Expr, cond.lhs) - cast(sympy.Expr, cond.rhs)
    if isinstance(cond, (sympy.StrictLessThan, sympy.LessThan)):
        return cast(sympy.Expr, cond.rhs) - cast(sympy.Expr, cond.lhs)
    if isinstance(cond, (sympy.And, sympy.Or, sympy.Not)):
        roots = [_continuous_root(arg) for arg in cond.args]
        if any(r is None for r in roots):
            return None
        if isinstance(cond, sympy.Not):
            return -cast(sympy.Expr, roots[0])
        combine = sympy.Min if isinstance(cond, sympy.And) else sympy.Max
        return cast(sympy.Expr, combine(*roots))
    return None


def trigger_to_root(trigger: sympy.Basic) -> tuple[sympy.Expr, sympy.Basic]:
    """Root function and exact boolean condition of an SBML trigger.

    Relationals combined with And / Or / Not map to a continuous root
    (``a > b`` -> ``a - b``, And -> min, Or -> max, Not -> negation), so the
    solver locates the crossing precisely. Anything else becomes the step
    function ``float(cond) - 0.5``, which the solver can miss when the
    trigger is true for less than one step.

    Parameters
    ----------
    trigger
        The sympy trigger expression (a boolean, or a number read as
        ``!= 0``).

    Returns
    -------
    tuple[sympy.Expr, sympy.Basic]
        ``(root, condition)``: the event fires when ``root`` rises through
        zero; ``condition`` is the exact boolean.

    """
    # A Symbol is both an Expr and a Boolean; a numeric trigger is any Expr
    cond = (
        sympy.Ne(trigger, 0)
        if isinstance(trigger, sympy.Expr)
        else cast(sympy.logic.boolalg.Boolean, trigger)
    )
    root = _continuous_root(cond)
    if root is None:
        root = sympy.Piecewise((1.0, cond), (0.0, True)) - sympy.Float(0.5)
    return root, cond


def _number_or_fn(fn_name: str, expr: sympy.Basic) -> float | SymbolicFn:
    if isinstance(expr, sympy.Number):
        return float(expr)
    sym = cast(sympy.Expr, expr)
    return SymbolicFn(fn_name, expr=sym, args=free_symbols(sym))


def _convert_event(
    name: str,
    event: pysbml.transform.data.Event,
    model: pysbml.transform.data.Model,
) -> SymbolicEvent | None:
    if event.trigger is None:
        return None
    for target in event.assignments:
        if target not in model.variables and target not in model.parameters:
            msg = (
                f"Event {name!r} assigns to {target!r}, which is not a variable "
                "or parameter; not supported"
            )
            raise NotImplementedError(msg)
    root, cond = trigger_to_root(event.trigger)
    return SymbolicEvent(
        trigger=SymbolicFn(f"{name}_trigger", expr=root, args=free_symbols(root)),
        condition=SymbolicFn(
            f"{name}_condition",
            expr=cast(sympy.Expr, cond),
            args=free_symbols(cast(sympy.Expr, cond)),
        ),
        assignments={
            target: SymbolicFn(
                f"{name}_assign_{target}", expr=expr, args=free_symbols(expr)
            )
            for target, expr in event.assignments.items()
        },
        direction="rising",
        delay=0.0
        if event.delay is None
        else _number_or_fn(f"{name}_delay", event.delay),
        priority=None
        if event.priority is None
        else _number_or_fn(f"{name}_priority", event.priority),
        fire_at_initial_time=not event.initial_value,
        values_at="trigger" if event.use_values_from_trigger_time else "execution",
        persistent_trigger=event.persistent,
    )


def _codegen(model: pysbml.transform.data.Model) -> str:
    sym = SymbolicRepr()
    for key, var in model.variables.items():
        sym.variables[key] = SymbolicVariable(
            value=var.value,
            unit=var.unit,
        )

    for key, par in model.parameters.items():
        sym.parameters[key] = SymbolicParameter(value=par.value, unit=par.unit)

    for key, der in model.derived.items():
        sym.derived[key] = SymbolicFn(fn_name=key, expr=der, args=free_symbols(der))

    for key, rxn in model.reactions.items():
        sym.reactions[key] = SymbolicReaction(
            fn=SymbolicFn(fn_name=key, expr=rxn.expr, args=free_symbols(rxn.expr)),
            stoichiometry={
                k: _transform_stoichiometry(k, v) for k, v in rxn.stoichiometry.items()
            },
        )
    for key, der in model.initial_assignments.items():
        if key in model.parameters:
            sym.parameters[key].value = SymbolicFn(
                fn_name=key, expr=der, args=free_symbols(der)
            )
        elif key in model.variables:
            sym.variables[key].value = SymbolicFn(
                fn_name=key, expr=der, args=free_symbols(der)
            )

    for key, ev in model.events.items():
        if (event := _convert_event(key, ev, model)) is not None:
            sym.events[key] = event

    return sym.generate_mxlpy()


def import_from_path(
    module_name: str, file_path: Path
) -> Callable[[], KineticModelBuilder]:
    """Import a model factory function from a generated Python file.

    Parameters
    ----------
    module_name
        Name to register the module under in sys.modules
    file_path
        Path to the Python file to import

    Returns
    -------
    Callable[[], Model]
        The ``create_model`` function from the imported module

    """
    spec = util.spec_from_file_location(module_name, file_path)
    assert spec is not None  # noqa: S101
    module = util.module_from_spec(spec)
    sys.modules[module_name] = module
    loader = spec.loader
    assert loader is not None  # noqa: S101
    loader.exec_module(module)
    return module.create_model


def valid_filename(value: str) -> str:
    """Sanitise a string into a valid Python module filename.

    Parameters
    ----------
    value
        Raw string to sanitise

    Returns
    -------
    str
        Sanitised filename prefixed with ``mb_``

    """
    value = (
        unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    )
    value = re.sub(r"[^\w\s-]", "", value.lower())
    value = re.sub(r"[-\s]+", "_", value).strip("-_")
    return f"mb_{value}"


_BQB_REVERSE = {v: k for k, v in BQB_QUALIFIERS.items()}
_BQM_REVERSE = {v: k for k, v in BQM_QUALIFIERS.items()}


def _cv_terms_to_annotations(sbase: libsbml.SBase) -> list[Annotation]:
    """Extract MIRIAM annotations from an SBML element's CVTerms."""
    annotations: list[Annotation] = []
    for i in range(sbase.getNumCVTerms()):
        cv = sbase.getCVTerm(i)
        qualifier_type = cv.getQualifierType()
        if qualifier_type == libsbml.BIOLOGICAL_QUALIFIER:
            predicate = _BQB_REVERSE.get(cv.getBiologicalQualifierType())
        elif qualifier_type == libsbml.MODEL_QUALIFIER:
            predicate = _BQM_REVERSE.get(cv.getModelQualifierType())
        else:
            predicate = None
        if predicate is None:
            continue
        annotations.extend(
            Annotation(uri=cv.getResourceURI(j), predicate=predicate)
            for j in range(cv.getNumResources())
        )
    return annotations


def _attach_annotations(model: KineticModelBuilder, file: Path) -> None:
    """Parse annotations from the SBML file and attach them to the model.

    ``pysbml`` discards ``<annotation>`` blocks during transformation, so the
    annotations are read directly from the libsbml document and matched back to
    the model components by name.
    """
    doc = libsbml.readSBMLFromFile(str(file))
    if (sbml_model := doc.getModel()) is None:
        return

    if model_annotations := _cv_terms_to_annotations(sbml_model):
        model.annotate_model(model_annotations)

    variables = model.get_raw_variables(as_copy=False)
    parameters = model.get_raw_parameters(as_copy=False)
    derived = model.get_raw_derived(as_copy=False)
    reactions = model.get_raw_reactions(as_copy=False)

    for species in sbml_model.getListOfSpecies():
        if (annotations := _cv_terms_to_annotations(species)) and (
            name := species.getId()
        ) in variables:
            variables[name].annotations = annotations

    for parameter in sbml_model.getListOfParameters():
        if annotations := _cv_terms_to_annotations(parameter):
            name = parameter.getId()
            if name in parameters:
                parameters[name].annotations = annotations
            elif name in derived:
                derived[name].annotations = annotations

    for rule in sbml_model.getListOfRules():
        if annotations := _cv_terms_to_annotations(rule):
            name = rule.getVariable()
            if name in derived:
                derived[name].annotations = annotations
            elif name in variables:
                variables[name].annotations = annotations
            elif name in parameters:
                parameters[name].annotations = annotations

    for reaction in sbml_model.getListOfReactions():
        if (annotations := _cv_terms_to_annotations(reaction)) and (
            name := reaction.getId()
        ) in reactions:
            reactions[name].annotations = annotations


def read(file: Path, *, via_temp_file: bool = True) -> KineticModelBuilder:
    """Import a metabolic model from an SBML file.

    Parameters
    ----------
    file
        Path to the SBML file to import.

    Returns
    -------
    Model
        Imported model instance.

    """
    model = pysbml.load_and_transform_model(file)
    out_name = valid_filename(file.stem)
    model_code = _codegen(model)

    model_fn: Callable[[], KineticModelBuilder]
    if via_temp_file:
        path = default_tmp_dir(None, remove_old_cache=False) / f"{out_name}.py"
        with path.open("w+") as f:
            f.write(model_code)
        model_fn = import_from_path(out_name, path)
    else:
        module = types.ModuleType(out_name)
        exec(model_code, module.__dict__)  # noqa: S102
        model_fn = module.create_model

    mxl_model = model_fn()
    _attach_annotations(mxl_model, file)
    return mxl_model
