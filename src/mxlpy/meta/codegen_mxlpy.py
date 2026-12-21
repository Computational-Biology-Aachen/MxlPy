# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Module to export models as code without the SymPy roundtrip.

See Also
--------
mxlpy.meta.codegen_mxlpy
"""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import sympy

from mxlpy.meta.source_tools import fn_to_source
from mxlpy.types import (
    Derived,
    Event,
    InitialAssignment,
    Mechanism,
    Parameter,
    Reaction,
    Readout,
    Term,
    Variable,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy._hidden_states import HiddenStates, NNLayer
    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy.surrogates.abstract import SurrogateProtocol

__all__ = ["Context", "generate_mxlpy_code"]

_LOGGER = logging.getLogger(__name__)


@dataclass
class Context:
    """Various config."""

    functions: dict[str, str]
    mxlpy_imports: set[str]
    file_imports: set[str]
    strip_docstring: bool
    first: str
    space: str


def _fn_name(k: str, fn: Callable) -> str:
    return fn.__name__ if fn.__name__ != "<lambda>" else k


def _unique_fn_name(fn_name: str, origin: str, source: str, *, ctx: Context) -> str:
    """Find a name for `source` that doesn't shadow a different function.

    Distinct functions can share a `__name__` (e.g. all functions revived by
    `mxlpy.load` or generated from SymPy expressions), so keying purely by name
    would silently replace one function body with another.
    """
    if ctx.functions.get(fn_name, source) == source:
        return fn_name
    base = f"{fn_name}_{re.sub(r'\W', '_', origin)}"
    candidate, i = base, 1
    while ctx.functions.get(candidate, source) != source:
        candidate, i = f"{base}_{i}", i + 1
    return candidate


def _rename_fn_def(source: str, old: str, new: str) -> str:
    return re.sub(
        rf"^def {re.escape(old)}\(",
        f"def {new}(",
        source,
        count=1,
        flags=re.MULTILINE,
    )


def _handle_fn_source(
    name: str,
    fn: Callable,
    *,
    ctx: Context,
) -> str:
    fn_name = _fn_name(name, fn)
    extracted = fn_to_source(fn, fn_name, strip_docstring=ctx.strip_docstring)
    if (unique := _unique_fn_name(fn_name, name, extracted.main_source, ctx=ctx)) != (
        fn_name
    ):
        main_source = _rename_fn_def(extracted.main_source, fn_name, unique)
        extracted = extracted._replace(main_source=main_source)
        fn_name = unique
    ctx.functions.update(extracted.dependencies)
    ctx.functions[fn_name] = extracted.main_source
    ctx.file_imports.update(extracted.imports)
    return fn_name


def _codegen_names(
    el: Variable | Parameter | Derived | Reaction | Readout | Term, *, ctx: Context
) -> str:
    out = "".join(
        f"{ctx.space}  {kw}={v!r},\n"
        for kw, v in (("display_name", el.display_name), ("tex_name", el.tex_name))
        if v is not None
    )
    if (slider := getattr(el, "slider", None)) is not None:
        ctx.mxlpy_imports.add("Slider")
        fields = ", ".join(
            f"{k}={v!r}" for k, v in dataclasses.asdict(slider).items() if v is not None
        )
        out += f"{ctx.space}  slider=Slider({fields}),\n"
    return out


def _codegen_variable(k: str, variable: Variable, *, ctx: Context) -> str:
    val = variable.initial_value
    if isinstance(val, InitialAssignment):
        fn_name = _handle_fn_source(k, val.fn, ctx=ctx)
        ctx.mxlpy_imports.add("InitialAssignment")
        return (
            f"{ctx.first}.add_variable(\n"
            f"{ctx.space}  {k!r},\n"
            f"{ctx.space}  initial_value=InitialAssignment(fn={fn_name}, args={val.args!r}),\n"
            f"{_codegen_names(variable, ctx=ctx)}"
            f"{ctx.space})"
        )

    # val is float | int
    if names := _codegen_names(variable, ctx=ctx):
        return (
            f"{ctx.first}.add_variable(\n"
            f"{ctx.space}  {k!r},\n"
            f"{ctx.space}  initial_value={val!r},\n"
            f"{names}"
            f"{ctx.space})"
        )
    return f"{ctx.first}.add_variable({k!r}, initial_value={val!r})"


def _codegen_parameter(
    k: str,
    parameter: Parameter,
    *,
    ctx: Context,
) -> str:
    val = parameter.value
    if isinstance(val, InitialAssignment):
        fn_name = _handle_fn_source(k, val.fn, ctx=ctx)
        ctx.mxlpy_imports.add("InitialAssignment")
        return (
            f"{ctx.first}.add_parameter(\n"
            f"{ctx.space}  {k!r},\n"
            f"{ctx.space} value=InitialAssignment(fn={fn_name}, args={val.args!r}),\n"
            f"{_codegen_names(parameter, ctx=ctx)}"
            f"{ctx.space})"
        )

    # val is float | int
    if names := _codegen_names(parameter, ctx=ctx):
        return (
            f"{ctx.first}.add_parameter(\n"
            f"{ctx.space}  {k!r},\n"
            f"{ctx.space}  value={val!r},\n"
            f"{names}"
            f"{ctx.space})"
        )
    return f"{ctx.first}.add_parameter({k!r}, value={val!r})"


def _codegen_derived(
    k: str,
    der: Derived,
    *,
    ctx: Context,
) -> str:
    fn_name = _handle_fn_source(
        k,
        der.fn,
        ctx=ctx,
    )
    return (
        f"{ctx.first}.add_derived(\n"
        f"{ctx.space}  {k!r},\n"
        f"{ctx.space}  fn={fn_name},\n"
        f"{ctx.space}  args={der.args!r},\n"
        f"{_codegen_names(der, ctx=ctx)}"
        f"{ctx.space})"
    )


def _codegen_reaction(
    k: str,
    rxn: Reaction,
    *,
    ctx: Context,
) -> str:
    fn_name = _handle_fn_source(
        k,
        rxn.fn,
        ctx=ctx,
    )

    stoichiometry: list[str] = []
    for var, stoich in rxn.stoichiometry.items():
        if isinstance(stoich, Derived):
            ctx.mxlpy_imports.add("Derived")
            stoich_fn_name = _handle_fn_source(
                var,
                stoich.fn,
                ctx=ctx,
            )
            stoichiometry.append(
                f'"{var}": Derived(fn={stoich_fn_name}, args={stoich.args!r})'
            )
        else:
            stoichiometry.append(f'"{var}": {stoich!r}')
    return (
        f"{ctx.first}.add_reaction(\n"
        f"{ctx.space}  {k!r},\n"
        f"{ctx.space}  fn={fn_name},\n"
        f"{ctx.space}  args={rxn.args!r},\n"
        f"{ctx.space}  stoichiometry={{{','.join(stoichiometry)}}},\n"
        f"{_codegen_names(rxn, ctx=ctx)}"
        f"{ctx.space})"
    )


def _codegen_surrogate(
    k: str,
    surrogate: SurrogateProtocol,
    *,
    ctx: Context,
) -> str | None:
    stype = type(surrogate)
    module = stype.__module__

    if not module.startswith("mxlpy.surrogates."):
        _LOGGER.warning(
            "Cannot generate code for surrogate type '%s'", stype.__qualname__
        )
        return None

    # mxlpy.surrogates._qss -> 'qss', mxlpy.surrogates.abstract -> 'abstract'
    raw_submod = module.split(".")[-1]
    submod = raw_submod.lstrip("_")
    class_ref = f"{submod}.{stype.__name__}"
    ctx.file_imports.add(f"from mxlpy.surrogates import {submod}")

    # Generate source for callable model (e.g. QSS)
    surr_model_fn_name = None
    model_attr = getattr(surrogate, "model", None)
    if callable(model_attr):
        try:
            surr_model_fn_name = _handle_fn_source(
                k,
                model_attr,
                ctx=ctx,
            )
        except (ValueError, TypeError, OSError) as exc:
            _LOGGER.warning(
                "Cannot extract source for surrogate '%s' model: %s", k, exc
            )

    # Build constructor kwargs
    ctor_parts: list[str] = []
    if surr_model_fn_name is not None:
        ctor_parts.append(f"model={surr_model_fn_name}")
    ctor_parts.append(f"args={surrogate.args!r}")
    ctor_parts.append(f"outputs={surrogate.outputs!r}")

    if surrogate.stoichiometries:
        stoich_entries: list[str] = []
        for rxn_name, rxn_stoich in surrogate.stoichiometries.items():
            rxn_parts: list[str] = []
            for var, factor in rxn_stoich.items():
                if isinstance(factor, Derived):
                    sf_name = _handle_fn_source(
                        var,
                        factor.fn,
                        ctx=ctx,
                    )
                    rxn_parts.append(
                        f'"{var}": Derived(fn={sf_name}, args={factor.args!r})'
                    )
                else:
                    rxn_parts.append(f'"{var}": {factor!r}')
            stoich_entries.append(f'"{rxn_name}": {{{",".join(rxn_parts)}}}')
        ctor_parts.append(f"stoichiometries={{{','.join(stoich_entries)}}}")

    ctor_str = ",\n                ".join(ctor_parts)
    return (
        f"{ctx.first}.add_surrogate(\n"
        f"{ctx.space}  {k!r},\n"
        f"{ctx.space}  {class_ref}(\n"
        f"{ctx.space}    {ctor_str},\n"
        f"{ctx.space}    ),\n"
        f"{ctx.space})"
    )


def _codegen_term(
    k: str,
    term: Term,
    *,
    ctx: Context,
) -> str:
    fn_name = _handle_fn_source(k, term.fn, ctx=ctx)
    mechanism_src = _mechanism_source(k, term.mechanism, ctx=ctx)
    return (
        f"{ctx.first}.add_term(\n"
        f"{ctx.space}  {k!r},\n"
        f"{ctx.space}  fn={fn_name},\n"
        f"{ctx.space}  args={term.args!r},\n"
        f"{ctx.space}  target={term.target!r},\n"
        f"{ctx.space}  mechanism={mechanism_src},\n"
        f"{_codegen_names(term, ctx=ctx)}"
        f"{ctx.space})"
    )


def _mechanism_source(k: str, mechanism: Mechanism, *, ctx: Context) -> str:
    if mechanism.name is not None:
        return repr(mechanism.name)
    return _handle_fn_source(f"{k}_mechanism", mechanism.fn, ctx=ctx)


def _activation_source(layer: NNLayer, *, ctx: Context) -> str:
    """A named activation, or a custom one as `NNActivation`."""
    if layer.expression is None:
        return repr(layer.activation)
    ctx.mxlpy_imports.add("NNActivation")
    expr = str(layer.expression)
    if sympy.sympify(expr) != layer.expression:
        expr = sympy.srepr(layer.expression)
    return f"NNActivation({layer.activation!r}, {expr!r})"


def _codegen_hidden_states(k: str, block: HiddenStates, *, ctx: Context) -> str:
    """`add_hidden_states` with the block's structure, then its values as literals.

    The weights overwrite the initial ones, so the seed only keeps the
    block's identity (e.g. for `.mxl.json`).
    """
    *hidden, output = block.layers
    s = f"{ctx.space}  "
    args = [
        repr(k),
        f"n_hidden={block.n_hidden!r}",
        f"targets={block.targets!r}",
        f"mechanism={_mechanism_source(k, block.mechanism, ctx=ctx)}",
        f"layers={tuple(layer.width for layer in hidden)!r}",
    ]
    activations = [_activation_source(layer, ctx=ctx) for layer in hidden]
    if len(set(activations)) == 1:
        args.append(f"activation={activations[0]}")
    elif activations:
        args.append(f"activation=[{', '.join(activations)}]")
    if output.activation is not None:
        args.append(f"output_activation={_activation_source(output, ctx=ctx)}")
    args.append(f"inputs={block.inputs!r}")
    if scales := {
        i: float(v)
        for i, v in zip(block.inputs, block.input_scales, strict=True)
        if v != 1
    }:
        args.append(f"input_scales={scales!r}")
    if block.scale is not None:
        args.append(f"scale={block.scale!r}")
    args.append(f"seed={block.seed!r}")

    values = [
        repr(k),
        "weights=[\n"
        + "".join(f"{s}    {w.tolist()!r},\n" for w in block.weights)
        + f"{s}]",
        f"biases={[b.tolist() for b in block.biases]!r}",
    ]
    if block.n_hidden > 0:
        values.append(f"readout={block.readout.tolist()!r}")
        values.append(f"h0={block.h0.tolist()!r}")
    if scales := {
        t: float(v)
        for t, v in zip(block.targets, block.output_scales, strict=True)
        if v != 1
    }:
        values.append(f"output_scales={scales!r}")

    out = [
        f"{ctx.first}.add_hidden_states(\n"
        + "".join(f"{s}{a},\n" for a in args)
        + f"{ctx.space})",
        f"{ctx.first}.update_hidden_states(\n"
        + "".join(f"{s}{a},\n" for a in values)
        + f"{ctx.space})",
    ]
    states = block.state_names(k)
    for i, ia in block.h0_assignments.items():
        fn_name = _handle_fn_source(states[i], ia.fn, ctx=ctx)
        ctx.mxlpy_imports.add("InitialAssignment")
        out.append(
            f"{ctx.first}.update_variable(\n"
            f"{s}{states[i]!r},\n"
            f"{s}initial_value=InitialAssignment(fn={fn_name}, args={ia.args!r}),\n"
            f"{ctx.space})"
        )
    return "\n".join(out)


def _codegen_readout(
    k: str,
    der: Readout,
    *,
    ctx: Context,
) -> str:
    fn_name = _handle_fn_source(
        k,
        der.fn,
        ctx=ctx,
    )
    return (
        f"{ctx.first}.add_readout(\n"
        f"{ctx.space}  {k!r},\n"
        f"{ctx.space}  fn={fn_name},\n"
        f"{ctx.space}  args={der.args!r},\n"
        f"{_codegen_names(der, ctx=ctx)}"
        f"{ctx.space})"
    )


def _codegen_derived_arg(name: str, der: Derived, *, ctx: Context) -> str:
    ctx.mxlpy_imports.add("Derived")
    fn_name = _handle_fn_source(name, der.fn, ctx=ctx)
    return f"Derived(fn={fn_name}, args={der.args!r})"


def _codegen_event(k: str, event: Event, *, ctx: Context) -> str:
    """`add_event` with only the non-default keyword arguments."""
    s = f"{ctx.space}  "
    trigger_name = _handle_fn_source(f"{k}_trigger", event.trigger_fn, ctx=ctx)
    assignments = ", ".join(
        f"{target!r}: {_codegen_derived_arg(f'{k}_assign_{target}', der, ctx=ctx)}"
        for target, der in event.assignments.items()
    )
    lines = [
        repr(k),
        trigger_name,
        f"trigger_args={event.trigger_args!r}",
        f"assignments={{{assignments}}}",
    ]
    if event.direction != "both":
        lines.append(f"direction={event.direction!r}")
    if event.once:
        lines.append("once=True")
    if isinstance(event.delay, Derived):
        lines.append(
            f"delay={_codegen_derived_arg(f'{k}_delay', event.delay, ctx=ctx)}"
        )
    elif event.delay != 0:
        lines.append(f"delay={event.delay!r}")
    if event.condition is not None:
        cond = _codegen_derived_arg(f"{k}_condition", event.condition, ctx=ctx)
        lines.append(f"condition={cond}")
    if isinstance(event.priority, Derived):
        prio = _codegen_derived_arg(f"{k}_priority", event.priority, ctx=ctx)
        lines.append(f"priority={prio}")
    elif event.priority is not None:
        lines.append(f"priority={event.priority!r}")
    if event.fire_at_initial_time:
        lines.append("fire_at_initial_time=True")
    if event.values_at != "trigger":
        lines.append(f"values_at={event.values_at!r}")
    if not event.persistent_trigger:
        lines.append("persistent_trigger=False")
    return (
        f"{ctx.first}.add_event(\n"
        + "".join(f"{s}{line},\n" for line in lines)
        + f"{ctx.space})"
    )


def _late_order(model: KineticModelBuilder) -> list[tuple[str, str]]:
    """Terms, blocks and readouts, each after the names it reads.

    Starts from terms, blocks, readouts and keeps that order where nothing
    forces another: terms before the blocks on their target, so terms on one
    target compose in the same order.
    """
    terms = model.get_raw_terms()
    blocks = model.get_raw_hidden_states(as_copy=False)
    readouts = model.get_raw_readouts()
    items: list[tuple[str, str]] = [
        *(("term", k) for k in terms),
        *(("block", k) for k in blocks),
        *(("readout", k) for k in readouts),
    ]
    defines: dict[tuple[str, str], set[str]] = {
        **{("term", k): {k} for k in terms},
        **{
            ("block", k): {
                k,
                *b.state_names(k),
                *b.node_names(k),
                *b.term_names(k),
            }
            for k, b in blocks.items()
        },
        **{("readout", k): {k} for k in readouts},
    }
    reads: dict[tuple[str, str], set[str]] = {
        **{("term", k): set(v.args) for k, v in terms.items()},
        **{
            ("block", k): set(b.inputs)
            | {t for t, v in terms.items() if v.target in b.targets}
            for k, b in blocks.items()
        },
        **{("readout", k): set(v.args) for k, v in readouts.items()},
    }
    pending = list(items)
    order: list[tuple[str, str]] = []
    while pending:
        unmet = {n for i in pending for n in defines[i]}
        item = next(
            (i for i in pending if not (reads[i] - defines[i]) & unmet), pending[0]
        )
        pending.remove(item)
        order.append(item)
    return order


def generate_mxlpy_code(
    model: KineticModelBuilder,
    *,
    model_fn_name: str = "create_model",
    imports: list[str] | None = None,
    strip_docstring: bool = True,
    as_assignment: bool = False,
    docstring: str | None = None,
) -> str:
    """Generate MxlPy source code without a symbolic representation round-trip.

    Hidden-state blocks are written with their weights, readout and `h0` as
    literals, after the user terms on their targets, so terms on one target
    compose in the same order, and after the readouts they read. Events come
    last, with only their non-default keyword arguments.

    Parameters
    ----------
    model
        Model
    imports
        Optional list of import statements to include at the top of the file

    Returns
    -------
    str
        Python source code that constructs the model using MxlPy API

    """
    ctx = Context(
        functions={},
        mxlpy_imports={"Model"},
        file_imports=set() if imports is None else set(imports),
        first="    m = m" if as_assignment else "        ",
        space="    " if as_assignment else "        ",
        strip_docstring=strip_docstring,
    )

    # Variables
    variable_source = []
    for k, variable in model.get_raw_variables().items():
        variable_source.append(_codegen_variable(k, variable, ctx=ctx))

    # Parameters
    parameter_source = []
    for k, parameter in model.get_raw_parameters().items():
        parameter_source.append(_codegen_parameter(k, parameter, ctx=ctx))

    # Derived
    derived_source = []
    for k, der in model.get_raw_derived().items():
        derived_source.append(_codegen_derived(k, der, ctx=ctx))

    # Reactions
    reactions_source = []
    for k, rxn in model.get_raw_reactions().items():
        reactions_source.append(_codegen_reaction(k, rxn, ctx=ctx))

    # Surrogates
    surrogate_source = []
    for k, surrogate in model.get_raw_surrogates().items():
        if (gen := _codegen_surrogate(k, surrogate, ctx=ctx)) is not None:
            surrogate_source.append(gen)

    # Terms, blocks and readouts, each after what it reads
    terms = model.get_raw_terms()
    blocks = model.get_raw_hidden_states(as_copy=False)
    readouts = model.get_raw_readouts()
    late_source = []
    for kind, k in _late_order(model):
        if kind == "term":
            late_source.append(_codegen_term(k, terms[k], ctx=ctx))
        elif kind == "block":
            late_source.append(_codegen_hidden_states(k, blocks[k], ctx=ctx))
        else:
            late_source.append(_codegen_readout(k, readouts[k], ctx=ctx))

    # Events, last: their assignments may target any variable or parameter
    events_source = [
        _codegen_event(k, event, ctx=ctx)
        for k, event in model.get_raw_events(as_copy=False).items()
    ]

    functions_source = "\n\n".join(ctx.functions.values())
    fn_block = "\n" if len(ctx.functions) == 0 else f"\n\n{functions_source}\n"

    source = [
        *sorted(ctx.file_imports),
        f"from mxlpy import {','.join(sorted(ctx.mxlpy_imports))}",
        fn_block,
        f"def {model_fn_name}() -> Model:",
    ]
    if docstring is not None:
        source.append(f"    {docstring}")
    if as_assignment:
        source.append("    m: Model = Model()")
    else:
        source.append("    return (")
        source.append("        Model()")
    if variable_source:
        source.append("\n".join(variable_source))
    if parameter_source:
        source.append("\n".join(parameter_source))
    if derived_source:
        source.append("\n".join(derived_source))
    if reactions_source:
        source.append("\n".join(reactions_source))
    if surrogate_source:
        source.append("\n".join(surrogate_source))
    if late_source:
        source.append("\n".join(late_source))
    if events_source:
        source.append("\n".join(events_source))
    if as_assignment:
        source.append("    return m  # noqa: RET504")
    else:
        source.append("    )")
    return "\n".join(source)
