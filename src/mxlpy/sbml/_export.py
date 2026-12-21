# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

import ast
import re
import warnings
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import libsbml
import numpy as np

from mxlpy.meta.source_tools import get_fn_ast
from mxlpy.sbml._data import AtomicUnit, Compartment
from mxlpy.types import Annotation, Derived, Event, InitialAssignment

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mxlpy._kinetic_builder import KineticModelBuilder


__all__ = [
    "BINARY",
    "BQB_QUALIFIERS",
    "BQM_QUALIFIERS",
    "DocstringRemover",
    "IdentifierReplacer",
    "NARY",
    "RE_LAMBDA_ALGEBRAIC_MODULE_FUNC",
    "RE_LAMBDA_FUNC",
    "RE_LAMBDA_RATE_FUNC",
    "RE_TO_SBML",
    "SBML_DOT",
    "UNARY",
    "write",
]

RE_LAMBDA_FUNC = re.compile(r".*(lambda)(.+?):(.*?)")
RE_LAMBDA_RATE_FUNC = re.compile(r".*(lambda)(.+?):(.*?),")
RE_LAMBDA_ALGEBRAIC_MODULE_FUNC = re.compile(r".*(lambda)(.+?):(.*[\(\[].+[\)\]]),")
RE_TO_SBML = re.compile(r"([^0-9_a-zA-Z])")

SBML_DOT = "__SBML_DOT__"


UNARY = {
    "sqrt": libsbml.AST_FUNCTION_ROOT,
    "remainder": libsbml.AST_FUNCTION_REM,
    "abs": libsbml.AST_FUNCTION_ABS,
    "ceil": libsbml.AST_FUNCTION_CEILING,
    "sin": libsbml.AST_FUNCTION_SIN,
    "cos": libsbml.AST_FUNCTION_COS,
    "tan": libsbml.AST_FUNCTION_TAN,
    "arcsin": libsbml.AST_FUNCTION_ARCSIN,
    "arccos": libsbml.AST_FUNCTION_ARCCOS,
    "arctan": libsbml.AST_FUNCTION_ARCTAN,
    "sinh": libsbml.AST_FUNCTION_SINH,
    "cosh": libsbml.AST_FUNCTION_COSH,
    "tanh": libsbml.AST_FUNCTION_TANH,
    "arcsinh": libsbml.AST_FUNCTION_ARCSINH,
    "arccosh": libsbml.AST_FUNCTION_ARCCOSH,
    "arctanh": libsbml.AST_FUNCTION_ARCTANH,
    "log": libsbml.AST_FUNCTION_LN,
    "log10": libsbml.AST_FUNCTION_LOG,
}

BINARY = {
    "power": libsbml.AST_POWER,
}

NARY = {
    "max": libsbml.AST_FUNCTION_MAX,
    "min": libsbml.AST_FUNCTION_MIN,
}

# MIRIAM biological qualifiers (bqbiol) for model components.
BQB_QUALIFIERS = {
    "is": libsbml.BQB_IS,
    "hasPart": libsbml.BQB_HAS_PART,
    "isPartOf": libsbml.BQB_IS_PART_OF,
    "isVersionOf": libsbml.BQB_IS_VERSION_OF,
    "hasVersion": libsbml.BQB_HAS_VERSION,
    "isHomologTo": libsbml.BQB_IS_HOMOLOG_TO,
    "isEncodedBy": libsbml.BQB_IS_ENCODED_BY,
    "encodes": libsbml.BQB_ENCODES,
    "occursIn": libsbml.BQB_OCCURS_IN,
    "hasTaxon": libsbml.BQB_HAS_TAXON,
    "isDescribedBy": libsbml.BQB_IS_DESCRIBED_BY,
}

# MIRIAM model qualifiers (bqmodel) for the model itself.
BQM_QUALIFIERS = {
    "is": libsbml.BQM_IS,
    "isDerivedFrom": libsbml.BQM_IS_DERIVED_FROM,
    "isDescribedBy": libsbml.BQM_IS_DESCRIBED_BY,
    "isInstanceOf": libsbml.BQM_IS_INSTANCE_OF,
    "hasInstance": libsbml.BQM_HAS_INSTANCE,
}


def _set_annotations(
    sbase: libsbml.SBase,
    annotations: list[Annotation],
    *,
    is_model: bool = False,
) -> None:
    """Attach MIRIAM annotations to an SBML element as CVTerms.

    Parameters
    ----------
    sbase
        The SBML element to annotate.
    annotations
        Annotations to serialise as ``<rdf:RDF>`` CVTerms.
    is_model
        Whether the element is the model itself. Model annotations use model
        qualifiers (``bqmodel``); component annotations use biological
        qualifiers (``bqbiol``).

    """
    if not annotations:
        return

    if not sbase.isSetMetaId():
        sbase.setMetaId(f"meta_{sbase.getId()}")

    qualifiers = BQM_QUALIFIERS if is_model else BQB_QUALIFIERS
    context = "bqmodel" if is_model else "bqbiol"

    for annotation in annotations:
        if (qualifier := qualifiers.get(annotation.predicate)) is None:
            msg = (
                f"Predicate {annotation.predicate!r} is not a valid {context} "
                f"qualifier - supported: {sorted(qualifiers)}"
            )
            raise ValueError(msg)

        cv = libsbml.CVTerm()
        if is_model:
            cv.setQualifierType(libsbml.MODEL_QUALIFIER)
            cv.setModelQualifierType(qualifier)
        else:
            cv.setQualifierType(libsbml.BIOLOGICAL_QUALIFIER)
            cv.setBiologicalQualifierType(qualifier)
        cv.addResource(annotation.uri)
        sbase.addCVTerm(cv)


class IdentifierReplacer(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.Name:
        """Replace identifier names using the mapping.

        Parameters
        ----------
        node
            AST Name node to transform

        Returns
        -------
        ast.Name
            Transformed node with mapped identifier

        """
        return ast.Name(
            id=self.mapping.get(node.id, node.id),
            ctx=node.ctx,
        )


class DocstringRemover(ast.NodeTransformer):
    def visit_Expr(self, node: ast.Expr) -> ast.Expr | None:
        """Remove docstring expression nodes.

        Parameters
        ----------
        node
            AST Expr node to check

        Returns
        -------
        ast.Expr | None
            The node unchanged, or None if it is a docstring

        """
        if isinstance(const := node.value, ast.Constant) and isinstance(
            const.value, str
        ):
            return None
        return node


def _convert_unaryop(node: ast.UnaryOp) -> libsbml.ASTNode:
    operand = _convert_node(node.operand)

    match node.op:
        case ast.USub():
            op = libsbml.AST_MINUS
        case ast.Not():
            op = libsbml.AST_LOGICAL_NOT
        case _:
            msg = f"Unary operator {type(node.op).__name__!r} is not supported in SBML export - supported: USub, Not"
            raise NotImplementedError(msg)

    sbml_node = libsbml.ASTNode(op)
    sbml_node.addChild(operand)
    return sbml_node


def _convert_binop(node: ast.BinOp) -> libsbml.ASTNode:
    left = _convert_node(node.left)
    right = _convert_node(node.right)

    match node.op:
        case ast.Mult():
            op = libsbml.AST_TIMES
        case ast.Add():
            op = libsbml.AST_PLUS
        case ast.Sub():
            op = libsbml.AST_MINUS
        case ast.Div():
            op = libsbml.AST_DIVIDE
        case ast.Pow():
            op = libsbml.AST_POWER
        case ast.FloorDiv():
            op = libsbml.AST_FUNCTION_QUOTIENT
        case _:
            msg = f"Binary operator {type(node.op).__name__!r} is not supported in SBML export - supported: Mult, Add, Sub, Div, Pow, FloorDiv"
            raise NotImplementedError(msg)

    sbml_node = libsbml.ASTNode(op)
    sbml_node.addChild(left)
    sbml_node.addChild(right)
    return sbml_node


def _convert_attribute(node: ast.Attribute) -> libsbml.ASTNode:
    parent = cast(ast.Name, node.value).id
    attr = node.attr

    if parent in ("math", "np", "numpy"):
        if attr == "e":
            return libsbml.ASTNode(libsbml.AST_CONSTANT_E)
        if attr == "pi":
            return libsbml.ASTNode(libsbml.AST_CONSTANT_PI)
        if attr == "inf":
            sbml_node = libsbml.ASTNode(libsbml.AST_REAL)
            sbml_node.setValue(np.inf)
            return sbml_node
        if attr == "nan":
            sbml_node = libsbml.ASTNode(libsbml.AST_REAL)
            sbml_node.setValue(np.nan)
            return sbml_node

    msg = f"Attribute '{parent}.{attr}' is not supported in SBML export - supported attributes: math/np/numpy.{{e, pi, inf, nan}}"
    raise NotImplementedError(msg)


def _convert_constant(node: ast.Constant) -> libsbml.ASTNode:
    value = node.value
    if isinstance(value, bool):
        if value:
            return libsbml.ASTNode(libsbml.AST_CONSTANT_TRUE)
        return libsbml.ASTNode(libsbml.AST_CONSTANT_FALSE)

    sbml_node = libsbml.ASTNode(libsbml.AST_REAL)
    sbml_node.setValue(value)
    return sbml_node


def _convert_ifexp(node: ast.IfExp) -> libsbml.ASTNode:
    condition = _convert_node(node.test)
    true = _convert_node(node.body)
    false = _convert_node(node.orelse)

    sbml_node = libsbml.ASTNode(libsbml.AST_FUNCTION_PIECEWISE)
    sbml_node.addChild(condition)
    sbml_node.addChild(true)
    sbml_node.addChild(false)
    return sbml_node


def _convert_direct_call(node: ast.Call) -> libsbml.ASTNode:
    func = cast(ast.Name, node.func).id

    if (typ := UNARY.get(func)) is not None:
        sbml_node = libsbml.ASTNode(typ)
        sbml_node.addChild(_convert_node(node.args[0]))
        return sbml_node
    if (typ := BINARY.get(func)) is not None:
        sbml_node = libsbml.ASTNode(typ)
        sbml_node.addChild(_convert_node(node.args[0]))
        sbml_node.addChild(_convert_node(node.args[1]))
        return sbml_node
    if (typ := NARY.get(func)) is not None:
        sbml_node = libsbml.ASTNode(typ)
        for arg in node.args:
            sbml_node.addChild(_convert_node(arg))
        return sbml_node

    # General function call
    sbml_node = libsbml.ASTNode(libsbml.AST_FUNCTION)
    for arg in node.args:
        sbml_node.addChild(_convert_node(arg))
    return sbml_node


def _convert_library_call(node: ast.Call) -> libsbml.ASTNode:
    func = cast(ast.Attribute, node.func)
    parent = cast(ast.Name, func.value).id
    attr = func.attr

    if parent in ("math", "np", "numpy"):
        if (typ := UNARY.get(attr)) is not None:
            sbml_node = libsbml.ASTNode(typ)
            sbml_node.addChild(_convert_node(node.args[0]))
            return sbml_node
        if (typ := BINARY.get(attr)) is not None:
            sbml_node = libsbml.ASTNode(typ)
            sbml_node.addChild(_convert_node(node.args[0]))
            sbml_node.addChild(_convert_node(node.args[1]))
            return sbml_node
        if (typ := NARY.get(attr)) is not None:
            sbml_node = libsbml.ASTNode(typ)
            for arg in node.args:
                sbml_node.addChild(_convert_node(arg))
            return sbml_node

    # General library call
    sbml_node = libsbml.ASTNode(libsbml.AST_FUNCTION)
    for arg in node.args:
        sbml_node.addChild(_convert_node(arg))
    return sbml_node


def _convert_call(node: ast.Call) -> libsbml.ASTNode:
    func = node.func
    if isinstance(func, ast.Name):
        return _convert_direct_call(node)
    if isinstance(func, ast.Attribute):
        return _convert_library_call(node)

    msg = f"Unsupported function call type {type(func).__name__!r} in SBML export - only direct calls (fn(...)) and attribute calls (module.fn(...)) are supported"
    raise NotImplementedError(msg)


def _compare_op(op: ast.cmpop) -> int:
    match op:
        case ast.Eq():
            return libsbml.AST_RELATIONAL_EQ
        case ast.NotEq():
            return libsbml.AST_RELATIONAL_NEQ
        case ast.Lt():
            return libsbml.AST_RELATIONAL_LT
        case ast.LtE():
            return libsbml.AST_RELATIONAL_LEQ
        case ast.Gt():
            return libsbml.AST_RELATIONAL_GT
        case ast.GtE():
            return libsbml.AST_RELATIONAL_GEQ
        case _:
            msg = f"Comparison operator {type(op).__name__!r} is not supported in SBML export - supported: Eq, NotEq, Lt, LtE, Gt, GtE"
            raise NotImplementedError(msg)


def _convert_compare(node: ast.Compare) -> libsbml.ASTNode:
    # x < y < z is (x < y) and (y < z)
    operands = [node.left, *node.comparators]
    pairs = []
    for op, left, right in zip(node.ops, operands, operands[1:], strict=False):
        sbml_node = libsbml.ASTNode(_compare_op(op))
        sbml_node.addChild(_convert_node(left))
        sbml_node.addChild(_convert_node(right))
        pairs.append(sbml_node)
    if len(pairs) == 1:
        return pairs[0]
    sbml_node = libsbml.ASTNode(libsbml.AST_LOGICAL_AND)
    for pair in pairs:
        sbml_node.addChild(pair)
    return sbml_node


def _convert_boolop(node: ast.BoolOp) -> libsbml.ASTNode:
    match node.op:
        case ast.And():
            sbml_node = libsbml.ASTNode(libsbml.AST_LOGICAL_AND)
        case ast.Or():
            sbml_node = libsbml.ASTNode(libsbml.AST_LOGICAL_OR)
        case _:
            msg = f"Boolean operator {type(node.op).__name__!r} is not supported in SBML export - supported: And, Or"
            raise NotImplementedError(msg)
    for value in node.values:
        sbml_node.addChild(_convert_node(value))
    return sbml_node


def _convert_name(name: str) -> libsbml.ASTNode:
    if name == "time":
        sbml_node = libsbml.ASTNode(libsbml.AST_NAME_TIME)
        sbml_node.setName("time")
        return sbml_node
    sbml_node = libsbml.ASTNode(libsbml.AST_NAME)
    sbml_node.setName(_sbml_id(name))
    return sbml_node


def _convert_node(node: ast.stmt | ast.expr) -> libsbml.ASTNode:
    match node:
        case ast.Return(value):
            if value is None:
                msg = "Rate/derived function has a bare 'return' with no value - SBML export requires functions to return a float expression"
                raise ValueError(msg)
            return _convert_node(value)
        case ast.UnaryOp():
            return _convert_unaryop(node)
        case ast.BinOp():
            return _convert_binop(node)
        case ast.Name(id):
            return _convert_name(id)
        case ast.Constant():
            return _convert_constant(node)
        case ast.Attribute():
            return _convert_attribute(node)
        case ast.IfExp():
            return _convert_ifexp(node)
        case ast.Call():
            return _convert_call(node)
        case ast.Compare():
            return _convert_compare(node)
        case ast.BoolOp():
            return _convert_boolop(node)
        case _:
            msg = f"AST node type {type(node).__name__!r} is not supported in SBML export - simplify the rate function to use only arithmetic and supported math functions"
            raise NotImplementedError(msg)


def _handle_body(stmts: list[ast.stmt]) -> libsbml.ASTNode:
    code = libsbml.ASTNode()
    for stmt in stmts:
        code = _convert_node(stmt)
    return code


def _tree_to_sbml(
    tree: ast.FunctionDef, args: list[str] | None = None
) -> libsbml.ASTNode:
    DocstringRemover().visit(tree)
    if args is not None:
        fn_args = [i.arg for i in tree.args.args]
        argmap = dict(zip(fn_args, args, strict=True))
        IdentifierReplacer(argmap).visit(tree)
    return _handle_body(tree.body)


def _sbmlify_fn(fn: Callable, user_args: list[str]) -> libsbml.ASTNode:
    return _tree_to_sbml(get_fn_ast(fn), args=user_args)


##########################################################################
# SBML functions
##########################################################################


def _escape_non_alphanumeric(re_sub: Any) -> str:
    """Convert a non-alphanumeric charactor to a string representation of its ascii number."""
    return f"__{ord(re_sub.group(0))}__"


def _convert_id_to_sbml(id_: str, prefix: str) -> str:
    """Add prefix if id startswith number."""
    new_id = RE_TO_SBML.sub(_escape_non_alphanumeric, id_).replace(".", SBML_DOT)
    if not new_id[0].isalpha():
        return f"{prefix}_{new_id}"
    return new_id


def _sbml_id(name: str) -> str:
    """SBML id of a model name.

    Every element that defines or references a model name (species,
    parameters, rules, initial and event assignments, MathML ``<ci>``) has to
    go through this, so a name that isn't a valid SId maps to the same id
    everywhere.
    """
    return _convert_id_to_sbml(id_=name, prefix="ID")


def _create_sbml_document() -> libsbml.SBMLDocument:
    """Create an sbml document, into which sbml information can be written.

    Returns
    -------
    doc
        libsbml.Document

    """
    # SBML namespaces
    sbml_ns = libsbml.SBMLNamespaces(3, 2)
    sbml_ns.addPackageNamespace("fbc", 2)
    # SBML document
    doc = libsbml.SBMLDocument(sbml_ns)
    doc.setPackageRequired("fbc", flag=False)
    doc.setSBOTerm("SBO:0000004")
    return doc


def _create_sbml_model(
    *,
    model_name: str,
    doc: libsbml.SBMLDocument,
    extent_units: str,
    substance_units: str,
    time_units: str,
) -> libsbml.Model:
    """Create an sbml model.

    Parameters
    ----------
    model_name
        Name of the model.
    doc
        libsbml.Document
    extent_units
        Units for the extent of reactions.
    substance_units
        Units for the amount of substances.
    time_units
        Units for time.

    Returns
    -------
    sbml_model
        libsbml.Model

    """
    name = f"{model_name}_{datetime.now(UTC).date().strftime('%Y-%m-%d')}"
    sbml_model = doc.createModel()
    sbml_model.setId(_convert_id_to_sbml(id_=name, prefix="MODEL"))
    sbml_model.setName(_convert_id_to_sbml(id_=name, prefix="MODEL"))
    sbml_model.setTimeUnits(time_units)
    sbml_model.setExtentUnits(extent_units)
    sbml_model.setSubstanceUnits(substance_units)
    sbml_model_fbc = sbml_model.getPlugin("fbc")
    sbml_model_fbc.setStrict(False)
    return sbml_model


def _create_sbml_units(
    *,
    units: dict[str, AtomicUnit],
    sbml_model: libsbml.Model,
) -> None:
    """Create sbml units out of the meta_info.

    Parameters
    ----------
    units
        Dictionary of units to use in the SBML file.
    sbml_model
        libsbml Model

    """
    for unit_id, unit in units.items():
        sbml_definition = sbml_model.createUnitDefinition()
        sbml_definition.setId(unit_id)
        sbml_unit = sbml_definition.createUnit()
        sbml_unit.setKind(unit.kind)
        sbml_unit.setExponent(unit.exponent)
        sbml_unit.setScale(unit.scale)
        sbml_unit.setMultiplier(unit.multiplier)


def _create_sbml_compartments(
    *,
    compartments: dict[str, Compartment],
    sbml_model: libsbml.Model,
) -> None:
    for compartment_id, compartment in compartments.items():
        sbml_compartment = sbml_model.createCompartment()
        sbml_compartment.setId(compartment_id)
        sbml_compartment.setName(compartment.name)
        sbml_compartment.setConstant(compartment.is_constant)
        sbml_compartment.setSize(compartment.size)
        sbml_compartment.setSpatialDimensions(compartment.dimensions)
        sbml_compartment.setUnits(compartment.units)


def _create_sbml_variables(
    *,
    model: KineticModelBuilder,
    sbml_model: libsbml.Model,
) -> None:
    """Create the variables for the sbml model.

    Parameters
    ----------
    model
        Model instance to export.
    sbml_model
        libsbml.Model

    """
    for name, variable in model.get_raw_variables().items():
        cpd = sbml_model.createSpecies()
        cpd.setId(_sbml_id(name))

        cpd.setConstant(False)
        cpd.setBoundaryCondition(False)
        cpd.setHasOnlySubstanceUnits(False)
        cpd.setCompartment("compartment")
        # cpd.setUnit() # FIXME: implement
        if isinstance((init := variable.initial_value), InitialAssignment):
            ar = sbml_model.createInitialAssignment()
            ar.setId(_sbml_id(name))
            ar.setName(_sbml_id(name))
            ar.setSymbol(_sbml_id(name))
            ar.setMath(_sbmlify_fn(init.fn, init.args))
        else:
            cpd.setInitialConcentration(float(init))

        _set_annotations(cpd, variable.annotations)


def _declare_rule_parameter(sbml_model: libsbml.Model, name: str) -> None:
    """Declare the non-constant parameter an assignment rule sets."""
    k = sbml_model.createParameter()
    k.setId(_sbml_id(name))
    k.setConstant(False)


def _create_sbml_derived_variables(
    *, model: KineticModelBuilder, sbml_model: libsbml.Model
) -> None:
    for name, dv in model.get_derived_variables().items():
        _declare_rule_parameter(sbml_model, name)
        sbml_ar = sbml_model.createAssignmentRule()
        sbml_ar.setId(_sbml_id(name))
        sbml_ar.setName(_sbml_id(name))
        sbml_ar.setVariable(_sbml_id(name))
        sbml_ar.setMath(_sbmlify_fn(dv.fn, dv.args))
        _set_annotations(sbml_ar, dv.annotations)
        # cpd.setUnit() # FIXME: implement


def _create_derived_parameter(
    sbml_model: libsbml.Model,
    name: str,
    dp: Derived,
) -> None:
    """Create a derived parameter for the sbml model."""
    ar = sbml_model.createAssignmentRule()
    ar.setId(_sbml_id(name))
    ar.setName(_sbml_id(name))
    ar.setVariable(_sbml_id(name))
    ar.setMath(_sbmlify_fn(dp.fn, dp.args))
    _set_annotations(ar, dp.annotations)
    # cpd.setUnit() # FIXME: implement


def _create_sbml_parameters(
    *,
    model: KineticModelBuilder,
    sbml_model: libsbml.Model,
) -> None:
    """Create the parameters for the sbml model.

    Parameters
    ----------
    model
        Model instance to export.
    sbml_model
        libsbml.Model

    """
    event_targets = {
        target
        for event in model.get_raw_events(as_copy=False).values()
        for target in event.assignments
    }
    for name, value in model.get_raw_parameters().items():
        k = sbml_model.createParameter()
        k.setId(_sbml_id(name))
        k.setConstant(name not in event_targets)

        if isinstance((init := value.value), InitialAssignment):
            ar = sbml_model.createInitialAssignment()
            ar.setId(_sbml_id(name))
            ar.setName(_sbml_id(name))
            ar.setSymbol(_sbml_id(name))
            ar.setMath(_sbmlify_fn(init.fn, init.args))
        else:
            k.setValue(float(init))

        _set_annotations(k, value.annotations)


def _create_sbml_derived_parameters(
    *, model: KineticModelBuilder, sbml_model: libsbml.Model
) -> None:
    for name, dp in model.get_derived_parameters().items():
        _declare_rule_parameter(sbml_model, name)
        _create_derived_parameter(sbml_model, name, dp)


def _create_sbml_reactions(
    *,
    model: KineticModelBuilder,
    sbml_model: libsbml.Model,
) -> None:
    """Create the reactions for the sbml model."""
    for name, rxn in model.get_raw_reactions().items():
        sbml_rxn = sbml_model.createReaction()
        sbml_rxn.setId(_sbml_id(name))
        sbml_rxn.setName(name)
        sbml_rxn.setFast(False)
        # MxlPy rates may change sign, so `reversible=false` would be a false claim.
        sbml_rxn.setReversible(True)

        for compound_id, factor in rxn.stoichiometry.items():
            match factor:
                case float() | int():
                    sref = (
                        sbml_rxn.createReactant()
                        if factor < 0
                        else sbml_rxn.createProduct()
                    )
                    sref.setSpecies(_sbml_id(compound_id))
                    sref.setStoichiometry(abs(factor))
                    sref.setConstant(False)
                case Derived():
                    # SBML uses species references for derived stoichiometries
                    # So we need to create a assignment rule and then refer to it.
                    # The rule evaluates to the signed mxlpy coefficient, whose
                    # sign isn't known statically, so it is always a product:
                    # a negative product stoichiometry consumes the species.
                    # The reaction name keeps the id unique across reactions.
                    reference = f"{name}_{compound_id}_stoich"
                    _create_derived_parameter(sbml_model, reference, factor)

                    sref = sbml_rxn.createProduct()
                    sref.setId(_sbml_id(reference))
                    sref.setSpecies(_sbml_id(compound_id))
                    sref.setConstant(False)
                    # Overridden by the assignment rule, but fbc:strict requires
                    # a finite value to be set
                    sref.setStoichiometry(1.0)
                case _:
                    msg = f"Stoichiometry coefficient for '{compound_id}' has unsupported type {type(factor).__name__!r} - expected float or Derived"
                    raise NotImplementedError(msg)
        for compound_id in rxn.get_modifiers(model):
            sref = sbml_rxn.createModifier()
            sref.setSpecies(_sbml_id(compound_id))

        sbml_rxn.createKineticLaw().setMath(_sbmlify_fn(rxn.fn, rxn.args))
        _set_annotations(sbml_rxn, rxn.annotations)


def _event_math(
    event_name: str, field: str, fn: Callable, args: list[str]
) -> libsbml.ASTNode:
    """MathML of one function of an event, raising a named error if impossible."""
    try:
        tree = get_fn_ast(fn, strip_docstring=True)
        if len(tree.body) != 1:
            msg = "multi-statement function body"
            raise NotImplementedError(msg)  # noqa: TRY301
        math = _tree_to_sbml(tree, args=args)
        if _has_unnamed_call(math):
            msg = "call of a function that has no SBML equivalent"
            raise NotImplementedError(msg)  # noqa: TRY301
    except (
        NotImplementedError,
        OSError,
        TypeError,
        ValueError,
        SyntaxError,
        IndexError,
    ) as e:
        msg = f"Can't export the {field} of event {event_name!r} to SBML: {e}"
        raise NotImplementedError(msg) from e
    return math


def _has_unnamed_call(node: libsbml.ASTNode) -> bool:
    """Whether the tree calls a user function, which converts to a nameless node."""
    if node.getType() == libsbml.AST_FUNCTION and not node.getName():
        return True
    return any(
        _has_unnamed_call(node.getChild(i)) for i in range(node.getNumChildren())
    )


def _event_trigger(name: str, event: Event) -> libsbml.ASTNode:
    if event.condition is not None:
        return _event_math(name, "condition", event.condition.fn, event.condition.args)
    sbml_node = libsbml.ASTNode(
        libsbml.AST_RELATIONAL_GT
        if event.direction == "rising"
        else libsbml.AST_RELATIONAL_LT
    )
    sbml_node.addChild(
        _event_math(name, "trigger_fn", event.trigger_fn, event.trigger_args)
    )
    zero = libsbml.ASTNode(libsbml.AST_REAL)
    zero.setValue(0.0)
    sbml_node.addChild(zero)
    return sbml_node


def _event_number_or_math(
    name: str, field: str, value: float | Derived
) -> libsbml.ASTNode:
    if isinstance(value, Derived):
        return _event_math(name, field, value.fn, value.args)
    sbml_node = libsbml.ASTNode(libsbml.AST_REAL)
    sbml_node.setValue(float(value))
    return sbml_node


def _check_event_exportable(name: str, event: Event) -> None:
    if event.direction == "both":
        msg = (
            f"Can't export event {name!r} to SBML: direction='both' has no SBML "
            "equivalent - split it into a rising and a falling event"
        )
        raise NotImplementedError(msg)
    if event.once:
        msg = f"Can't export event {name!r} to SBML: once=True has no SBML equivalent"
        raise NotImplementedError(msg)


def _warn_unordered_event_targets(events: dict[str, Event]) -> None:
    """Warn if events sharing a target may run in a different order in SBML.

    SBML leaves the order of simultaneous unprioritised events undefined and
    picks randomly among equal priorities, while MxlPy runs them in
    declaration order. Only distinct constant priorities fix the order.
    """
    by_target: dict[str, list[Event]] = {}
    for event in events.values():
        for target in event.assignments:
            by_target.setdefault(target, []).append(event)
    unordered = []
    for target, target_events in by_target.items():
        if len(target_events) < 2:  # noqa: PLR2004
            continue
        priorities = [e.priority for e in target_events]
        if any(p is None or isinstance(p, Derived) for p in priorities) or len(
            set(priorities)
        ) < len(priorities):
            unordered.append(target)
    if unordered:
        msg = (
            f"Several events assign {unordered} without distinct constant "
            "priorities: SBML doesn't fix their order at a shared instant "
            "(MxlPy runs them in declaration order)"
        )
        warnings.warn(msg, UserWarning, stacklevel=5)


def _create_sbml_events(
    *,
    model: KineticModelBuilder,
    sbml_model: libsbml.Model,
) -> None:
    """Create the events for the sbml model."""
    events = model.get_raw_events(as_copy=False)
    for name, event in events.items():
        _check_event_exportable(name, event)
    _warn_unordered_event_targets(events)

    for name, event in events.items():
        sbml_event = sbml_model.createEvent()
        sbml_event.setId(_sbml_id(name))
        sbml_event.setName(name)
        sbml_event.setUseValuesFromTriggerTime(event.values_at == "trigger")

        trigger = sbml_event.createTrigger()
        trigger.setMath(_event_trigger(name, event))
        trigger.setInitialValue(not event.fire_at_initial_time)
        trigger.setPersistent(event.persistent_trigger)

        if event.is_delayed:
            sbml_event.createDelay().setMath(
                _event_number_or_math(name, "delay", event.delay)
            )
        if event.priority is not None:
            sbml_event.createPriority().setMath(
                _event_number_or_math(name, "priority", event.priority)
            )
        for target, assignment in event.assignments.items():
            ea = sbml_event.createEventAssignment()
            ea.setVariable(_sbml_id(target))
            ea.setMath(
                _event_math(
                    name, f"assignment to {target!r}", assignment.fn, assignment.args
                )
            )


def _model_to_sbml(
    model: KineticModelBuilder,
    *,
    model_name: str,
    units: dict[str, AtomicUnit],
    extent_units: str,
    substance_units: str,
    time_units: str,
    compartments: dict[str, Compartment],
) -> libsbml.SBMLDocument:
    """Export model to sbml."""
    if terms := model.get_term_names():
        msg = f"SBML has no terms, can't export {terms}"
        raise NotImplementedError(msg)
    doc = _create_sbml_document()
    sbml_model = _create_sbml_model(
        model_name=model_name,
        doc=doc,
        extent_units=extent_units,
        substance_units=substance_units,
        time_units=time_units,
    )
    _set_annotations(sbml_model, model.get_annotations(), is_model=True)
    _create_sbml_units(units=units, sbml_model=sbml_model)
    _create_sbml_compartments(compartments=compartments, sbml_model=sbml_model)
    # Actual model components
    _create_sbml_parameters(model=model, sbml_model=sbml_model)
    _create_sbml_derived_parameters(model=model, sbml_model=sbml_model)
    _create_sbml_variables(model=model, sbml_model=sbml_model)
    _create_sbml_derived_variables(model=model, sbml_model=sbml_model)
    _create_sbml_reactions(model=model, sbml_model=sbml_model)
    _create_sbml_events(model=model, sbml_model=sbml_model)
    return doc


def _default_compartments(
    compartments: dict[str, Compartment] | None,
) -> dict[str, Compartment]:
    if compartments is None:
        return {
            "compartment": Compartment(
                name="compartment",
                dimensions=3,
                size=1,
                units="litre",
                is_constant=True,
            )
        }
    return compartments


def _default_model_name(model_name: str | None) -> str:
    if model_name is None:
        return "model"
    return model_name


def _default_units(units: dict[str, AtomicUnit] | None) -> dict[str, AtomicUnit]:
    if units is None:
        return {
            "per_second": AtomicUnit(
                kind=libsbml.UNIT_KIND_SECOND,
                exponent=-1,
                scale=0,
                multiplier=1,
            )
        }
    return units


def write(
    model: KineticModelBuilder,
    file: Path,
    *,
    model_name: str | None = None,
    units: dict[str, AtomicUnit] | None = None,
    compartments: dict[str, Compartment] | None = None,
    extent_units: str = "mole",
    substance_units: str = "mole",
    time_units: str = "second",
) -> Path:
    """Export a metabolic model to an SBML file.

    Parameters
    ----------
    model
        Model instance to export.
    file
        Name of the SBML file to create.
    model_name
        Name of the model.
    units
        Dictionary of units to use in the SBML file (default: None).
    compartments
        Dictionary of compartments to use in the SBML file (default: None).
    extent_units
        Units for the extent of reactions (default: "mole").
    substance_units
        Units for the amount of substances (default: "mole").
    time_units
        Units for time (default: "second").

    Returns
    -------
    str | None
        None if the export is successful.

    """
    doc = _model_to_sbml(
        model=model,
        model_name=_default_model_name(model_name),
        units=_default_units(units),
        extent_units=extent_units,
        substance_units=substance_units,
        time_units=time_units,
        compartments=_default_compartments(compartments),
    )

    # libsbml signals failure (e.g. a missing directory) only by returning 0
    if not libsbml.writeSBMLToFile(doc, str(file)):
        msg = f"Could not write SBML file {file}"
        raise OSError(msg)
    return file
