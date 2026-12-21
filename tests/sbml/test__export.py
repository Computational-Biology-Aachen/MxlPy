# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from pathlib import Path

import libsbml
import pytest

from mxlpy import KineticModelBuilder
from mxlpy.sbml import write
from mxlpy.sbml._export import _sbmlify_fn


def test_docstringremover_visit_expr() -> None:
    # FIXME: implement this
    assert True


def test_identifierreplacer_visit_name() -> None:
    # FIXME: implement this
    assert True


def test_write(tmp_path: Path) -> None:
    file = write(KineticModelBuilder().add_variable("x", 1.0), tmp_path / "m.xml")
    assert file.read_text().startswith("<?xml")


def test_write_missing_directory_raises(tmp_path: Path) -> None:
    file = tmp_path / "missing" / "m.xml"
    with pytest.raises(OSError, match="Could not write SBML file"):
        write(KineticModelBuilder().add_variable("x", 1.0), file)


def _and_or(a: float, b: float, t: float) -> bool:
    return a > 1 and (b < 2 or t >= 3)


def _chained(a: float, b: float, c: float) -> bool:
    return a < b <= c


def test_mathml_time_is_csymbol() -> None:
    node = _sbmlify_fn(_and_or, ["x", "y", "time"])
    assert node.getChild(1).getChild(1).getChild(0).getType() == libsbml.AST_NAME_TIME
    assert node.getChild(0).getChild(0).getType() == libsbml.AST_NAME


def test_mathml_and_or() -> None:
    node = _sbmlify_fn(_and_or, ["x", "y", "time"])
    assert libsbml.formulaToL3String(node) == "(x > 1) && ((y < 2) || (time >= 3))"


def test_mathml_chained_compare() -> None:
    node = _sbmlify_fn(_chained, ["x", "y", "z"])
    assert libsbml.formulaToL3String(node) == "(x < y) && (y <= z)"


def test_mathml_digit_leading_name() -> None:
    node = _sbmlify_fn(_chained, ["1x", "y", "z"])
    assert libsbml.formulaToL3String(node) == "(ID_1x < y) && (y <= z)"
