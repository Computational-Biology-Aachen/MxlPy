# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import sympy

from mxlpy import Derived, Model, Scipy, Simulator
from mxlpy.sbml import read, write
from mxlpy.sbml._import import trigger_to_root

if TYPE_CHECKING:
    from pathlib import Path


def test_free_symbols() -> None:
    # FIXME: implement this
    assert True


def test_import_from_path() -> None:
    # FIXME: implement this
    assert True


def test_read() -> None:
    # FIXME: implement this
    assert True


def test_valid_filename() -> None:
    # FIXME: implement this
    assert True


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


_SBML_HEAD = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments>
      <compartment id="C" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S1" compartment="C" initialAmount="1" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="S2" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="1" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="decay" reversible="false">
        <listOfReactants>
          <speciesReference id="sr1" species="S1" stoichiometry="1" constant="false"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="S2" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>k</ci><ci>S1</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
    <listOfEvents>
      <event id="dose" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><geq/>
              <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>
              <cn>2</cn>
            </apply>
          </math>
        </trigger>
        <listOfEventAssignments>
          <eventAssignment variable="{target}">
            <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>5</cn></math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>
"""


def _write_sbml(tmp_path: Path, target: str) -> Path:
    path = tmp_path / "events.xml"
    path.write_text(_SBML_HEAD.replace("{target}", target))
    return path


def _decay(k: float, s1: float) -> float:
    return k * s1


def _time_minus_2(t: float) -> float:
    return t - 2.0


def _time_ge_2(t: float) -> bool:
    return t >= 2.0


def _five() -> float:
    return 5.0


def test_read_event_matches_hand_built_model(tmp_path: Path) -> None:
    imported = read(_write_sbml(tmp_path, "S1"), via_temp_file=False)
    assert imported.get_event_names() == ["dose"]
    event = imported.get_raw_events()["dose"]
    assert event.direction == "rising"
    assert event.condition is not None
    assert not event.fire_at_initial_time

    hand = (
        Model()
        .add_variable("S1", 1.0)
        .add_variable("S2", 0.0)
        .add_parameter("k", 1.0)
        .add_reaction(
            "decay", _decay, args=["k", "S1"], stoichiometry={"S1": -1, "S2": 1}
        )
        .add_event(
            "dose",
            _time_minus_2,
            trigger_args=["time"],
            assignments={"S1": Derived(fn=_five, args=[])},
            direction="rising",
            condition=Derived(fn=_time_ge_2, args=["time"]),
        )
    )
    t = np.linspace(0, 4, 41)

    def s1(model: Model) -> np.ndarray:
        res = Simulator(model, integrator=Scipy).simulate_time_course(t)
        v = res.get_result().unwrap_or_err().get_variables()["S1"]
        v = cast(pd.Series, v[~v.index.duplicated(keep="last")])
        return v.reindex(t).to_numpy()

    got, want = s1(imported), s1(hand)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)
    assert got[-1] == pytest.approx(5.0 * math.exp(-2.0), rel=1e-5)


def test_read_event_stoichiometry_target(tmp_path: Path) -> None:
    # pysbml turns a non-constant speciesReference into a variable the
    # stoichiometry reads, so an event can assign it like any variable.
    model = read(_write_sbml(tmp_path, "sr1"), via_temp_file=False)
    assert list(model.get_raw_events()["dose"].assignments) == ["sr1"]
    stoich = model.get_raw_reactions()["decay"].stoichiometry["S1"]
    assert isinstance(stoich, Derived)
    assert stoich.args == ["sr1"]


def test_write_imported_events_round_trip(tmp_path: Path) -> None:
    model = read(_write_sbml(tmp_path, "S1"), via_temp_file=False)
    reread = read(write(model, tmp_path / "out.xml"), via_temp_file=False)
    assert reread.get_event_names() == ["dose"]
    event = reread.get_raw_events()["dose"]
    assert list(event.assignments) == ["S1"]
    assert not event.fire_at_initial_time
    assert event.values_at == "trigger"


def test_trigger_to_root() -> None:
    x, y, t = sympy.symbols("x y time")
    assert trigger_to_root(x > 2)[0] == x - 2
    assert trigger_to_root(x <= y)[0] == y - x
    root, cond = trigger_to_root(sympy.And(x > 1, t >= 3))
    assert root == sympy.Min(x - 1, t - 3)
    assert cond == sympy.And(x > 1, t >= 3)
    assert trigger_to_root(sympy.Or(x > 1, y < 0))[0] == sympy.Max(x - 1, -y)
    assert trigger_to_root(sympy.Not(x > 1))[0] == 1 - x
    # Non-relational: step function float(cond) - 0.5.
    root, cond = trigger_to_root(sympy.Eq(x, 1))
    assert root.subs(x, 1) == pytest.approx(0.5)
    assert root.subs(x, 2) == pytest.approx(-0.5)
    root, cond = trigger_to_root(x)
    assert cond == sympy.Ne(x, 0)
