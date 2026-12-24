# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Golden equality of the op semantics before vs after merging the executors (#294 2a).

`conditions-golden.json` holds the values and forward sensitivities of fit
conditions (`_conditions.simulate` / `sensitivities`) and the outputs of
`analysis.execute`, recorded with the separate `_conditions._Run` before it
folded into `_ops.Executor`. Values must stay equal to the rounding of the
integrators; sensitivities to the central differences `_Run._row` took for
expressions (now symbolic, `_model.value_gradient`).

Regenerate (only on purpose, e.g. after an integrator change) with
`MXLPY_REGENERATE_GOLDEN=1 pytest tests/analysis/test_golden_executor.py -n 0`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import InitialAssignment, Model, analysis, fns
from mxlpy.analysis import _conditions
from mxlpy.integrators import FallbackIntegrator
from mxlpy.runners import default_runner

FIXTURE = Path(__file__).parent / "conditions-golden.json"
REGENERATE = os.environ.get("MXLPY_REGENERATE_GOLDEN") == "1"
TIMES = [float(t) for t in np.linspace(0, 5, 11)]
WRT = ["k_in", "k_out"]


def _model(*, assigned: bool = False) -> Model:
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "s_in": 1.0})
    m.add_variables({"x": 0.0, "y": 0.0})
    if assigned:
        # initial assignments of a parameter and a variable (chain factors)
        m.add_parameter("k_y", InitialAssignment(fn=fns.twice, args=["k_out"]))
        m.update_variable("y", InitialAssignment(fn=fns.twice, args=["k_in"]))
    else:
        m.add_parameter("k_y", 0.3)
    m.add_reaction(
        "v_in", lambda k, s: k * s, args=["k_in", "s_in"], stoichiometry={"x": 1}
    )
    m.add_reaction(
        "v_xy", lambda k, x: k * x, args=["k_out", "x"], stoichiometry={"x": -1, "y": 1}
    )
    m.add_reaction(
        "v_y", lambda k, y: k * y, args=["k_y", "y"], stoichiometry={"y": -1}
    )
    m.add_derived("total", lambda x, y: x + y, args=["x", "y"])
    return m


def _mul(*children: Any) -> dict[str, Any]:
    return {"type": "Mul", "children": list(children)}


def _name(value: str) -> dict[str, Any]:
    return {"type": "Name", "value": value}


def _num(value: float) -> dict[str, Any]:
    return {"type": "Num", "value": value}


SCENARIOS: dict[str, Any] = {
    "dark": {"pre": [{"kind": "steadyState"}]},
    "light": {
        "from": "dark",
        "parameters": {"s_in": 3.0},
        "simulate": {"kind": "timeCourse", "tEval": TIMES},
    },
    "bolus": {
        "from": "light",
        "initial": {"x": _mul(_name("init.x"), _num(2))},
        "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0]},
    },
    "steps": {
        "from": "dark",
        "simulate": {
            "kind": "protocol",
            "steps": [
                {"duration": 1, "set": {"s_in": 2.0}},
                {"duration": 2, "set": {"s_in": 0.5}},
            ],
        },
    },
    "pulsed": {
        "pre": [{"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0], "set": {"s_in": 4.0}}],
        "simulate": {"kind": "timeCourse", "tEval": TIMES},
    },
    "settled": {
        "from": "light",
        "parameters": {"s_in": 2.0},
        "simulate": {"kind": "steadyState"},
    },
    "rooted": {
        "initial": {
            "x": {"type": "Add", "children": [_name("init.y"), _name("param.k_in")]},
            "y": _mul(_name("param.s_in"), _num(0.5)),
        },
        "simulate": {"kind": "timeCourse", "tEval": TIMES},
    },
    "scaled": {
        "from": "dark",
        "initial": {"y": _mul(_name("init.x"), _name("init.y"))},
        "simulate": {
            "kind": "protocol",
            "tEval": [0.5, 1.0, 2.5, 3.0],
            "steps": [
                {"duration": 1, "set": {"s_in": 2.0}},
                {"duration": 2, "set": {"s_in": 0.5}},
            ],
        },
    },
    # a stage chain with an edit, and a continuation of it: the edit is a
    # SWITCH of the C executor (#296, #299)
    "staged": {
        "from": "dark",
        "stages": [
            {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0]}},
            {
                "edits": [{"removeReaction": "v_y"}],
                "simulate": {"kind": "timeCourse", "tEval": [0.0, 0.5, 1.0]},
            },
        ],
    },
    "unstaged": {
        "from": "staged",
        "parameters": {"s_in": 2.0},
        "simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]},
    },
}

# condition -> (data times, None for steady-state data)
CONDITIONS: dict[str, list[float] | None] = {
    "light": TIMES,
    "bolus": [5.0, 6.0, 7.0],
    "steps": [float(t) for t in np.linspace(0, 3, 7)],
    "pulsed": TIMES,
    "settled": None,
    "rooted": TIMES,
    "scaled": [0.5, 1.0, 2.5, 3.0],
}


def _scenarios() -> dict[str, analysis.Scenario]:
    [a] = analysis.from_file(
        {"kind": "analysis", "analyses": [{"id": "a", "scenarios": SCENARIOS}]}
    )
    return a.scenarios


def _frame(df: pd.DataFrame | pd.Series) -> dict[str, Any]:
    if isinstance(df, pd.Series):
        df = df.to_frame().T
    return {
        "index": [float(t) for t in df.index],
        "columns": [str(c) for c in df.columns],
        "data": df.to_numpy(dtype=float).tolist(),
    }


def _record() -> dict[str, Any]:
    out: dict[str, Any] = {}
    scenarios = _scenarios()
    for assigned in (False, True):
        for name, times in CONDITIONS.items():
            key = f"{name}{'_assigned' if assigned else ''}"
            t = None if times is None else np.asarray(times)
            m = _model(assigned=assigned)
            # the golden values are those of this integrator
            runner = type(default_runner(m))(integrator=FallbackIntegrator)
            sim = _conditions.simulate(m, scenarios[name], t, runner)
            sens = _conditions.sensitivities(
                m, scenarios[name], t, WRT, runner
            ).unwrap_or_err()
            out[key] = {
                "values": _frame(sim.unwrap_or_err().get_combined()),
                "simulated": _frame(sens.simulated),
                "derivatives": {k: _frame(v) for k, v in sens.derivatives.items()},
            }
        [a] = analysis.from_file(
            {"kind": "analysis", "analyses": [{"id": "a", "scenarios": SCENARIOS}]}
        )
        res = analysis.execute(_model(assigned=assigned), a)
        out[f"execute{'_assigned' if assigned else ''}"] = {
            k: _frame(v) for k, v in res.scenarios.items() if v is not None
        }
    return out


def _compare(name: str, got: dict[str, Any], want: dict[str, Any], rtol: float) -> None:
    assert got["columns"] == want["columns"], name
    np.testing.assert_allclose(got["index"], want["index"], rtol=0, atol=1e-12)
    a = np.asarray(got["data"], dtype=float)
    b = np.asarray(want["data"], dtype=float)
    # NaN where a stage's edit removed the column
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=name)
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    scale = max(float(np.abs(b).max(initial=0.0)), 1e-12)
    # max |a - b| / max |b| per frame
    assert float(np.abs(a - b).max(initial=0.0)) / scale <= rtol, name


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    out = _record()
    if REGENERATE:
        FIXTURE.write_text(json.dumps(out, indent=1))
    return out


def test_conditions_and_execute_equal_golden(recorded: dict[str, Any]) -> None:
    golden = json.loads(FIXTURE.read_text())
    assert set(recorded) == set(golden)
    for case, want in golden.items():
        got = recorded[case]
        if case.startswith("execute"):
            assert set(got) == set(want), case
            for k in want:
                _compare(f"{case}/{k}", got[k], want[k], 1e-12)
            continue
        _compare(f"{case}/values", got["values"], want["values"], 1e-12)
        _compare(f"{case}/simulated", got["simulated"], want["simulated"], 1e-12)
        assert set(got["derivatives"]) == set(want["derivatives"]), case
        for k in want["derivatives"]:
            # expressions' derivatives were central differences (h = 1e-6)
            _compare(
                f"{case}/d{k}", got["derivatives"][k], want["derivatives"][k], 1e-7
            )
