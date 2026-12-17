# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Derivatives of a root's simultaneous sets (#309).

A root's `parameters` and `initial` are expressions over the state before
the set: its parameters and the initial values at those parameters. Only the
model's own initial assignments follow the new parameters. Forward
sensitivities and adjoints, run by Python and in C, against central
differences of the values.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import Model, adjoint_sensitivities, analysis
from mxlpy.analysis import _conditions
from mxlpy.integrators import Scipy
from mxlpy.integrators.int_native import Native
from mxlpy.runners import KineticRunner
from mxlpy.types import InitialAssignment

SCIPY = partial(Scipy, rtol=1e-11, atol=1e-13)
NATIVE = partial(Native, rtol=1e-11, atol=1e-13)
T = [0.0, 0.5, 1.0]
WRT = ["k", "q"]
THETA = {"k": 1.5, "q": 0.7}


def _name(v: str) -> dict[str, Any]:
    return {"type": "Name", "value": v}


def _num(v: float) -> dict[str, Any]:
    return {"type": "Num", "value": v}


def _twice(v: str) -> dict[str, Any]:
    return {"type": "Mul", "children": [_num(2), _name(v)]}


# root sets, whether x0 = k^2 is an initial assignment, and d z(0) / d (k, q)
CASES: dict[str, tuple[dict[str, Any], bool, tuple[float, float]]] = {
    "scaled": (
        {"initial": {"z": _twice("init.x")}, "parameters": {"k": _twice("param.k")}},
        True,
        (6.0, 0.0),
    ),
    "constant": (
        {"initial": {"z": _twice("init.x")}, "parameters": {"k": 4.0}},
        True,
        (6.0, 0.0),
    ),
    "parameter": (
        {"initial": {"z": _name("param.k")}, "parameters": {"k": _twice("param.k")}},
        False,
        (1.0, 0.0),
    ),
    "untouched": ({"initial": {"z": _twice("init.x")}}, True, (6.0, 0.0)),
    "swap": (
        {
            "initial": {
                "z": {"type": "Add", "children": [_name("param.k"), _name("init.x")]}
            },
            "parameters": {"k": _name("param.q"), "q": _name("param.k")},
        },
        True,
        (4.0, 0.0),
    ),
}


def _model(*, assigned: bool, **theta: float) -> Model:
    m = Model()
    m.add_parameters(THETA | theta)
    x0 = InitialAssignment(fn=lambda k: k**2, args=["k"]) if assigned else 1.0
    m.add_variables({"x": x0, "z": 0.3})
    m.add_reaction(
        "vx", lambda k, x: 0.2 * k * x, args=["k", "x"], stoichiometry={"x": -1}
    )
    m.add_reaction(
        "vz", lambda q, z: 0.3 * q * z, args=["q", "z"], stoichiometry={"z": -1}
    )
    return m


def _scenario(case: str) -> analysis.Scenario:
    sets = CASES[case][0]
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [
                {
                    "id": "a",
                    "scenarios": {
                        "s": {**sets, "simulate": {"kind": "timeCourse", "tEval": T}}
                    },
                }
            ],
        }
    )
    return a.scenarios["s"]


def _central(case: str, integrator: Any) -> dict[str, pd.DataFrame]:
    """Central differences of x and z w.r.t. every name in `WRT`."""
    out = {}
    for k in WRT:
        h = 1e-4 * THETA[k]
        up, down = (
            _conditions.simulate(
                _model(assigned=CASES[case][1], **{k: THETA[k] + d}),
                _scenario(case),
                np.array(T),
                KineticRunner(integrator=integrator),
            )
            .unwrap_or_err()
            .get_variables()[["x", "z"]]
            for d in (h, -h)
        )
        out[k] = (up - down) / (2 * h)
    return out


@pytest.mark.parametrize("integrator", [SCIPY, NATIVE], ids=["python", "native"])
@pytest.mark.parametrize("case", list(CASES))
def test_forward_rows_of_a_root_set_read_the_state_before(
    case: str, integrator: Any
) -> None:
    got = _conditions.sensitivities(
        _model(assigned=CASES[case][1]),
        _scenario(case),
        np.array(T),
        WRT,
        KineticRunner(integrator=integrator),
    ).unwrap_or_err()
    want = _central(case, integrator)
    z0 = [float(got.derivatives[k]["z"].iloc[0]) for k in WRT]
    np.testing.assert_allclose(z0, CASES[case][2], rtol=1e-6, atol=1e-9)
    # max |got - want| / max |want| over all names
    a = np.stack([got.derivatives[k][["x", "z"]].to_numpy(dtype=float) for k in WRT])
    b = np.stack([want[k].to_numpy(dtype=float) for k in WRT])
    assert np.abs(a - b).max() / np.abs(b).max() <= 1e-6


@pytest.mark.parametrize(
    ("integrator", "method"),
    [
        (SCIPY, "adjoint"),
        (SCIPY, "forward"),
        (NATIVE, "discrete_adjoint"),
        (NATIVE, "continuous_adjoint"),
    ],
    ids=["python-adjoint", "python-forward", "native-discrete", "native-continuous"],
)
@pytest.mark.parametrize("case", list(CASES))
def test_adjoint_of_a_root_set_reads_the_state_before(
    case: str, integrator: Any, method: Any
) -> None:
    pb = adjoint_sensitivities.scenario_pullback(
        _model(assigned=CASES[case][1]),
        {"s": _scenario(case)},
        {"s": None},
        WRT,
        columns=["x", "z"],
        integrator=integrator,
        method=method,
    ).unwrap_or_err()
    simulated = pb.simulated["s"]
    assert isinstance(simulated, pd.DataFrame)
    w = pd.DataFrame(
        np.random.default_rng(0).normal(size=simulated.shape),
        index=simulated.index,
        columns=simulated.columns,
    )
    got = pb({"s": w}).unwrap_or_err().gradient.reindex(WRT).to_numpy(dtype=float)
    diffs = _central(case, integrator)
    cot = w[["x", "z"]].to_numpy(dtype=float)
    want = np.array([(cot * diffs[k].to_numpy(dtype=float)).sum() for k in WRT])
    assert np.abs(got - want).max() / np.abs(want).max() <= 1e-6
