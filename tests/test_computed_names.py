# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Scans, Monte Carlo runs and fits reject derived and assigned parameters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    InitialAssignment,
    KineticModelBuilder,
    Simulator,
    fit,
    fns,
    make_protocol,
    mc,
    scan,
)

if TYPE_CHECKING:
    from collections.abc import Callable

TIMES = np.linspace(0.0, 2.0, 5)
ASSIGNED = r"'k3' \(from \['k1'\]\)"
DERIVED = r"'d1' \(from \['k1'\]\)"


def _model() -> KineticModelBuilder:
    """x -> with rate k3 x, k3 = 2 k1 an initial assignment and d1 = 2 k1 derived."""
    return (
        KineticModelBuilder()
        .add_variables({"x": 5.0, "y": 0.0})
        .add_parameters(
            {"k0": 1.0, "k1": 1.0, "k3": InitialAssignment(fn=fns.twice, args=["k1"])}
        )
        .add_derived("d1", fns.twice, args=["k1"])
        .add_reaction("v0", fns.constant, args=["k0"], stoichiometry={"x": 1})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k3"], stoichiometry={"x": -1, "y": 1}
        )
    )


def _protocol() -> pd.DataFrame:
    return make_protocol([(1.0, {"k0": 1.0}), (1.0, {"k0": 2.0})])


def _frame(name: str) -> pd.DataFrame:
    return pd.DataFrame({name: [1.0, 2.0]})


SCANS: dict[str, Callable[[KineticModelBuilder, pd.DataFrame], object]] = {
    "scan.steady_state": lambda m, df: scan.steady_state(m, to_scan=df, parallel=False),
    "scan.time_course": lambda m, df: scan.time_course(
        m, to_scan=df, time_points=TIMES, parallel=False
    ),
    "scan.protocol": lambda m, df: scan.protocol(
        m, to_scan=df, protocol=_protocol(), parallel=False
    ),
    "scan.protocol_time_course": lambda m, df: scan.protocol_time_course(
        m, to_scan=df, protocol=_protocol(), time_points=TIMES, parallel=False
    ),
    "mc.steady_state": lambda m, df: mc.steady_state(m, mc_to_scan=df, parallel=False),
    "mc.time_course": lambda m, df: mc.time_course(
        m, mc_to_scan=df, time_points=TIMES, parallel=False
    ),
    "mc.protocol": lambda m, df: mc.protocol(
        m, mc_to_scan=df, protocol=_protocol(), parallel=False
    ),
    "mc.protocol_time_course": lambda m, df: mc.protocol_time_course(
        m, mc_to_scan=df, protocol=_protocol(), time_points=TIMES, parallel=False
    ),
    "mc.scan_steady_state": lambda m, df: mc.scan_steady_state(
        m, to_scan=_frame("k0"), mc_to_scan=df, parallel=False
    ),
    "mc.scan_steady_state(to_scan)": lambda m, df: mc.scan_steady_state(
        m, to_scan=df, mc_to_scan=_frame("k0"), parallel=False
    ),
    "mc.variable_elasticities": lambda m, df: mc.variable_elasticities(
        m, mc_to_scan=df, variables={"x": 1.0, "y": 1.0}, parallel=False
    ),
    "mc.parameter_elasticities": lambda m, df: mc.parameter_elasticities(
        m, mc_to_scan=df, to_scan=["k0"], variables={"x": 1.0, "y": 1.0}, parallel=False
    ),
    "mc.response_coefficients": lambda m, df: mc.response_coefficients(
        m, mc_to_scan=df, to_scan=["k0"], parallel=False
    ),
}


@pytest.mark.parametrize("call", SCANS.values(), ids=list(SCANS))
@pytest.mark.parametrize(("name", "match"), [("k3", ASSIGNED), ("d1", DERIVED)])
def test_scans_reject_computed_parameters(
    call: Callable[[KineticModelBuilder, pd.DataFrame], object], name: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        call(_model(), _frame(name))


@pytest.mark.parametrize(
    "call",
    [SCANS["scan.time_course"], SCANS["mc.time_course"]],
    ids=["scan", "mc"],
)
def test_scans_allow_free_parameters_and_variables(
    call: Callable[[KineticModelBuilder, pd.DataFrame], object],
) -> None:
    call(_model(), pd.DataFrame({"k1": [1.0, 2.0], "x": [1.0, 2.0]}))


def _data() -> pd.DataFrame:
    res = Simulator(_model()).simulate_time_course(TIMES).get_result().unwrap_or_err()
    return res.variables.loc[TIMES[1:]]


@pytest.mark.parametrize(("name", "match"), [("k3", ASSIGNED), ("d1", DERIVED)])
def test_fits_reject_computed_parameters(name: str, match: str) -> None:
    minimizer = fit.LeastSquaresMinimizer()
    with pytest.raises(ValueError, match=match):
        fit.time_course(_model(), p0={name: 1.0}, data=_data(), minimizer=minimizer)
    with pytest.raises(ValueError, match=match):
        fit.steady_state(
            _model(),
            p0={"k1": 1.0, name: 1.0},
            data=_data().iloc[-1],
            minimizer=minimizer,
        )
    with pytest.raises(ValueError, match=match):
        fit.joint_time_course(
            [fit.FitSettings(model=_model(), data=_data())],
            p0={name: 1.0},
            minimizer=minimizer,
            parallel=False,
        )


def test_fits_allow_free_parameters_and_variables() -> None:
    res = fit.time_course(
        _model(),
        p0={"k1": 0.7, "x": 4.0},
        data=_data(),
        minimizer=fit.LeastSquaresMinimizer(),
    ).unwrap_or_err()
    assert res.best_pars["k1"] == pytest.approx(1.0, rel=1e-4)
    assert res.best_pars["x"] == pytest.approx(5.0, rel=1e-4)
