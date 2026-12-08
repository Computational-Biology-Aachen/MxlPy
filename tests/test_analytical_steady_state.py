# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Closed-form steady states (`mxlpy.symbolic.analytical_steady_state`)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import sympy

from mxlpy import (
    Derived,
    InitialAssignment,
    KineticModelBuilder,
    Simulator,
    fit,
    fns,
)
from mxlpy.serialize import load, save
from mxlpy.symbolic import AnalyticalSteadyState, analytical_steady_state
from tests.models import m_1v_1p_0d_0r_1qss

if TYPE_CHECKING:
    from pathlib import Path


def _moiety(**parameters: float) -> KineticModelBuilder:
    """A -> B -> C -> A (conserved), the first step driven by X; X = kin + stim - kx X."""
    return (
        KineticModelBuilder()
        .add_parameters(
            {"kin": 1.0, "kx": 2.0, "k1": 2.0, "k2": 0.5, "k3": 1.5, "stim": 0.7}
            | parameters
        )
        .add_variables({"A": 1.0, "B": 0.5, "C": 2.0, "X": 1.0})
        .add_reaction("vin", fns.add, args=["kin", "stim"], stoichiometry={"X": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["X", "kx"], stoichiometry={"X": -1}
        )
        .add_reaction(
            "v1",
            fns.mass_action_2s,
            args=["A", "X", "k1"],
            stoichiometry={"A": -1, "B": 1},
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["B", "k2"], stoichiometry={"B": -1, "C": 1}
        )
        .add_reaction(
            "v3", fns.mass_action_1s, args=["C", "k3"], stoichiometry={"C": -1, "A": 1}
        )
    )


def _michaelis_menten(s: float, vmax: float, km: float) -> float:
    return vmax * s / (km + s)


def _chain() -> KineticModelBuilder:
    """-> S1 -> S2 (Michaelis-Menten) ->."""
    return (
        KineticModelBuilder()
        .add_parameters({"kin": 1.0, "k1": 2.0, "vmax": 3.0, "km": 0.5})
        .add_variables({"S1": 1.0, "S2": 2.0})
        .add_reaction("v0", fns.constant, args=["kin"], stoichiometry={"S1": 1})
        .add_reaction(
            "v1",
            fns.mass_action_1s,
            args=["S1", "k1"],
            stoichiometry={"S1": -1, "S2": 1},
        )
        .add_reaction(
            "v2", _michaelis_menten, args=["S2", "vmax", "km"], stoichiometry={"S2": -1}
        )
    )


def _numeric_steady_state(model: KineticModelBuilder) -> dict[str, float]:
    return (
        Simulator(model)
        .simulate_to_steady_state(tolerance=1e-12)
        .get_result()
        .unwrap_or_err()
        .get_new_y0()
    )


def _closed_form(
    res: AnalyticalSteadyState, values: dict[str, float]
) -> dict[str, float]:
    subs = {sympy.Symbol(k): v for k, v in values.items()}
    return {
        k: float(cast(sympy.Expr, v.xreplace(subs))) for k, v in res.expressions.items()
    }


def _max_rel_error(a: dict[str, float], b: dict[str, float]) -> float:
    return max(abs(a[k] - b[k]) / max(abs(b[k]), 1e-12) for k in a)


def _rhs_at_start(model: KineticModelBuilder) -> pd.Series:
    return model.get_right_hand_side()


###############################################################################
# States
###############################################################################


def test_states_match_numeric_steady_state() -> None:
    res = analytical_steady_state(_moiety(), zero=["stim"])
    assert res.solved_for == "states"
    assert res.conserved == {"C_tot": {"A": 1, "B": 1, "C": 1}}
    assert res.totals == {"C_tot": pytest.approx(3.5)}
    assert set(res.expressions) == {"A", "B", "C", "X"}

    rng = np.random.default_rng(1)
    names = ["kin", "kx", "k1", "k2", "k3"]
    for _ in range(3):
        pars = dict(zip(names, 10 ** rng.uniform(-1, 1, len(names)), strict=True))
        model = _moiety(**pars, stim=0.0)
        numeric = _numeric_steady_state(model)
        closed = _closed_form(res, pars | {"C_tot": 3.5})
        # max over states of |closed - numeric| / |numeric|
        assert _max_rel_error(closed, numeric) <= 1e-6


@pytest.mark.filterwarnings("ignore:The closed form is not positive")
def test_nonlinear_states_match_numeric() -> None:
    res = analytical_steady_state(_chain(), solve_for="states")
    assert res.conserved == {}
    model = _chain()
    closed = _closed_form(res, model.get_parameter_values())
    assert _max_rel_error(closed, _numeric_steady_state(model)) <= 1e-6


def test_apply_starts_at_steady_state() -> None:
    model = _moiety(stim=0.0)
    applied = analytical_steady_state(model).apply(model)
    assert "C_tot" in applied.get_parameter_names()
    assert "C_tot" not in model.get_parameter_names()  # deep copy
    assert np.abs(_rhs_at_start(applied).to_numpy()).max() < 1e-12
    raw = applied.get_raw_variables()["A"].initial_value
    assert isinstance(raw, InitialAssignment)
    # the totals carry the initial amounts
    ics = applied.get_initial_conditions()
    assert ics["A"] + ics["B"] + ics["C"] == pytest.approx(3.5)


def test_zero_keeps_model_value() -> None:
    model = _moiety()
    res = analytical_steady_state(model, zero=["stim"])
    assert res.zero == ("stim",)
    assert all("stim" not in map(str, e.free_symbols) for e in res.expressions.values())
    applied = res.apply(model)
    assert applied.get_parameter_values()["stim"] == 0.7
    rhs = _rhs_at_start(applied)
    assert cast(float, rhs["X"]) == pytest.approx(0.7)  # the stimulus acts from t = 0
    assert np.abs(rhs.drop("X").to_numpy()).max() < 1e-12


def test_update_variable_replaces_closed_form() -> None:
    model = _moiety(stim=0.0)
    applied = analytical_steady_state(model).apply(model)
    applied.update_variable("A", 5.0)
    assert applied.get_raw_variables()["A"].initial_value == 5.0
    assert applied.get_initial_conditions()["A"] == 5.0


def test_closed_form_follows_parameter_updates() -> None:
    model = _moiety(stim=0.0)
    applied = analytical_steady_state(model).apply(model)
    applied.update_parameters({"k1": 7.0, "C_tot": 10.0})
    ics = applied.get_initial_conditions()
    assert ics["A"] + ics["B"] + ics["C"] == pytest.approx(10.0)
    assert np.abs(_rhs_at_start(applied).to_numpy()).max() < 1e-12


@pytest.mark.filterwarnings("ignore:The closed form is not positive")
def test_constant_state_is_kept() -> None:
    model = _chain().add_variable("E", 1.5)
    model.update_reaction("v0", fn=fns.mul, args=["kin", "E"])
    res = analytical_steady_state(model, solve_for="states")
    assert "E" not in res.expressions
    assert sympy.Symbol("E") in res.expressions["S1"].free_symbols
    applied = res.apply(model)
    assert applied.get_initial_conditions()["E"] == 1.5
    assert np.abs(_rhs_at_start(applied).to_numpy()).max() < 1e-12


def test_quadratic_branches() -> None:
    # dX/dt = k0 - k1 X + k2 X^2 with roots (3 ± sqrt(5)) / 2
    model = (
        KineticModelBuilder()
        .add_parameters({"k0": 1.0, "k1": 3.0, "k2": 1.0})
        .add_variable("X", 1.0)
        .add_reaction("v0", fns.constant, args=["k0"], stoichiometry={"X": 1})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["X", "k1"], stoichiometry={"X": -1}
        )
        .add_reaction(
            "v2", fns.mass_action_2s, args=["X", "X", "k2"], stoichiometry={"X": 1}
        )
    )
    with pytest.raises(ValueError, match="branch="):
        analytical_steady_state(model, solve_for="states")
    roots = []
    for branch in (0, 1):
        # complex at samples with k1^2 < 4 k0 k2
        with pytest.warns(UserWarning, match="not positive and exact"):
            res = analytical_steady_state(model, solve_for="states", branch=branch)
        assert len(res.solutions) == 2
        roots.append(_closed_form(res, model.get_parameter_values())["X"])
    assert sorted(roots) == pytest.approx([(3 - np.sqrt(5)) / 2, (3 + np.sqrt(5)) / 2])
    with pytest.raises(ValueError, match="branch=2"):
        analytical_steady_state(model, solve_for="states", branch=2)


def test_check_positivity() -> None:
    res = analytical_steady_state(_moiety(), zero=["stim"])
    check = res.check_positivity(200, seed=1)
    assert check.fraction_positive == 1.0
    assert check.fraction_exact == 1.0
    assert check.failures.empty

    with pytest.raises(ValueError, match="spread"):
        res.check_positivity(spread=1.0)


def test_check_positivity_reports_failures() -> None:
    # X = kin / (vmax - kin) * km is negative when kin > vmax
    model = (
        KineticModelBuilder()
        .add_parameters({"kin": 1.0, "vmax": 3.0, "km": 1.0})
        .add_variable("X", 1.0)
        .add_reaction("v0", fns.constant, args=["kin"], stoichiometry={"X": 1})
        .add_reaction(
            "v1", _michaelis_menten, args=["X", "vmax", "km"], stoichiometry={"X": -1}
        )
    )
    with pytest.warns(UserWarning, match="not positive and exact"):
        res = analytical_steady_state(model, solve_for="states")
    check = res.check_positivity(500, seed=0)
    assert 0 < check.fraction_positive < 1
    assert check.fraction_exact == 1.0
    assert len(check.failures) == round((1 - check.fraction_positive) * 500)
    assert set(check.failures.columns) == {"kin", "vmax", "km", "X"}
    assert bool((check.failures["kin"] > check.failures["vmax"]).all())


def test_timeout_kills_solve() -> None:
    start = time.perf_counter()
    with pytest.raises(TimeoutError):
        # importing sympy alone takes longer than this in the child
        analytical_steady_state(
            _moiety(), zero=["stim"], solve_for="states", timeout=0.01
        )
    assert time.perf_counter() - start < 5


def test_in_process_solve() -> None:
    a = analytical_steady_state(_moiety(), zero=["stim"], timeout=None)
    b = analytical_steady_state(_moiety(), zero=["stim"])
    assert a.expressions == b.expressions


###############################################################################
# Conservation laws
###############################################################################


def _two_moieties() -> KineticModelBuilder:
    """A <-> B (kf/kr), C <-> D, plus the C -> D step catalysed by B."""
    return (
        KineticModelBuilder()
        .add_parameters({"kf": 1.0, "kr": 2.0, "kc": 3.0, "kd": 0.5})
        .add_variables({"A": 1.0, "B": 2.0, "C": 0.5, "D": 1.5})
        .add_reaction(
            "v1",
            fns.mass_action_1s_1p,
            args=["A", "B", "kf", "kr"],
            stoichiometry={"A": -1, "B": 1},
        )
        .add_reaction(
            "v2",
            fns.mass_action_2s,
            args=["C", "B", "kc"],
            stoichiometry={"C": -1, "D": 1},
        )
        .add_reaction(
            "v3", fns.mass_action_1s, args=["D", "kd"], stoichiometry={"D": -1, "C": 1}
        )
    )


def test_auto_laws_eliminate_last_species() -> None:
    res = analytical_steady_state(_two_moieties())
    assert res.conserved == {"B_tot": {"A": 1, "B": 1}, "D_tot": {"C": 1, "D": 1}}
    assert res.totals == {"B_tot": 3.0, "D_tot": 2.0}
    model = _two_moieties()
    closed = _closed_form(res, model.get_parameter_values() | res.totals)
    assert _max_rel_error(closed, _numeric_steady_state(model)) <= 1e-6


def test_auto_law_name_collision() -> None:
    model = _moiety(stim=0.0).add_parameter("C_tot", 1.0)
    res = analytical_steady_state(model)
    assert set(res.conserved) == {"C_tot_2"}
    applied = res.apply(model)
    assert applied.get_parameter_values()["C_tot_2"] == pytest.approx(3.5)
    assert applied.get_parameter_values()["C_tot"] == 1.0


def test_integer_coefficients() -> None:
    # 2 A -> B: 1 A + 2 B is conserved
    model = (
        KineticModelBuilder()
        .add_parameters({"kf": 1.0, "kr": 2.0})
        .add_variables({"A": 1.0, "B": 0.5})
        .add_reaction(
            "v",
            fns.mass_action_1s_1p,
            args=["A", "B", "kf", "kr"],
            stoichiometry={"A": -2, "B": 1},
        )
    )
    res = analytical_steady_state(model, solve_for="states")
    assert res.conserved == {"B_tot": {"A": 1, "B": 2}}
    assert res.totals == {"B_tot": 2.0}
    applied = res.apply(model)
    assert np.abs(_rhs_at_start(applied).to_numpy()).max() < 1e-12
    ics = applied.get_initial_conditions()
    assert ics["A"] + 2 * ics["B"] == pytest.approx(2.0)


def test_user_conserved() -> None:
    res = analytical_steady_state(
        _two_moieties(), conserved={"AB": ["A", "B"], "CD": ["C", "D"]}
    )
    assert res.conserved == {"AB": {"A": 1, "B": 1}, "CD": {"C": 1, "D": 1}}
    assert res.totals == {"AB": 3.0, "CD": 2.0}
    auto = analytical_steady_state(_two_moieties())
    renamed = {
        sympy.Symbol("B_tot"): sympy.Symbol("AB"),
        sympy.Symbol("D_tot"): sympy.Symbol("CD"),
    }
    for k, v in auto.expressions.items():
        assert sympy.simplify(v.xreplace(renamed) - res.expressions[k]) == 0


def test_user_conserved_invalid() -> None:
    with pytest.raises(ValueError, match="doesn't sum to 0"):
        analytical_steady_state(
            _two_moieties(), conserved={"AC": ["A", "C"], "CD": ["C", "D"]}
        )
    with pytest.raises(ValueError, match="independent laws"):
        analytical_steady_state(_two_moieties(), conserved={"AB": ["A", "B"]})
    with pytest.raises(ValueError, match="already exist"):
        analytical_steady_state(
            _two_moieties(), conserved={"kf": ["A", "B"], "CD": ["C", "D"]}
        )
    with pytest.raises(ValueError, match="Unknown names"):
        analytical_steady_state(
            _two_moieties(), conserved={"AB": ["A", "Q"], "CD": ["C", "D"]}
        )


@pytest.mark.filterwarnings("ignore:The closed form is not positive")
def test_dynamic_stoichiometry_needs_conserved() -> None:
    model = _chain()
    model.update_reaction(
        "v1",
        stoichiometry={"S1": -1, "S2": Derived(fn=fns.constant, args=["kin"])},
    )
    with pytest.raises(ValueError, match="pass `conserved=`"):
        analytical_steady_state(model)
    res = analytical_steady_state(model, conserved={})
    assert res.conserved == {}


def test_total_from_initial_assignment() -> None:
    model = _moiety(stim=0.0, f=3.0)
    model.update_variable("B", InitialAssignment(fn=fns.mul, args=["k2", "f"]))
    res = analytical_steady_state(model)
    assert res.totals == {"C_tot": pytest.approx(1.0 + 1.5 + 2.0)}
    applied = res.apply(model)
    total = applied.get_raw_parameters()["C_tot"].value
    assert isinstance(total, InitialAssignment)
    assert total.args == ["k2", "f"]
    # the total follows the parameters of the initial assignment
    applied.update_parameter("f", 5.0)
    ics = applied.get_initial_conditions()
    assert ics["A"] + ics["B"] + ics["C"] == pytest.approx(1.0 + 2.5 + 2.0)


def test_total_from_initial_assignment_reading_variables() -> None:
    model = _moiety(stim=0.0)
    model.update_variable("B", InitialAssignment(fn=fns.twice, args=["X"]))
    with pytest.raises(ValueError, match="can only derive from parameters"):
        analytical_steady_state(model)


###############################################################################
# Parameters
###############################################################################


def test_solve_for_parameter_list() -> None:
    model = _chain()
    res = analytical_steady_state(model, solve_for=["kin", "vmax"])
    assert res.solved_for == "parameters"
    assert res.totals == {}
    s1, s2, k1, km = sympy.symbols("S1 S2 k1 km")
    assert sympy.simplify(res.expressions["kin"] - k1 * s1) == 0
    assert sympy.simplify(res.expressions["vmax"] - k1 * s1 * (km + s2) / s2) == 0
    applied = res.apply(model)
    assert applied.get_initial_conditions() == {"S1": 1.0, "S2": 2.0}
    assert np.abs(_rhs_at_start(applied).to_numpy()).max() < 1e-12
    # the solved parameters follow the initial conditions
    applied.update_variable("S2", 4.0)
    assert np.abs(_rhs_at_start(applied).to_numpy()).max() < 1e-12


def test_solve_for_parameters_auto_prefers_outflux() -> None:
    # sympy finds no positive state branch: S2 = km k1 S1 / (vmax - k1 S1) < 0
    model = _chain().update_parameters({"vmax": 1.0})
    res = analytical_steady_state(model)
    assert res.solved_for == "parameters"
    assert set(res.expressions) == {"k1", "vmax"}  # consumption terms of S1, S2
    assert np.abs(_rhs_at_start(res.apply(model)).to_numpy()).max() < 1e-12


def test_solve_for_parameters_auto_respects_exclude() -> None:
    model = _chain().update_parameters({"vmax": 1.0})
    res = analytical_steady_state(model, exclude=["k1"])
    assert set(res.expressions) == {"kin", "vmax"}


@pytest.mark.filterwarnings("ignore:The closed form is not positive")
def test_solve_for_parameters_negative() -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"kin": 5.0, "kneg": -10.0, "k1": 1.0})
        .add_variable("S", 1.0)
        .add_reaction("v0", fns.add, args=["kin", "kneg"], stoichiometry={"S": 1})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k1"], stoichiometry={"S": -1}
        )
    )
    with pytest.raises(ValueError, match="positive at the nominal"):
        analytical_steady_state(model, solve_for="auto", exclude=["kin", "k1"])
    with pytest.warns(UserWarning, match="positive at the nominal"):
        res = analytical_steady_state(model, solve_for=["kneg"])
    k1, s, kin = sympy.symbols("k1 S kin")
    value = res.expressions["kneg"].xreplace({k1: 1, s: 1, kin: 5})
    assert value == -4


def test_solve_for_parameters_not_unique() -> None:
    with pytest.raises(ValueError, match=r"no solution|not unique"):
        analytical_steady_state(_chain(), solve_for=["kin"])


def test_solve_for_parameters_nonlinear() -> None:
    with pytest.raises(ValueError, match="jointly linear"):
        analytical_steady_state(_chain(), solve_for=["kin", "km"])


###############################################################################
# Applied model: serialize, fit
###############################################################################


def test_applied_model_serializes(tmp_path: Path) -> None:
    model = _moiety()
    applied = analytical_steady_state(model, zero=["stim"]).apply(model)
    path = tmp_path / "model.mxl.json"
    save(applied, path)
    loaded = load(path)
    assert isinstance(loaded, KineticModelBuilder)
    assert loaded.get_initial_conditions() == pytest.approx(
        applied.get_initial_conditions()
    )
    assert isinstance(loaded.get_raw_variables()["A"].initial_value, InitialAssignment)
    loaded.update_parameter("k1", 4.0)
    applied.update_parameter("k1", 4.0)
    assert loaded.get_initial_conditions() == pytest.approx(
        applied.get_initial_conditions()
    )


def test_applied_model_fits() -> None:
    model = _moiety()
    applied = analytical_steady_state(model, zero=["stim"]).apply(model)
    data = (
        Simulator(applied)
        .simulate_time_course(np.linspace(0, 5, 21))
        .get_result()
        .unwrap_or_err()
        .get_variables()
    )
    res = fit.time_course(
        applied,
        p0={"k1": 1.0, "k3": 1.0},
        data=data,
        minimizer=fit.LocalScipyMinimizer(method="L-BFGS-B"),
    ).unwrap_or_err()
    assert res.best_pars["k1"] == pytest.approx(2.0, rel=1e-3)
    assert res.best_pars["k3"] == pytest.approx(1.5, rel=1e-3)


###############################################################################
# Refusals
###############################################################################


def test_refuses_surrogates() -> None:
    with pytest.raises(ValueError, match="Surrogates"):
        analytical_steady_state(m_1v_1p_0d_0r_1qss())


def test_refuses_hidden_states() -> None:
    model = _chain().add_hidden_states(
        "aug", n_hidden=2, layers=(3,), targets=["v1"], mechanism="relative"
    )
    with pytest.raises(ValueError, match="Hidden states"):
        analytical_steady_state(model)


def test_refuses_time() -> None:
    model = _chain()
    model.update_reaction("v0", fn=fns.mul, args=["kin", "time"])
    with pytest.raises(ValueError, match="reads time"):
        analytical_steady_state(model)


@pytest.mark.filterwarnings("ignore:The closed form is not positive")
def test_refuses_data_not_zeroed() -> None:
    model = _chain().add_data("light", pd.Series([1.0, 2.0]))
    model.update_reaction("v0", fn=fns.add, args=["kin", "light"])
    with pytest.raises(ValueError, match="list them in `zero`"):
        analytical_steady_state(model)
    res = analytical_steady_state(model, zero=["light"])
    assert res.zero == ("light",)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"zero": ["nope"]}, "Unknown names in zero"),
        ({"exclude": ["nope"]}, "Unknown names in exclude"),
        ({"solve_for": ["nope"]}, "Unknown names in solve_for"),
        ({"solve_for": "parameters"}, "solve_for must be"),
        ({"solve_for": ["kin"], "exclude": ["kin"]}, "zero` / `exclude"),
        ({"conserved": {"tot": ["nope"]}}, "Unknown names in conserved"),
    ],
)
def test_refuses_unknown_names(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        analytical_steady_state(_chain(), **kwargs)


def test_refuses_initial_assignment_parameter() -> None:
    model = _chain().add_parameter("k3", InitialAssignment(fn=fns.twice, args=["k1"]))
    with pytest.raises(ValueError, match="initial assignments"):
        analytical_steady_state(model, solve_for=["k3"])


@pytest.mark.filterwarnings("ignore:The closed form is not positive")
def test_apply_refuses_missing_names() -> None:
    res = analytical_steady_state(_chain(), solve_for="states")
    other = KineticModelBuilder().add_variables({"S1": 1.0, "S2": 1.0})
    with pytest.raises(ValueError, match="lacks"):
        res.apply(other)


###############################################################################
# Review follow-ups
###############################################################################


def _stimulated_exchange() -> KineticModelBuilder:
    """A <-> B plus an inflow into A, which `zero` switches off."""
    return (
        KineticModelBuilder()
        .add_parameters({"kf": 1.0, "kr": 2.0, "stim": 0.5})
        .add_variables({"A": 1.0, "B": 2.0})
        .add_reaction("vin", fns.constant, args=["stim"], stoichiometry={"A": 1})
        .add_reaction(
            "v",
            fns.mass_action_1s_1p,
            args=["A", "B", "kf", "kr"],
            stoichiometry={"A": -1, "B": 1},
        )
    )


def test_zero_switches_off_reactions_for_conservation_laws() -> None:
    model = _stimulated_exchange()
    res = analytical_steady_state(model, zero=["stim"], solve_for="states")
    assert res.conserved == {"B_tot": {"A": 1, "B": 1}}
    user = analytical_steady_state(
        model, zero=["stim"], conserved={"T": ["A", "B"]}, solve_for="states"
    )
    assert user.conserved == {"T": {"A": 1, "B": 1}}
    rhs = _rhs_at_start(res.apply(model))
    assert rhs.to_numpy() == pytest.approx([0.5, 0.0], abs=1e-12)


def test_refuses_parameter_assignment_reading_solved_state() -> None:
    model = _chain().add_parameter("k3", InitialAssignment(fn=fns.twice, args=["S1"]))
    model.update_reaction("v0", fn=fns.mul, args=["kin", "k3"])
    with pytest.raises(ValueError, match="circular"):
        analytical_steady_state(model, solve_for="states")


def test_refuses_assignment_reading_solved_parameter() -> None:
    model = _chain()
    model.update_variable("S1", InitialAssignment(fn=fns.twice, args=["kin"]))
    with pytest.raises(ValueError, match="circular"):
        analytical_steady_state(model, solve_for=["kin", "vmax"])
    model = _chain().add_parameter("k3", InitialAssignment(fn=fns.twice, args=["vmax"]))
    with pytest.raises(ValueError, match="circular"):
        analytical_steady_state(model, solve_for=["kin", "vmax"])


def test_states_error_is_public_value_error() -> None:
    model = _chain().update_parameters({"vmax": 1.0})
    with pytest.raises(ValueError, match="exact and positive") as info:
        analytical_steady_state(model, solve_for="states")
    assert type(info.value) is ValueError


def test_branch_with_parameters_refused() -> None:
    with pytest.raises(ValueError, match="branch"):
        analytical_steady_state(_chain(), solve_for=["kin", "vmax"], branch=0)


def test_auto_timeout_after_both_stages() -> None:
    start = time.perf_counter()
    with pytest.raises(TimeoutError, match="linsolve"):
        analytical_steady_state(_moiety(), zero=["stim"], timeout=0.01)
    assert time.perf_counter() - start < 5
