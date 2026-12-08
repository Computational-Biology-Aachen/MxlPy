# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Tests for mxlpy.structural (elementary flux modes, conservation laws)."""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest
import sympy

from mxlpy import KineticModelBuilder, fns, structural
from mxlpy.dsl import from_dsl
from mxlpy.structural import _efms
from mxlpy.symbolic import analytical_steady_state
from mxlpy.types import Derived

###############################################################################
# Helpers
###############################################################################


def _model(
    reactions: dict[str, dict[str, float]],
    variables: list[str] | None = None,
) -> KineticModelBuilder:
    """Constant-rate model (rate 1) with the given stoichiometries."""
    names = variables or sorted({k for s in reactions.values() for k in s})
    model = (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variables(dict.fromkeys(names, 1.0))
    )
    for name, stoich in reactions.items():
        model.add_reaction(name, fns.constant, args=["k"], stoichiometry=stoich)
    return model


def _vectors(efms: structural.EFMResult) -> set[tuple[int, ...]]:
    return set(efms.modes.astype(int).itertuples(index=False, name=None))


def _named(efms: structural.EFMResult, order: list[str]) -> set[tuple[int, ...]]:
    return set(efms.modes[order].astype(int).itertuples(index=False, name=None))


def _primitive(vec: list[sympy.Rational]) -> list[int]:
    lcm = sympy.ilcm(1, *(int(sympy.denom(x)) for x in vec))
    ints = [int(x * lcm) for x in vec]
    gcd = math.gcd(*ints)
    return [x // gcd for x in ints]


def _oracle(n: list[list[int]], rev: list[bool]) -> set[tuple[int, ...]]:
    """EFMs from the definition, independent of the double description.

    A support S carries an EFM iff ker N[:, S] is one-dimensional, its
    vector is non-zero on all of S, and one orientation is non-negative on
    the irreversible columns (both if S is all reversible; the one with the
    first non-zero entry positive is reported then).
    """
    ncol = len(rev)
    mat = sympy.Matrix(n) if n else sympy.zeros(0, ncol)
    out: set[tuple[int, ...]] = set()
    for size in range(1, ncol + 1):
        for support in itertools.combinations(range(ncol), size):
            kernel = mat.extract(list(range(mat.rows)), list(support)).nullspace()
            if len(kernel) != 1 or any(x == 0 for x in kernel[0]):
                continue
            sub = _primitive(list(kernel[0]))
            feasible = [
                o
                for o in (sub, [-x for x in sub])
                if all(x > 0 for j, x in zip(support, o, strict=True) if not rev[j])
            ]
            if not feasible:
                continue
            vec = [0] * ncol
            for j, x in zip(support, feasible[0], strict=True):
                vec[j] = x
            if all(rev[j] for j in support) and vec[support[0]] < 0:
                vec = [-x for x in vec]
            out.add(tuple(vec))
    return out


def _random_network(rng: np.random.Generator) -> tuple[list[list[int]], list[bool]]:
    m, ncol = int(rng.integers(1, 5)), int(rng.integers(1, 9))
    values = [-2, -1, -1, 0, 0, 0, 1, 1, 2]
    cols = [[int(rng.choice(values)) for _ in range(m)] for _ in range(ncol)]
    if ncol >= 2 and rng.random() < 0.3:
        cols[1] = [-x for x in cols[0]]  # opposite pair (DSL r_fwd / r_rev)
    if rng.random() < 0.2:
        cols[-1] = [0] * m  # touches only external rows
    rev = [rng.random() < 0.4 for _ in range(ncol)]
    return [[c[i] for c in cols] for i in range(m)], rev


def _assert_properties(
    n: list[list[int]], rev: list[bool], modes: list[list[int]]
) -> None:
    assert len({tuple(v) for v in modes}) == len(modes)
    for v in modes:
        assert all(sum(a * b for a, b in zip(row, v, strict=True)) == 0 for row in n)
        assert all(x >= 0 for x, r in zip(v, rev, strict=True) if not r)
        assert math.gcd(*v) == 1


###############################################################################
# Enumeration against the oracle
###############################################################################


@pytest.mark.parametrize("seed", range(80))
def test_random_networks_match_oracle(seed: int) -> None:
    n, rev = _random_network(np.random.default_rng(seed))
    modes = _efms(n, rev, max_modes=10**6, deadline=None)
    _assert_properties(n, rev, modes)
    assert {tuple(v) for v in modes} == _oracle(n, rev)


def test_all_zero_columns_are_trivial_modes() -> None:
    n = [[1, -1, 0, 0]]
    modes = _efms(n, [False, False, False, True], max_modes=100, deadline=None)
    assert {tuple(v) for v in modes} == {(1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)}


###############################################################################
# Published networks (counts from the papers)
###############################################################################


def test_klamt_2017_three_efms() -> None:
    # Klamt et al. 2017 PLoS Comput Biol 13:e1005409, Fig 1: N = (1, -1, -1),
    # Irr = {1, 3}; e1 = (1,1,0), e2 = (0,-1,1), e3 = (1,0,1)
    model = _model({"R1": {"A": 1}, "R2": {"A": -1}, "R3": {"A": -1}})
    efms = structural.elementary_flux_modes(model, reversible=["R2"])
    assert _named(efms, ["R1", "R2", "R3"]) == {(1, 1, 0), (0, -1, 1), (1, 0, 1)}


def test_gagneur_klamt_2004_five_efms() -> None:
    # Gagneur & Klamt 2004 BMC Bioinf 5:175, Eq. 16, R5 reversible: 5 EMs
    model = _model(
        {
            "R1": {"A": 1},
            "R2": {"A": -1, "B": 1},
            "R3": {"A": -1, "C": 1},
            "R4": {"B": -1},
            "R5": {"B": -1, "C": 1},
            "R6": {"B": -1, "C": -1, "D": 1},
            "R7": {"D": -1},
        }
    )
    efms = structural.elementary_flux_modes(model, reversible=["R5"])
    assert len(efms) == 5
    assert _named(efms, [f"R{i}" for i in range(1, 8)]) == {
        (2, 2, 0, 0, 1, 1, 1),
        (2, 1, 1, 0, 0, 1, 1),
        (1, 1, 0, 1, 0, 0, 0),
        (2, 0, 2, 0, -1, 1, 1),
        (1, 0, 1, 1, -1, 0, 0),
    }


def test_trinh_2009_eight_efms() -> None:
    # Trinh, Wlaschin & Srienc 2009 Appl Microbiol Biotechnol 81:813, Fig 1:
    # 8 EMs, r6r and r8r reversible, external metabolites left out
    model = _model(
        {
            "r1": {"A": 1},
            "r2": {"A": -1, "C": 1},
            "r3": {"C": -1, "P": 1, "D": 1},
            "r4": {"P": -1},
            "r5": {"A": -1, "B": 1},
            "r6r": {"B": -1, "C": 1},
            "r7": {"B": -1, "P": 2},
            "r8r": {"B": -1},
            "r9": {"D": -1},
        }
    )
    efms = structural.elementary_flux_modes(model, reversible=["r6r", "r8r"])
    order = ["r1", "r2", "r3", "r4", "r5", "r6r", "r7", "r8r", "r9"]
    assert len(efms) == 8
    assert _named(efms, order) == {
        (1, 1, 0, 0, 0, -1, 0, 1, 0),
        (0, 0, 1, 1, 0, 1, 0, -1, 1),
        (1, 0, 0, 0, 1, 0, 0, 1, 0),
        (1, 1, 1, 1, 0, 0, 0, 0, 1),
        (0, 0, 0, 2, 0, 0, 1, -1, 0),
        (1, 0, 0, 2, 1, 0, 1, 0, 0),
        (1, 1, 0, 2, 0, -1, 1, 0, 0),
        (1, 0, 1, 1, 1, 1, 0, 0, 1),
    }
    assert efms.max_yield("r4", "r1") == 2.0


###############################################################################
# Model-level options
###############################################################################


def _branch() -> KineticModelBuilder:
    return _model(
        {
            "vin": {"A": 1},
            "v1": {"A": -1, "B": 1},
            "v2": {"A": -1, "C": 1},
            "v3": {"B": -1, "C": 1},
            "vout": {"C": -1},
        }
    )


def test_result_sequence_and_order() -> None:
    efms = structural.elementary_flux_modes(_branch())
    assert len(efms) == 2
    assert list(efms.modes.columns) == ["vin", "v1", "v2", "v3", "vout"]
    # sorted by support size first
    assert efms[0].to_dict() == {"vin": 1, "v1": 0, "v2": 1, "v3": 0, "vout": 1}
    assert efms[-1].to_dict()["v3"] == 1
    sliced = efms[1:]
    assert isinstance(sliced, structural.EFMResult)
    assert list(sliced.modes.index) == [0]
    assert [s["v1"] for s in efms] == [0, 1]
    frame = efms.to_frame()
    frame.iloc[0, 0] = 5
    assert efms.modes.iloc[0, 0] == 1
    with pytest.raises(IndexError):
        efms[2]


def test_involving() -> None:
    efms = structural.elementary_flux_modes(_branch())
    sub = efms.involving("v1", "v3")
    assert len(sub) == 1
    assert list(sub.modes.index) == [0]
    assert len(efms.involving("vin")) == 2
    with pytest.raises(ValueError, match="nope"):
        efms.involving("nope")


def test_exclude() -> None:
    efms = structural.elementary_flux_modes(_branch(), exclude=["v2"])
    assert _vectors(efms) == {(1, 1, 0, 1, 1)}
    with pytest.raises(ValueError, match="No elementary flux mode"):
        efms.max_yield("vout", "v2")


def test_dsl_two_cycles() -> None:
    model = from_dsl(
        KineticModelBuilder(),
        """
        k1, --> A
        (k2, k3), A <--> B
        k4, B -->
        """,
        variables={"A": 1.0, "B": 1.0},
        parameters={"k1": 1.0, "k2": 1.0, "k3": 1.0, "k4": 1.0},
    )
    efms = structural.elementary_flux_modes(model)
    assert len(efms) == 2
    assert len(efms.involving("r2_fwd", "r2_rev")) == 1
    pruned = structural.elementary_flux_modes(model, two_cycles=False)
    assert len(pruned) == 1
    assert len(pruned.involving("r2_rev")) == 0


def test_two_cycles_compare_full_columns() -> None:
    # uptake and conversion are opposite on the balanced rows only: a
    # pathway, not a futile cycle
    model = _model({"vin": {"S": 1}, "conv": {"S": -1, "P": 1}})
    efms = structural.elementary_flux_modes(model, external=["P"], two_cycles=False)
    assert _vectors(efms) == {(1, 1)}


def test_reversible_reaction_split_cycle_removed() -> None:
    # a single reversible reaction never forms a 2-cycle with itself
    efms = structural.elementary_flux_modes(
        _model({"v": {"A": -1, "B": 1}}), reversible=["v"]
    )
    assert len(efms) == 0


def test_external_product_pool() -> None:
    model = _model({"vin": {"S": 1}, "conv": {"S": -1, "P": 2}})
    assert len(structural.elementary_flux_modes(model)) == 0
    efms = structural.elementary_flux_modes(model, external=["P"])
    assert _vectors(efms) == {(1, 1)}
    assert efms.max_yield("conv", "vin") == 1.0


def test_reversible_flags_and_sign() -> None:
    # S uptake, S <-> P and P uptake all reversible; the column order puts
    # p_in first, whose flux is negative on the S -> P route
    model = _model(
        {"p_in": {"P": 1}, "conv": {"S": -1, "P": 1}, "s_in": {"S": 1}},
        variables=["P", "S"],
    )
    efms = structural.elementary_flux_modes(model, reversible=["p_in", "conv", "s_in"])
    assert list(efms.modes.columns) == ["p_in", "conv", "s_in"]
    assert _vectors(efms) == {(1, -1, -1)}
    assert efms.reversible.tolist() == [True]
    # only -v consumes s_in
    assert efms.max_yield("conv", "s_in") == 1.0
    # v consumes p_in but also s_in: no S produced
    assert efms.max_yield("s_in", "p_in") == 0.0


def test_max_yield_values() -> None:
    model = _model({"vin": {"A": 1}, "conv": {"A": -1, "B": 2}, "vout": {"B": -1}})
    efms = structural.elementary_flux_modes(model)
    assert efms.max_yield("vout", "vin") == 2.0
    assert efms.max_yield("vin", "vout") == 0.5
    assert structural.elementary_flux_modes(_branch()).max_yield("v3", "vin") == 1.0
    assert structural.elementary_flux_modes(_branch()).max_yield("v1", "v2") == 0.0
    with pytest.raises(ValueError, match="Unknown"):
        efms.max_yield("nope", "vin")


def test_max_yield_zero_when_substrate_only_consumes_product() -> None:
    model = _model({"vin": {"A": 1}, "conv": {"A": -1, "B": -1}, "vp": {"B": 1}})
    efms = structural.elementary_flux_modes(model, reversible=["vp"])
    assert _vectors(efms) == {(1, 1, 1)}
    flipped = structural.elementary_flux_modes(
        _model({"vin": {"A": 1}, "conv": {"A": -1, "B": -1}, "vp": {"B": -1}}),
        reversible=["vp"],
    )
    assert _vectors(flipped) == {(1, 1, -1)}
    assert flipped.max_yield("vp", "vin") == 0.0


def test_parameter_entries_and_empty_reactions() -> None:
    # a stoichiometry entry on a parameter is ignored like an external row;
    # a reaction without stoichiometry is an all-zero column
    model = _model({"vin": {"A": 1}, "vout": {"A": -1}}).add_parameter("P", 1.0)
    model.update_reaction("vout", stoichiometry={"A": -1, "P": 1})
    model.add_reaction("dummy", fns.constant, args=["k"], stoichiometry={})
    efms = structural.elementary_flux_modes(model, reversible=["dummy"])
    assert list(efms.modes.columns) == ["vin", "vout", "dummy"]
    assert _vectors(efms) == {(1, 1, 0), (0, 0, 1)}
    assert efms.involving("dummy").reversible.tolist() == [True]


def test_fractional_coefficients() -> None:
    model = _model(
        {"vin": {"A": 0.5}, "conv": {"A": -1 / 3, "B": 1}, "vout": {"B": -1}}
    )
    efms = structural.elementary_flux_modes(model)
    assert _vectors(efms) == {(2, 3, 3)}


###############################################################################
# Refusals and limits
###############################################################################


def test_unknown_names() -> None:
    with pytest.raises(ValueError, match="Unknown names in `reversible`"):
        structural.elementary_flux_modes(_branch(), reversible=["x"])
    with pytest.raises(ValueError, match="Unknown names in `exclude`"):
        structural.elementary_flux_modes(_branch(), exclude=["x"])
    with pytest.raises(ValueError, match="Unknown names in `external`"):
        structural.elementary_flux_modes(_branch(), external=["x"])
    with pytest.raises(ValueError, match="Unknown names"):
        structural.conservation_laws(_branch(), external=["x"])


def test_dynamic_stoichiometry_refused() -> None:
    model = _model({"vin": {"A": 1}}).add_reaction(
        "v",
        fns.constant,
        args=["k"],
        stoichiometry={"A": Derived(fn=fns.twice, args=["A"])},
    )
    with pytest.raises(ValueError, match=r"\['v'\] depend on variables"):
        structural.elementary_flux_modes(model)
    with pytest.raises(ValueError, match="depend on variables"):
        structural.conservation_laws(model)


def test_parameter_stoichiometry_accepted() -> None:
    model = _model({"vin": {"A": 1}, "vout": {"A": -1}})
    model.add_parameter("n", 2.0).update_reaction(
        "vin", stoichiometry={"A": Derived(fn=fns.constant, args=["n"])}
    )
    assert _vectors(structural.elementary_flux_modes(model)) == {(1, 2)}


def test_variable_terms_refused() -> None:
    model = _branch().add_term(
        "t", fns.constant, args=["k"], target="A", mechanism="relative"
    )
    with pytest.raises(ValueError, match="variable terms"):
        structural.elementary_flux_modes(model)


def test_hidden_states_refused() -> None:
    model = _model({"v1": {"A": -1, "B": 1}, "v2": {"A": 1, "B": -1}})
    model.add_hidden_states("aug", n_hidden=2, targets=["v1"], mechanism="additive")
    with pytest.raises(ValueError, match="variable terms"):
        structural.elementary_flux_modes(model)
    with pytest.raises(ValueError, match="variable terms"):
        structural.conservation_laws(model)


@pytest.mark.parametrize("bad", [1e-15, math.inf])
def test_non_rational_coefficient_refused(bad: float) -> None:
    model = _model({"vin": {"A": 1}, "vout": {"A": bad}})
    with pytest.raises(ValueError, match="ratio of integers"):
        structural.elementary_flux_modes(model)


def test_negative_flux_warning() -> None:
    model = _branch().add_parameter("kneg", -1.0)
    model.update_reaction("v3", args=["kneg"])
    with pytest.warns(UserWarning, match=r"\['v3'\] are negative"):
        structural.elementary_flux_modes(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structural.elementary_flux_modes(model, reversible=["v3"])
        structural.elementary_flux_modes(model, exclude=["v3"])


def test_max_modes() -> None:
    with pytest.raises(ValueError, match="max_modes=1"):
        structural.elementary_flux_modes(_branch(), max_modes=1)


def test_timeout() -> None:
    with pytest.raises(TimeoutError, match="timeout"):
        structural.elementary_flux_modes(_branch(), timeout=0.0)


def test_float_exactness_guard() -> None:
    model = _model(
        {"vin": {"A": 1}, "conv": {"A": -(2.0**54), "B": 1}, "vout": {"B": -1}}
    )
    with pytest.raises(ValueError, match="2\\*\\*53"):
        structural.elementary_flux_modes(model)


###############################################################################
# Conservation laws
###############################################################################


def _two_moieties() -> KineticModelBuilder:
    return _model(
        {
            "v1": {"A": -1, "B": 1},
            "v2": {"B": -1, "A": 1},
            "v3": {"C": -1, "D": 1},
        },
        variables=["A", "B", "C", "D"],
    )


def test_conservation_laws_match_analytical_steady_state() -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"k1": 1.0, "k2": 2.0, "k3": 1.0, "k4": 3.0})
        .add_variables({"A": 1.0, "B": 2.0, "C": 1.0, "D": 1.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["A", "k1"], stoichiometry={"A": -1, "B": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["B", "k2"], stoichiometry={"B": -1, "A": 1}
        )
        .add_reaction(
            "v3", fns.mass_action_1s, args=["C", "k3"], stoichiometry={"C": -1, "D": 1}
        )
        .add_reaction(
            "v4", fns.mass_action_1s, args=["D", "k4"], stoichiometry={"D": -1, "C": 1}
        )
    )
    laws = structural.conservation_laws(model)
    res = analytical_steady_state(model)
    assert {
        f"{k}_tot": {v: int(c) for v, c in row.items() if c}
        for k, row in laws.iterrows()
    } == res.conserved


def test_conservation_laws_integer_and_untouched() -> None:
    model = _model({"v": {"A": -2, "B": 1}}, variables=["A", "B", "X"])
    laws = structural.conservation_laws(model)
    assert laws.to_dict("index") == {
        "B": {"A": 1, "B": 2, "X": 0},
        "X": {"A": 0, "B": 0, "X": 1},
    }
    assert laws.dtypes.eq("int64").all()


def test_conservation_laws_external() -> None:
    laws = structural.conservation_laws(_two_moieties(), external=["D"])
    assert laws.to_dict("index") == {"B": {"A": 1, "B": 1, "C": 0}}


def test_conservation_laws_none() -> None:
    laws = structural.conservation_laws(_branch())
    assert laws.shape == (0, 3)
