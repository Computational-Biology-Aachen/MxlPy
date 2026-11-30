# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pytest
import sympy

from mxlpy import KineticModelBuilder, fns
from mxlpy.surrogates import qss
from mxlpy.symbolic import SymbolicModel, to_symbolic_model
from tests.models import m_2v_2p_2d_2r, m_derived_stoichiometry


def test_to_symbolic_model() -> None:
    model = m_2v_2p_2d_2r()
    sym = to_symbolic_model(model)

    assert set(sym.variables) == set(model.get_variable_names())
    assert set(sym.parameters) == set(model.get_parameter_names())
    assert len(sym.eqs) == len(sym.variables)

    # Every diff eq must be fully expanded: only variable/parameter symbols
    # may remain, no leftover derived/reaction/rate names.
    allowed = set(sym.variables.values()) | set(sym.parameters.values())
    for eq in sym.eqs:
        assert eq.free_symbols <= allowed


def test_symbolicmodel_jacobian() -> None:
    jac = to_symbolic_model(m_2v_2p_2d_2r()).jacobian()
    assert jac.shape == (2, 2)


def qss_flux(v1: float, k1: float) -> tuple[float]:
    return (k1 * v1,)


def test_to_symbolic_model_qss_surrogate_feeding_stoichiometry() -> None:
    """A QSS surrogate output used as a stoichiometry factor used to crash
    `to_symbolic_model` with a `KeyError`, since surrogate outputs were never
    added to the internal reaction-expression map.
    """
    model = (
        KineticModelBuilder()
        .add_variable("v1", 1.0)
        .add_parameter("k1", 0.1)
        .add_surrogate(
            "srg1",
            qss.Surrogate(
                model=qss_flux,
                args=["v1", "k1"],
                outputs=["v1_efflux"],
                stoichiometries={"v1_efflux": {"v1": -1.0}},
            ),
        )
    )

    sym = to_symbolic_model(model)
    assert len(sym.eqs) == 1

    v1, k1 = sympy.symbols("v1 k1")
    assert sympy.simplify(sym.eqs[0] - (-k1 * v1)) == 0
    # Fully expanded: no leftover surrogate/rate symbol.
    assert sym.eqs[0].free_symbols <= {v1, k1}

    jac = sym.jacobian()
    assert jac.shape == (1, 1)
    assert sympy.simplify(jac[0, 0] - (-k1)) == 0


def test_to_symbolic_model_dynamic_stoichiometry() -> None:
    """Dynamic (`Derived`) stoichiometry used to be built via a malformed
    `fn_to_sympy_expr` call (missing keyword args, `list * Expr`), a path
    never exercised by any test.
    """
    sym = to_symbolic_model(m_derived_stoichiometry())
    assert len(sym.eqs) == 1
    assert sympy.simplify(sym.eqs[0] - 1) == 0


def _deep_block(n_layers: int) -> KineticModelBuilder:
    """S -> P -> with a hidden-state block of `n_layers` hidden layers on S."""
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 1.0, "k2": 0.5})
        .add_variables({"S": 1.0, "P": 0.5})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k1"], stoichiometry={"S": -1, "P": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["P", "k2"], stoichiometry={"P": -1}
        )
        .add_hidden_states(
            "aug",
            n_hidden=2,
            layers=(4,) * n_layers,
            targets=["S"],
            mechanism="additive",
            init_scale=0.5,
        )
    )


def _numeric(sym: SymbolicModel, jac: sympy.Matrix, x: dict[str, float]) -> np.ndarray:
    """Evaluate `jac` with the intermediates evaluated one after another."""
    values: dict[sympy.Basic, sympy.Basic] = {
        sym.variables[k]: sympy.Float(v) for k, v in x.items()
    }
    values |= {
        sym.parameters[k]: sympy.Float(v) for k, v in sym.parameter_values.items()
    }
    for name, expr in sym.intermediates.items():
        values[sympy.Symbol(name)] = sympy.Float(float(expr.xreplace(values)))  # type: ignore[arg-type]
    return np.array(jac.xreplace(values).evalf().tolist(), dtype=float)


def test_to_symbolic_model_lazy_keeps_intermediates() -> None:
    model = m_2v_2p_2d_2r()
    lazy = to_symbolic_model(model, expand=False)
    expanded = to_symbolic_model(model)

    assert lazy.intermediates
    assert not expanded.intermediates
    assert list(lazy.variables) == model.get_variable_names()
    for a, b in zip(lazy.expanded().eqs, expanded.eqs, strict=True):
        assert sympy.simplify(a - b) == 0


@pytest.mark.parametrize("n_layers", [1, 2, 3])
def test_lazy_jacobian_matches_expanded_for_deep_blocks(n_layers: int) -> None:
    model = _deep_block(n_layers)
    lazy = to_symbolic_model(model, expand=False)
    expanded = to_symbolic_model(model)
    x = {k: 0.3 + 0.2 * i for i, k in enumerate(lazy.variables)}

    np.testing.assert_allclose(
        _numeric(lazy, lazy.jacobian(), x),
        _numeric(expanded, expanded.jacobian(), x),
        rtol=1e-12,
    )

    # d eqs / d parameters, e.g. for sensitivities
    pars = list(lazy.parameters.values())
    np.testing.assert_allclose(
        _numeric(lazy, lazy.jacobian(pars), x),
        _numeric(expanded, expanded.jacobian(pars), x),
        rtol=1e-12,
        atol=1e-14,
    )


def test_lazy_form_grows_linearly_with_block_depth() -> None:
    def ops(n_layers: int, *, expand: bool) -> int:
        sym = to_symbolic_model(_deep_block(n_layers), expand=expand)
        return sum(sympy.count_ops(e) for e in [*sym.eqs, *sym.intermediates.values()])

    lazy = [ops(n, expand=False) for n in (1, 2, 3)]
    expanded = [ops(n, expand=True) for n in (1, 2, 3)]
    # each layer of width 4 adds the same number of operations
    assert lazy[2] - lazy[1] == lazy[1] - lazy[0]
    assert expanded[2] - expanded[1] > 2 * (expanded[1] - expanded[0])


def test_jacobian_rejects_intermediates() -> None:
    lazy = to_symbolic_model(m_2v_2p_2d_2r(), expand=False)
    name = next(iter(lazy.intermediates))
    with pytest.raises(ValueError, match="intermediates"):
        lazy.jacobian([sympy.Symbol(name)])


def _hill(s: float, k: float, n: float) -> float:
    return k * s**n


@pytest.mark.parametrize("expand", [True, False])
def test_jacobian_of_powers_is_zero_safe(*, expand: bool) -> None:
    model = (
        KineticModelBuilder()
        .add_variable("S", 0.0)
        .add_parameters({"k": 2.0, "n": 1.5})
        .add_reaction("v", _hill, args=["S", "k", "n"], stoichiometry={"S": -1})
    )
    sym = to_symbolic_model(model, expand=expand)
    s, k, n = sympy.symbols("S k n")
    jac = sym.substitute_intermediates(sym.jacobian([s, k, n]))

    def at(value: float) -> list[float]:
        values = {s: value, k: 2, n: sympy.Rational(3, 2)}
        return [float(sympy.simplify(i.xreplace(values))) for i in jac]

    assert at(0.0) == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(at(1.0), [-3.0, -1.0, 0.0], rtol=1e-12)
