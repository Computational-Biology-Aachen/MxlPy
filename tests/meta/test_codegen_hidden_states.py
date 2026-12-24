# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""MxlPy and LaTeX code generation of terms and hidden-state blocks (#250)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

import mxlpy
from mxlpy import KineticModelBuilder, NNActivation, OdeModelBuilder, Simulator, fns
from mxlpy.integrators import FallbackIntegrator
from mxlpy.meta import (
    generate_latex_diff,
    generate_latex_document,
    generate_model_code_latex,
    generate_mxlpy_code,
)
from mxlpy.meta.codegen_latex import (
    generate_latex_code,
    get_model_tex_diff,
    to_tex_export,
)
from mxlpy.types import InitialAssignment

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

T = np.linspace(0, 4, 9)


def exp_mechanism(base: float, term: float) -> float:
    return base * math.exp(term)


def _model() -> KineticModelBuilder:
    """S -> P ->."""
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 1.0, "k2": 0.5, "kd": 0.1, "sc": 0.4})
        .add_variables({"S": 1.0, "P": 0.5})
        .add_reaction(
            "v1",
            fns.mass_action_1s,
            args=["S", "k1"],
            stoichiometry={"S": -1, "P": 1},
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["P", "k2"], stoichiometry={"P": -1}
        )
    )


def _block(
    layers: tuple[int, ...],
    mechanism: object,
    targets: list[str],
    *,
    n_hidden: int = 2,
) -> KineticModelBuilder:
    return _model().add_hidden_states(
        "aug",
        n_hidden=n_hidden,
        layers=layers,
        targets=targets,
        mechanism=mechanism,  # type: ignore[arg-type]
        activation="softplus",
        input_scales={"S": 2.0},
        init_scale=0.5,
        seed=3,
    )


def _round_trip(model: KineticModelBuilder) -> KineticModelBuilder:
    ns: dict = {"math": math}  # imports of user functions aren't generated
    exec(generate_mxlpy_code(model), ns)  # noqa: S102
    return ns["create_model"]()


def _assert_same(model: KineticModelBuilder, copy: KineticModelBuilder) -> None:
    assert copy.get_variable_names() == model.get_variable_names()
    assert copy.get_parameter_values() == model.get_parameter_values()
    assert copy.get_weight_values() == model.get_weight_values()
    assert copy.get_term_names() == model.get_term_names()
    for name, block in model.get_raw_hidden_states().items():
        other = copy.get_raw_hidden_states()[name]
        assert other.summary(name).h0.keys() == block.summary(name).h0.keys()
        for field in ("n_hidden", "layers", "inputs", "targets", "scale", "seed"):
            assert getattr(other, field) == getattr(block, field), field
        assert other.mechanism.name == block.mechanism.name
        assert other.h0_assignments.keys() == block.h0_assignments.keys()
        for field in ("input_scales", "output_scales", "readout", "h0"):
            np.testing.assert_array_equal(getattr(other, field), getattr(block, field))
    # One integrator for both, as `Auto` can't compile the generated functions
    python = FallbackIntegrator
    a = Simulator(model, integrator=python).simulate_time_course(T).get_result()
    b = Simulator(copy, integrator=python).simulate_time_course(T).get_result()
    a, b = a.unwrap_or_err(), b.unwrap_or_err()
    expected = a.variables.to_numpy()
    # max absolute error of each variable relative to its largest magnitude
    rel = np.max(np.abs(b.variables.to_numpy() - expected), axis=0) / np.max(
        np.abs(expected), axis=0
    )
    assert np.all(rel < 1e-10)


###############################################################################
# MxlPy code
###############################################################################


@pytest.mark.parametrize("layers", [(), (3,), (3, 2)])
@pytest.mark.parametrize("mechanism", ["additive", "relative"])
@pytest.mark.parametrize("targets", [["S"], ["v2"], ["S", "v2"]])
def test_mxlpy_code_round_trips_blocks(
    layers: tuple[int, ...], mechanism: str, targets: list[str]
) -> None:
    model = _block(layers, mechanism, targets)
    _assert_same(model, _round_trip(model))


def test_mxlpy_code_round_trips_block_details() -> None:
    model = (
        _model()
        .add_term(
            "t_add",
            fns.mass_action_1s,
            args=["S", "kd"],
            target="S",
            mechanism="additive",
        )
        .add_hidden_states(
            "aug",
            n_hidden=2,
            layers=(3,),
            targets=["S", "v2"],
            mechanism=exp_mechanism,
            scale="sc",
            init_scale=0.5,
        )
        .update_hidden_states("aug", output_scales={"v2": 3.0}, h0=[0.1, -0.2])
        .update_variable("aug_h1", InitialAssignment(fn=fns.twice, args=["kd"]))
    )
    copy = _round_trip(model)
    _assert_same(model, copy)
    block = copy.get_raw_hidden_states()["aug"]
    assert block.scale == "sc"
    assert list(block.output_scales) == [1.0, 3.0]
    assert block.h0_assignments[1].args == ["kd"]
    # user terms come first, so the block keeps acting on the corrected value
    assert copy.get_term_names()[0] == "t_add"


def test_mxlpy_code_round_trips_block_without_hidden_states() -> None:
    model = _block((4,), "relative", ["S", "v2"], n_hidden=0)
    source = generate_mxlpy_code(model)
    assert "n_hidden=0" in source
    assert "readout" not in source
    _assert_same(model, _round_trip(model))


def test_mxlpy_code_round_trips_linear_hidden_layers() -> None:
    # as read from mxlweb nn_blocks: hidden layers without activation
    model = _model().add_hidden_states(
        "aug",
        n_hidden=1,
        layers=(4,),
        targets=["S"],
        mechanism="additive",
        activation=None,
        init_scale=0.5,
    )
    source = generate_mxlpy_code(model)
    assert "activation=None" in source
    copy = _round_trip(model)
    assert copy.get_raw_hidden_states()["aug"].layers[0].activation is None
    _assert_same(model, copy)


def test_block_rejects_readout_inputs() -> None:
    model = _model().add_readout("r", fns.twice, args=["S"])
    with pytest.raises(ValueError, match="readouts \\['r'\\] can't be inputs"):
        model.add_hidden_states(
            "aug", n_hidden=1, targets=["S"], mechanism="additive", inputs=["S", "r"]
        )
    assert model.get_hidden_state_names() == []


def test_mxlpy_code_readout_after_block() -> None:
    model = _block((3,), "additive", ["S"]).add_readout(
        "r_aug", fns.twice, args=["aug_S"]
    )
    source = generate_mxlpy_code(model)
    assert source.index("add_hidden_states(") < source.index("'r_aug'")
    _assert_same(model, _round_trip(model))


def test_mxlpy_code_round_trips_per_layer_and_output_activations() -> None:
    model = _model().add_hidden_states(
        "aug",
        n_hidden=0,
        layers=(3, 2),
        targets=["S", "P"],
        mechanism="additive",
        activation=["tanh", NNActivation("swish", "x / (1 + exp(-x))")],
        output_activation="softplus",
        init_scale=0.5,
    )
    source = generate_mxlpy_code(model)
    assert "activation=['tanh', NNActivation('swish', " in source
    assert "output_activation='softplus'" in source
    _assert_same(model, _round_trip(model))


def test_mxlpy_code_round_trips_block_from_mxl_json(tmp_path: Path) -> None:
    """Per-layer, custom and output activations loaded from `.mxl.json`."""
    model = _model().add_hidden_states(
        "aug",
        n_hidden=2,
        layers=(3, 2),
        targets=["v1", "v2"],
        mechanism="relative",
        activation=[NNActivation("swish", "x / (1 + exp(-x))"), None],
        output_activation=NNActivation("sigmoid", "1 / (1 + exp(-x))"),
        init_scale=0.5,
    )
    path = tmp_path / "m.mxl.json"
    mxlpy.save(model, path)
    loaded = mxlpy.load(path)
    assert isinstance(loaded, KineticModelBuilder)
    layers = loaded.get_raw_hidden_states()["aug"].layers
    assert [layer.activation for layer in layers] == ["swish", None, "sigmoid"]
    assert layers[0].expression is not None
    assert layers[2].expression is None  # recognised as the named sigmoid
    copy = _round_trip(loaded)
    _assert_same(loaded, copy)
    state = {k: 0.7 + 0.1 * i for i, k in enumerate(loaded.get_variable_names())}
    pd.testing.assert_series_equal(
        copy.get_right_hand_side(state), loaded.get_right_hand_side(state)
    )
    summary = copy.get_raw_hidden_states()["aug"].summary("aug")
    assert summary.activations == ["swish", None, "sigmoid"]
    tex = generate_model_code_latex(loaded).full()
    _assert_balanced(tex)
    assert "Activations & swish, linear, sigmoid" in tex


def test_block_rejects_wrong_number_of_activations() -> None:
    with pytest.raises(ValueError, match="1 activations for 2 hidden layers"):
        _model().add_hidden_states(
            "aug",
            n_hidden=1,
            layers=(3, 2),
            targets=["S"],
            mechanism="additive",
            activation=["tanh"],
        )


###############################################################################
# LaTeX
###############################################################################


def _augmented() -> KineticModelBuilder:
    return (
        _model()
        .add_term(
            "t_add",
            fns.mass_action_1s,
            args=["S", "kd"],
            target="S",
            mechanism="additive",
        )
        .add_term("t_rel", fns.constant, args=["kd"], target="v1", mechanism="relative")
        .add_term(
            "t_exp", fns.constant, args=["kd"], target="P", mechanism=exp_mechanism
        )
        .add_hidden_states(
            "aug",
            n_hidden=2,
            layers=(3,),
            targets=["S", "v2"],
            mechanism="relative",
            input_scales={"S": 2.0},
            scale="sc",
        )
    )


def _assert_balanced(tex: str) -> None:
    depth = 0
    for c in re.sub(r"\\[{}]", "", tex):
        depth += {"{": 1, "}": -1}.get(c, 0)
        assert depth >= 0
    assert depth == 0
    for env in ("align*", "dmath*", "tabular", "longtable"):
        begin, end = rf"\begin{{{env}}}", rf"\end{{{env}}}"
        assert tex.count(begin) == tex.count(end), env


BLOCK_TERM = (
    r"\mathrm{sc} \cdot s^{\mathrm{aug}}_{\mathrm{S}}\, "
    r"\left(W_{\mathrm{aug}}\, h_{\mathrm{aug}}\right)_{\mathrm{S}}"
)
NETWORK = (
    r"\mathrm{NN}_{\mathrm{aug}}\left(u_{\mathrm{aug}} / s^{\mathrm{aug}}_{u},\, "
    r"h_{\mathrm{aug}}\right)"
)


@pytest.mark.parametrize(
    "export",
    [
        lambda m: generate_model_code_latex(m).full(),
        lambda m: "\n".join(generate_model_code_latex(m).as_tables()),
        lambda m: generate_latex_document(generate_model_code_latex(m)),
        lambda m: to_tex_export(m).export_all(),
        generate_latex_code,
    ],
)
def test_latex_is_compact(export: Callable[[KineticModelBuilder], str]) -> None:
    tex = export(_augmented())
    _assert_balanced(tex)
    assert BLOCK_TERM in tex
    assert NETWORK in tex
    assert r"\frac{d h_{\mathrm{aug}}}{dt}" in tex
    # relative: (1 + term), callable: written out
    assert BLOCK_TERM + r" + 1\right)" in tex
    assert "e^{" in tex
    assert r"Layer sizes & $4 \to 3 \to 2$" in tex
    assert "Activations & tanh, linear" in tex
    # no weights, units or hidden states one by one
    for name in ("aug_w", "aug_b", "aug_W", "aug_a0", "aug_dh", "aug\\_w"):
        assert name not in tex
    assert "aug\\_h0}$ &" not in tex  # no variable row for h


def test_latex_user_terms() -> None:
    tex = generate_model_code_latex(_augmented()).full()
    assert r"\mathrm{t\_add} = S \cdot kd" in tex
    assert r"\left(t_{rel} + 1\right)" in tex
    assert r"t_{add} - 1.0 \cdot v_{1}" in tex
    assert r"e^{t_{exp}}" in tex
    tex = to_tex_export(_augmented()).export_all()
    assert r"\mathrm{t\_add} &= \mathrm{S} \cdot \mathrm{kd}" in tex
    assert r"\left(\mathrm{t\_rel} + 1\right)" in tex


def test_latex_block_without_hidden_states() -> None:
    model = _model().add_hidden_states(
        "nn", n_hidden=0, layers=(3,), targets=["P"], mechanism="additive"
    )
    for tex in (
        generate_model_code_latex(model).full(),
        to_tex_export(model).export_all(),
    ):
        _assert_balanced(tex)
        assert (
            r"s^{\mathrm{nn}}_{\mathrm{P}}\, \mathrm{NN}_{\mathrm{nn}}\left("
            r"u_{\mathrm{nn}} / s^{\mathrm{nn}}_{u}\right)_{\mathrm{P}}"
        ) in tex
        assert r"\frac{d h_{" not in tex


def test_latex_diff_of_blocks() -> None:
    old = _augmented()
    new = _augmented().update_hidden_states("aug", output_scales={"S": 2.0})
    diff = generate_latex_diff(old, new, only_changes=True)
    assert diff.parameters == []
    assert diff.diff_eqs == []
    tex = diff.full()
    _assert_balanced(tex)
    assert r"Output scales $s^{\mathrm{aug}}$ & $2, 1$" in tex
    assert generate_latex_diff(old, old, only_changes=True).full() == ""


def test_latex_glossary_renames_blocks() -> None:
    gls = {"S": "substrate", "v2": "rtwo", "sc": "scl"}
    tex = generate_latex_code(_augmented(), gls)
    _assert_balanced(tex)
    for target in (r"\acrfull{substrate}", r"\acrfull{rtwo}"):
        term = (
            rf"\mathrm{{scl}} \cdot s^{{\mathrm{{aug}}}}_{{\mathrm{{{target}}}}}\, "
            rf"\left(W_{{\mathrm{{aug}}}}\, h_{{\mathrm{{aug}}}}\right)"
            rf"_{{\mathrm{{{target}}}}}"
        )
        assert term + r" + 1\right)" in tex
    assert r"Inputs $u_{\mathrm{aug}}$ & $\mathrm{substrate}, \mathrm{P}$" in tex
    new = _augmented().update_hidden_states("aug", output_scales={"S": 2.0})
    diff = get_model_tex_diff(_augmented(), new, gls)
    _assert_balanced(diff)
    assert r"Targets & $\mathrm{\acrfull{substrate}}, \mathrm{\acrfull{rtwo}}$" in diff
    assert r"Scale & $\mathrm{scl}$" in diff


def _ode_model() -> OdeModelBuilder:
    return (
        OdeModelBuilder()
        .add_parameters({"k": 1.0, "kd": 0.1})
        .add_diff_eq("S", fn=fns.mass_action_1s, args=["S", "k"], initial_value=1.0)
    )


def test_latex_ode_builder_diff_eq_is_its_rate() -> None:
    tex = generate_model_code_latex(_ode_model()).full()
    _assert_balanced(tex)
    assert r"\frac{d\ \mathrm{S}}{dt} &= S \cdot k" in tex
    assert "dxdt" not in tex
    assert r"1.0 \cdot" not in tex


def test_latex_ode_builder_term_corrects_rate() -> None:
    model = _ode_model().add_term(
        "t", fns.constant, args=["kd"], target="S", mechanism="additive"
    )
    tex = generate_model_code_latex(model).full()
    _assert_balanced(tex)
    assert "dxdt" not in tex
    assert r"\frac{d\ \mathrm{S}}{dt} &= S \cdot k + t" in tex


def test_latex_diff_ode_builder_has_no_internal_rate_names() -> None:
    new = _ode_model().add_term(
        "t", fns.constant, args=["kd"], target="S", mechanism="additive"
    )
    tex = generate_latex_diff(_ode_model(), new).full()
    _assert_balanced(tex)
    assert "dxdt" not in tex
    assert r"1.0 \cdot" not in tex
