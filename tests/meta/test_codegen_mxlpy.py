# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import mxlpy
from mxlpy import Derived, KineticModelBuilder, Slider, fns
from mxlpy.integrators import Scipy
from mxlpy.meta import generate_mxlpy_code
from mxlpy.meta._via_sym_repr import model_to_symbolic_repr

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pandas as pd


def _exec_create_model(model: KineticModelBuilder) -> KineticModelBuilder:
    namespace: dict[str, Callable[[], KineticModelBuilder]] = {}
    exec(generate_mxlpy_code(model), namespace)  # noqa: S102
    return namespace["create_model"]()


def test_generate_mxlpy_code() -> None:
    # FIXME: implement this
    assert True


def test_generate_mxlpy_code_from_symbolic_repr() -> None:
    # FIXME: implement this
    assert True


def test_generate_mxlpy_code_names() -> None:
    model = (
        KineticModelBuilder()
        .add_parameter("k", 1.0, display_name="Rate", tex_name="k_1")
        .add_variable(
            "x",
            2.0,
            display_name="Substrate",
            slider=Slider(min="0", max="5", step="1"),
        )
        .add_variable("y", 3.0)
    )
    restored = _exec_create_model(model)

    parameter = restored.get_raw_parameters()["k"]
    assert (parameter.display_name, parameter.tex_name) == ("Rate", "k_1")
    assert restored.get_raw_variables()["x"].display_name == "Substrate"
    assert restored.get_raw_variables()["x"].slider == Slider(
        min="0", max="5", step="1"
    )
    assert restored.get_raw_variables()["y"].display_name is None


def test_generate_mxlpy_code_distinct_fns_with_same_name(tmp_path: Path) -> None:
    # `mxlpy.load` revives every function under the same `__name__`, which
    # previously made codegen emit only the last body for all of them.
    model = (
        KineticModelBuilder()
        .add_variables({"S": 1.0, "P": 0.0})
        .add_parameters({"k1": 2.0, "km": 0.5, "n": 3.0})
        .add_derived("keq", fns.div, args=["k1", "km"])
        .add_reaction(
            "v1",
            fns.mass_action_1s,
            args=["S", "k1"],
            stoichiometry={"S": -1, "P": Derived(fn=fns.add, args=["n", "km"])},
        )
    )
    path = tmp_path / "m.json"
    mxlpy.save(model, path)
    loaded = mxlpy.load(path)
    assert isinstance(loaded, KineticModelBuilder)
    restored = _exec_create_model(loaded)

    args = restored.get_args().to_dict()
    assert args["keq"] == pytest.approx(4.0)
    assert args["v1"] == pytest.approx(2.0)
    stoich = restored.get_raw_reactions()["v1"].stoichiometry["P"]
    assert isinstance(stoich, Derived)
    assert stoich.calculate({"n": 3.0, "km": 0.5}) == pytest.approx(3.5)


###############################################################################
# Events through model_to_symbolic_repr -> generate_mxlpy
###############################################################################


def _decay(k: float, x: float) -> float:
    return k * x


def _const(p: float) -> float:
    return p


def _past_one(time: float) -> float:
    return time - 1.0


def _x_low(x: float) -> float:
    return x - 0.3


def _y_half(y: float) -> float:
    return y - 0.5


def _x_high(x: float) -> float:
    return x - 0.9


def _x_high_cond(x: float) -> bool:
    return x > 0.9


def _plus_one(z: float) -> float:
    return z + 1.0


def _plus_ten(z: float) -> float:
    return z + 10.0


def _plus_tenth(y: float) -> float:
    return y + 0.1


def _zero() -> float:
    return 0.0


def _tenth_of(p: float) -> float:
    return 0.1 * p


def _two(p: float) -> float:
    return 2.0 * p


def _event_model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": 1.0, "p": 1.0})
        .add_variables({"x": 1.0, "y": 0.0, "z": 0.0})
        .add_reaction("v1", _decay, args=["k", "x"], stoichiometry={"x": -1})
        .add_reaction("v2", _const, args=["p"], stoichiometry={"y": 1})
        .add_event(
            "rise",
            _past_one,
            trigger_args=["time"],
            assignments={"z": Derived(fn=_plus_one, args=["z"])},
            direction="rising",
            once=True,
            priority=Derived(fn=_two, args=["p"]),
        )
        .add_event(
            "fall",
            _x_low,
            trigger_args=["x"],
            assignments={"y": Derived(fn=_zero, args=[])},
            direction="falling",
            delay=Derived(fn=_tenth_of, args=["p"]),
            persistent_trigger=False,
        )
        .add_event(
            "both",
            _y_half,
            trigger_args=["y"],
            assignments={"z": Derived(fn=_plus_ten, args=["z"])},
            priority=1.0,
        )
        .add_event(
            "init",
            _x_high,
            trigger_args=["x"],
            assignments={"y": Derived(fn=_plus_tenth, args=["y"])},
            direction="falling",
            condition=Derived(fn=_x_high_cond, args=["x"]),
            fire_at_initial_time=True,
            delay=0.2,
            values_at="execution",
        )
    )


def _event_flags(model: KineticModelBuilder) -> dict[str, tuple]:
    def _plain(el: object) -> object:
        return ("Derived", tuple(el.args)) if isinstance(el, Derived) else el

    return {
        name: (
            tuple(ev.trigger_args),
            {t: tuple(d.args) for t, d in ev.assignments.items()},
            ev.direction,
            ev.once,
            _plain(ev.delay),
            _plain(ev.condition),
            _plain(ev.priority),
            ev.fire_at_initial_time,
            ev.values_at,
            ev.persistent_trigger,
        )
        for name, ev in model.get_raw_events().items()
    }


def _exec_symbolic_repr(model: KineticModelBuilder) -> KineticModelBuilder:
    code = model_to_symbolic_repr(model, custom_fns={}).generate_mxlpy()
    namespace: dict[str, Callable[[], KineticModelBuilder]] = {}
    exec(code, namespace)  # noqa: S102
    return namespace["create_model"]()


def _simulate(model: KineticModelBuilder) -> pd.DataFrame:
    res = (
        mxlpy.Simulator(model, integrator=Scipy)
        .simulate(t_end=5.0, steps=200)
        .get_result()
        .unwrap_or_err()
    )
    return res.get_variables()


def test_events_survive_symbolic_repr_roundtrip() -> None:
    original = _event_model()
    regenerated = _exec_symbolic_repr(original)

    assert _event_flags(regenerated) == _event_flags(original)

    expected = _simulate(original)
    actual = _simulate(regenerated)
    # Every event must have fired, otherwise the comparison proves little:
    # rise (+1) and both (+10) on z; init's delayed +0.1 on y, once from t0
    # and once from x falling through 0.9 (y = t + 0.2 at t = 0.5); fall's
    # delayed reset of y.
    assert expected["z"].iloc[-1] >= 11.0
    y = expected["y"]
    assert float(y.to_numpy()[np.isclose(y.index, 0.5)][-1]) == pytest.approx(0.7)
    assert bool((np.diff(y.to_numpy()) < -0.1).any())
    np.testing.assert_allclose(
        actual.to_numpy(), expected.to_numpy(), rtol=1e-8, atol=1e-12
    )


###############################################################################
# Events through generate_mxlpy_code
###############################################################################


def _lower_events() -> tuple[Callable[..., float], Callable[[], float]]:
    def trigger(x: float) -> float:
        return x - 0.3

    def reset() -> float:
        return 1.0

    return trigger, reset


def _upper_events() -> tuple[Callable[..., float], Callable[[], float]]:
    def trigger(x: float) -> float:
        return x - 0.6

    def reset() -> float:
        return 5.0

    return trigger, reset


def _shared_name_model() -> KineticModelBuilder:
    lower, reset_x = _lower_events()
    upper, reset_y = _upper_events()
    return (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variables({"x": 1.0, "y": 0.0})
        .add_reaction("v1", _decay, args=["k", "x"], stoichiometry={"x": -1})
        .add_event(
            "lower",
            lower,
            trigger_args=["x"],
            assignments={"x": Derived(fn=reset_x, args=[])},
            direction="falling",
        )
        .add_event(
            "upper",
            upper,
            trigger_args=["x"],
            assignments={"y": Derived(fn=reset_y, args=[])},
            direction="falling",
            once=True,
        )
        .add_event(
            "lam",
            lambda time: time - 2.0,
            trigger_args=["time"],
            assignments={"y": Derived(fn=_plus_one, args=["y"])},
            direction="rising",
        )
    )


def test_events_survive_raw_codegen_roundtrip() -> None:
    original = _event_model()
    regenerated = _exec_create_model(original)

    assert list(regenerated.get_raw_events()) == list(original.get_raw_events())
    assert _event_flags(regenerated) == _event_flags(original)
    np.testing.assert_allclose(
        _simulate(regenerated).to_numpy(),
        _simulate(original).to_numpy(),
        rtol=1e-8,
        atol=1e-12,
    )


def test_raw_codegen_events_lambda_and_shared_helper_names() -> None:
    original = _shared_name_model()
    code = generate_mxlpy_code(original)
    regenerated = _exec_create_model(original)

    assert code.count("def trigger") == 2
    assert code.count("def reset") == 2
    assert list(regenerated.get_raw_events()) == ["lower", "upper", "lam"]
    assert _event_flags(regenerated) == _event_flags(original)

    expected = _simulate(original)
    # lower resets x to 1 (period ln(1/0.3)), upper sets y to 5 once at
    # x = 0.6, lam adds 1 at t = 2: y ends at 6 only if each helper kept
    # its own body.
    x = expected["x"].to_numpy()
    assert x.min() < 0.31
    assert bool((np.diff(x) > 0.5).any())
    assert expected["y"].iloc[-1] == pytest.approx(6.0)
    np.testing.assert_allclose(
        _simulate(regenerated).to_numpy(), expected.to_numpy(), rtol=1e-8, atol=1e-12
    )
