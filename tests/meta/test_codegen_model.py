# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mxlpy import Derived, Model, fns
from mxlpy import fns_input as inp
from mxlpy.meta import generate_model_code_matlab, generate_model_code_rs


def test_generate_model_code_c() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_code_cpp() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_code_jl() -> None:
    # FIXME: implement this
    assert True


def _input_model() -> Model:
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_spline_input("u", knots=[0.0, 5.0, 10.0], initial=[1.0, 2.0, 0.5])
        .add_derived(
            "ms", inp.multi_step([3.0], steepness=None), args=["time", "u_0", "u_1"]
        )
    )
    return model.add_reaction(
        "v",
        fns.mass_action_1s,
        args=["x", "u"],
        stoichiometry={"x": Derived(fn=fns.neg, args=["ms"])},
    )


def test_generate_model_code_matlab() -> None:
    src = generate_model_code_matlab(_input_model()).model
    assert src.startswith("function dydt = model(time, variables)")
    assert "(time < 5.0)" in src


def _run_rust(src: str, main: str, tmp_path: Path) -> list[float]:
    file = tmp_path / "check.rs"
    file.write_text(f"#![allow(unused_parens, dead_code)]\n{src}\n{main}\n")
    subprocess.run(  # noqa: S603
        ["rustc", "-o", str(tmp_path / "check"), str(file)],  # noqa: S607
        check=True,
        capture_output=True,
    )
    out = subprocess.run(  # noqa: S603
        [str(tmp_path / "check")], check=True, capture_output=True, text=True
    )
    return [float(i) for i in out.stdout.split()]


@pytest.mark.skipif(shutil.which("rustc") is None, reason="no rust toolchain")
def test_generate_model_code_rs_compiles_and_matches(tmp_path: Path) -> None:
    model = _input_model()
    src = generate_model_code_rs(model).model
    times = [-1.0, 2.0, 4.0, 7.5, 12.0]
    calls = "\n".join(
        f'    println!("{{:.17e}}", model({t!r}, &[1.5])[0]);' for t in times
    )
    rust = _run_rust(src, f"fn main() {{\n{calls}\n}}", tmp_path)
    expected = [model.get_right_hand_side({"x": 1.5}, time=t).iloc[0] for t in times]
    np.testing.assert_allclose(rust, expected, rtol=1e-12)


def _max_min_floor(x: float, u: float) -> float:
    return max(x, u) - min(x, 1.0) + math.floor(x * u) + math.ceil(u)


@pytest.mark.skipif(shutil.which("rustc") is None, reason="no rust toolchain")
def test_generate_model_code_rs_compiles_max_min_floor(tmp_path: Path) -> None:
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("u", 0.7)
        .add_derived("m", _max_min_floor, args=["x", "u"])
        .add_reaction("v", fns.constant, args=["m"], stoichiometry={"x": 1})
    )
    src = generate_model_code_rs(model).model
    xs = [0.3, 1.5, 4.2]
    calls = "\n".join(
        f'    println!("{{:.17e}}", model(0.0, &[{x!r}])[0]);' for x in xs
    )
    rust = _run_rust(src, f"fn main() {{\n{calls}\n}}", tmp_path)
    expected = [_max_min_floor(x, 0.7) for x in xs]
    np.testing.assert_allclose(rust, expected, rtol=1e-12)


def test_generate_model_code_py() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_code_rs() -> None:
    src = generate_model_code_rs(_input_model()).model
    assert "let ms: f64 = (if (time < 3.0) {" in src


def test_generate_model_code_ts() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_components_c() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_components_cpp() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_components_jl() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_components_matlab() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_components_py() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_components_rs() -> None:
    # FIXME: implement this
    assert True


def test_generate_model_components_ts() -> None:
    # FIXME: implement this
    assert True
