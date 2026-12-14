# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Native explains missing, broken and mismatched backends instead of failing obscurely."""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

pytest.importorskip("mxlpy.integrators.int_native", exc_type=ImportError)

from mxlpy import OdeModelBuilder
from mxlpy.integrators._native import backends
from mxlpy.integrators.int_native import _AVAILABLE, Native

HAS_LLVM = importlib.util.find_spec("mxlpy_native") is not None
HAS_WASM = importlib.util.find_spec("wasmtime") is not None


@pytest.fixture(autouse=True)
def _fresh_probes() -> Iterator[None]:
    backends.problem.cache_clear()
    yield
    backends.problem.cache_clear()


def _decay(x: float) -> float:
    return -x


def _model() -> OdeModelBuilder:
    return OdeModelBuilder().add_diff_eq("x", fn=_decay, args=["x"], initial_value=1.0)


def test_unknown_backend_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="'auto', 'llvm' or 'wasm'"):
        Native(_model(), (1.0,), backend="gpu")  # type: ignore[arg-type]


@pytest.mark.skipif(not HAS_LLVM, reason="llvm backend not installed")
@pytest.mark.parametrize(
    ("abi", "hint"),
    [(backends.NATIVE_ABI - 1, "too old"), (backends.NATIVE_ABI + 1, "Upgrade MxlPy")],
)
def test_llvm_abi_mismatch(
    monkeypatch: pytest.MonkeyPatch, abi: int, hint: str
) -> None:
    import mxlpy_native  # noqa: PLC0415

    monkeypatch.setattr(mxlpy_native, "ABI_VERSION", abi)
    with pytest.raises(ImportError, match=hint):
        Native(_model(), (1.0,), backend="llvm")


@pytest.mark.skipif(not (HAS_LLVM and HAS_WASM), reason="needs both backends")
def test_auto_skips_a_broken_backend(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import mxlpy_native  # noqa: PLC0415

    monkeypatch.setattr(mxlpy_native, "ABI_VERSION", 0)
    with caplog.at_level(logging.WARNING):
        integrator = Native(_model(), (1.0,))
    assert integrator.backend == "wasm"
    assert "not the broken llvm backend" in caplog.text


def test_no_working_backend_lists_every_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends, "_llvm_problem", lambda: "llvm is broken")
    monkeypatch.setattr(backends, "_wasm_problem", lambda: "wasm is broken")
    with pytest.raises(ImportError, match="None of Native's installed backends") as e:
        Native(_model(), (1.0,))
    for backend in _AVAILABLE:
        assert f"{backend} is broken" in str(e.value)


def test_unsupported_platform_points_to_wasm(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(
        backends.importlib.util,
        "find_spec",
        lambda name, *a: None if name == "mxlpy_native" else real(name, *a),
    )
    monkeypatch.setattr(backends.platform, "machine", lambda: "riscv64")
    reason = backends.problem("llvm")
    assert reason is not None
    assert "no wheels" in reason
    assert "mxlpy[native-wasm]" in reason


@pytest.mark.skipif(not HAS_WASM, reason="wasm backend not installed")
def test_shipped_wasm_matches_abi() -> None:
    from mxlpy.integrators._native import wasm_backend  # noqa: PLC0415

    assert wasm_backend.abi_version() == backends.NATIVE_ABI


def _kinetic_model() -> object:
    from mxlpy import KineticModelBuilder, fns  # noqa: PLC0415

    return (
        KineticModelBuilder()
        .add_parameters({"k": 0.5})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1, "y": 1}
        )
    )


@pytest.fixture
def broken_wasm(monkeypatch: pytest.MonkeyPatch) -> None:
    """The derivative code sees wasm as unusable (simulations keep working)."""
    real = backends.problem
    monkeypatch.setattr(
        backends, "problem", lambda b: "wasm is broken" if b == "wasm" else real(b)
    )


_UNUSABLE = "Native's wasm backend can't be used: wasm is broken"


@pytest.mark.skipif(not HAS_LLVM, reason="llvm backend not installed")
@pytest.mark.usefixtures("broken_wasm")
def test_named_unusable_backend_raises_for_compiled_derivatives() -> None:
    """One resolver (`native_options`): no silent fallback for a named backend."""
    import functools  # noqa: PLC0415

    from mxlpy import mca  # noqa: PLC0415
    from mxlpy.forward_sensitivities import _native  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import (  # noqa: PLC0415
        NativeBackendUnusable,
    )
    from mxlpy.runners import KineticRunner  # noqa: PLC0415

    named = functools.partial(Native, backend="wasm")
    with pytest.raises(ImportError, match=_UNUSABLE):
        _native.supports(named)
    with pytest.raises(NativeBackendUnusable, match=_UNUSABLE):
        # its broad fallback to finite differences re-raises it
        mca.response_coefficients(
            _kinetic_model(),  # type: ignore[arg-type]
            to_scan=["k"],
            time_points=[0.5, 1.0],
            parallel=False,
            runner=KineticRunner(integrator=named),
        )
    # "auto" picks llvm and runs compiled
    assert _native.supports(functools.partial(Native))


@pytest.mark.usefixtures("broken_wasm")
def test_auto_without_a_working_backend_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import functools  # noqa: PLC0415

    from mxlpy.forward_sensitivities import _native  # noqa: PLC0415
    from mxlpy.integrators import int_native  # noqa: PLC0415

    def none_works() -> str:
        msg = "None of Native's installed backends can be used"
        raise ImportError(msg)

    monkeypatch.setattr(int_native, "_pick_backend", none_works)
    assert not _native.supports(functools.partial(Native))


_WITHOUT_NATIVE = """
import sys
sys.modules["mxlpy_native"] = None
sys.modules["wasmtime"] = None
import numpy as np
import pandas as pd
from mxlpy import Model, analysis
from mxlpy import adjoint_sensitivities as ads
from mxlpy.analysis._native_tree import solver_settings
from mxlpy.integrators._native.compiled import NativeUnsupported

def rate(k, x):
    return k * x

m = (
    Model()
    .add_parameter("k", 1.0)
    .add_variable("x", 1.0)
    .add_reaction("v", rate, args=["k", "x"], stoichiometry={"x": -1})
)
try:
    solver_settings(None)
except NativeUnsupported as e:
    assert 'pip install "mxlpy[native]"' in str(e), e
else:
    raise AssertionError("no error")
# sensitivities and analyses that can run without Native still do
[a] = analysis.from_file({"kind": "analysis", "analyses": [{"id": "a", "scenarios": {
    "s": {"simulate": {"kind": "timeCourse", "tEval": [0.0, 1.0]}}}}]})
assert analysis.execute(m, a).scenarios["s"] is not None
cot = pd.DataFrame({"x": [1.0, 1.0]}, index=[0.0, 1.0])
assert ads.time_course(m, cot, ["k"], method="continuous_adjoint") is not None
try:
    ads.time_course(m, cot, ["k"], method="discrete_adjoint")
except ValueError as e:
    assert 'pip install "mxlpy[native]"' in str(e), e
else:
    raise AssertionError("no error")
"""


def test_without_native_backend_errors_name_the_install() -> None:
    """Without a Native backend: callers fall back, those needing it name the install."""
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _WITHOUT_NATIVE],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
