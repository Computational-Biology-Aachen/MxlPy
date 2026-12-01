# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""`check_tangents` of the compiled fits and sensitivities on hand-written compiled functions.

Needs no Native backend: the compiled model and its sensitivities are plain
Python stand-ins for what llvm_backend.compile_model returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mxlpy.integrators._native import compiled

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.types import Array

THETA = [0, 1]


def _rhs(y: Array, p: Array) -> Array:
    """dx/dt = -log(p0) x, dy/dt = p1 sqrt(x) - y."""
    return np.array([-np.log(p[0]) * y[0], p[1] * np.sqrt(y[0]) - y[1]])


def _tangents(y: Array, p: Array, s: Array) -> Array:
    """J s_j + df/dp_j for both parameters."""
    jac = np.array([[-np.log(p[0]), 0.0], [p[1] / (2 * np.sqrt(y[0])), -1.0]])
    dfdp = np.array([[-y[0] / p[0], 0.0], [0.0, np.sqrt(y[0])]])
    return np.concatenate([jac @ s[2 * j : 2 * j + 2] + dfdp[:, j] for j in range(2)])


@dataclass
class _Plain:
    f: Callable[[Array, Array], Array] = _rhs

    def rhs(self, _t: float, y: Array, p: Array) -> Array:
        return self.f(y, p)


@dataclass
class _Augmented:
    tangents: Callable[[Array, Array, Array], Array] = _tangents
    states: Callable[[Array, Array], Array] = _rhs

    def rhs(self, _t: float, z: Array, p: Array) -> Array:
        y, s = z[:2], z[2:]
        return np.concatenate([self.states(y, p), self.tangents(y, p, s)])


def _check(augmented: _Augmented, pars: Array, y0: Array) -> None:
    with np.errstate(all="ignore"):
        compiled.check_tangents(augmented, _Plain(), theta=THETA, pars=pars, y0=y0)


def test_tangents_agree() -> None:
    _check(_Augmented(), np.array([2.0, 0.5]), np.array([1.0, 0.3]))


def test_tiny_parameters_use_relative_steps() -> None:
    """An absolute step of 1e-6 would make log(p0 - h) NaN for p0 = 1e-7."""
    _check(_Augmented(), np.array([1e-7, 3e-8]), np.array([1.0, 0.3]))


def test_wrong_tangents_are_rejected() -> None:
    def wrong(y: Array, p: Array, s: Array) -> Array:
        return _tangents(y, p, s) * 1.01

    with pytest.raises(compiled.NativeUnsupported, match="disagree"):
        _check(_Augmented(wrong), np.array([2.0, 0.5]), np.array([1.0, 0.3]))


def test_other_states_with_equal_tangents_are_rejected() -> None:
    """Code of another model with the same content key (shared by a worker)."""

    def offset(y: Array, p: Array) -> Array:
        return _rhs(y, p) + 1.0  # a constant: same Jacobian and tangents

    with pytest.raises(compiled.NativeUnsupported, match="disagree"):
        _check(_Augmented(states=offset), np.array([2.0, 0.5]), np.array([1.0, 0.3]))


def test_non_finite_tangents_at_y0_are_rejected() -> None:
    def nan_at_y0(y: Array, p: Array, s: Array) -> Array:
        out = _tangents(y, p, s)
        return out * np.nan if np.allclose(y, [1.0, 0.3]) else out

    with pytest.raises(compiled.NativeUnsupported, match="disagree"):
        _check(_Augmented(nan_at_y0), np.array([2.0, 0.5]), np.array([1.0, 0.3]))


def test_non_finite_tangents_at_random_states_are_skipped() -> None:
    def nan_elsewhere(y: Array, p: Array, s: Array) -> Array:
        out = _tangents(y, p, s)
        return out if np.allclose(y, [1.0, 0.3]) else out * np.nan

    _check(_Augmented(nan_elsewhere), np.array([2.0, 0.5]), np.array([1.0, 0.3]))


def test_model_not_finite_at_y0() -> None:
    """log(-2), sqrt(-1): nothing can be checked at y0."""
    with pytest.raises(compiled.NativeUnsupported, match="can't be checked"):
        _check(_Augmented(), np.array([-2.0, 0.5]), np.array([-1.0, 0.3]))
