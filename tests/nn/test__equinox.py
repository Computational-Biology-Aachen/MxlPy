# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pytest

pytest.importorskip("equinox", exc_type=ImportError)

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from mxlpy.nn._equinox import mean_squared_error, train


def test_cosine_similarity() -> None:
    # FIXME: implement this
    assert True


def test_mean_abs_error() -> None:
    # FIXME: implement this
    assert True


def test_mean_absolute_percentage() -> None:
    # FIXME: implement this
    assert True


def test_mean_error() -> None:
    # FIXME: implement this
    assert True


def test_mean_squared_error() -> None:
    # FIXME: implement this
    assert True


def test_mean_squared_logarithmic() -> None:
    # FIXME: implement this
    assert True


def test_rms_error() -> None:
    # FIXME: implement this
    assert True


def test_train_returns_the_trained_model() -> None:
    rng = np.random.default_rng(0)
    features = jnp.asarray(rng.uniform(-1, 1, size=(64, 2)), dtype=jnp.float32)
    targets = features @ jnp.array([[1.5], [-0.5]])
    model = eqx.nn.MLP(
        in_size=2, out_size=1, width_size=8, depth=1, key=jax.random.PRNGKey(0)
    )

    trained, losses = train(
        model=model,
        features=features,
        targets=targets,
        epochs=50,
        optimizer=optax.adam(1e-2),
        batch_size=None,
        loss_fn=mean_squared_error,
    )

    assert len(losses) == 50
    before = float(mean_squared_error(model, features, targets))
    after = float(mean_squared_error(trained, features, targets))
    assert after < 0.5 * before
