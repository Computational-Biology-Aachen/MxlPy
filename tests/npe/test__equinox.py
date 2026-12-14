# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("equinox", exc_type=ImportError)

import jax.numpy as jnp
import optax

from mxlpy.nn._equinox import mean_squared_error
from mxlpy.npe._equinox import SteadyStateTrainer


def test_steadystate_predict() -> None:
    # FIXME: implement this
    assert True


def test_steadystatetrainer_get_estimator() -> None:
    # FIXME: implement this
    assert True


def test_steadystatetrainer_get_loss() -> None:
    # FIXME: implement this
    assert True


def test_steadystatetrainer_train_updates_the_model() -> None:
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.uniform(-1, 1, size=(64, 2)), columns=["a", "b"])
    targets = pd.DataFrame({"k": 1.5 * features["a"] - 0.5 * features["b"]})
    trainer = SteadyStateTrainer(
        features=features,
        targets=targets,
        optimizer=optax.adam(1e-2),
        loss_fn=mean_squared_error,
    )
    untrained = trainer.model
    x = jnp.asarray(features.to_numpy(), dtype=jnp.float32)
    y = jnp.asarray(targets.to_numpy(), dtype=jnp.float32)
    before = float(mean_squared_error(untrained, x, y))

    trainer.train(epochs=50)

    assert trainer.model is not untrained
    assert float(mean_squared_error(trainer.model, x, y)) < 0.5 * before


def test_timecourse_predict() -> None:
    # FIXME: implement this
    assert True


def test_timecoursetrainer_get_estimator() -> None:
    # FIXME: implement this
    assert True


def test_timecoursetrainer_get_loss() -> None:
    # FIXME: implement this
    assert True


def test_timecoursetrainer_train() -> None:
    # FIXME: implement this
    assert True


def test_train_steady_state() -> None:
    # FIXME: implement this
    assert True


def test_train_time_course() -> None:
    # FIXME: implement this
    assert True
