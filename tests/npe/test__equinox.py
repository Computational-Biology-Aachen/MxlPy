# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("equinox", exc_type=ImportError)

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from mxlpy.nn._equinox import LSTM, mean_squared_error
from mxlpy.npe._equinox import (
    SteadyState,
    SteadyStateTrainer,
    TimeCourse,
    TimeCourseTrainer,
    train_steady_state,
    train_time_course,
)


@pytest.fixture
def ss_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.uniform(-1, 1, size=(16, 2)), columns=["a", "b"])
    targets = pd.DataFrame({"k": 1.5 * features["a"] - 0.5 * features["b"]})
    return features, targets


@pytest.fixture
def time_course_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    n_samples, time = 8, [0.0, 1.0, 2.0, 3.0]
    params = rng.uniform(0.5, 1.5, size=(n_samples, 2))
    index = pd.MultiIndex.from_product(
        [range(n_samples), time], names=["sample", "time"]
    )
    t = np.array(time)
    features = pd.DataFrame(
        {
            "x": np.concatenate([p[0] * t for p in params]),
            "y": np.concatenate([p[1] * np.ones_like(t) for p in params]),
        },
        index=index,
    )
    targets = pd.DataFrame(params, columns=["p1", "p2"])
    return features, targets


def _sequences(features: pd.DataFrame, n_samples: int) -> jax.Array:
    return jnp.asarray(
        features.to_numpy().reshape(n_samples, -1, len(features.columns)),
        dtype=jnp.float32,
    )


def test_steadystate_predict(ss_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    features, _ = ss_data
    model = eqx.nn.MLP(2, 2, width_size=4, depth=1, key=jax.random.PRNGKey(0))
    pred = SteadyState(model=model, parameter_names=["p1", "p2"]).predict(features)
    assert pred.shape == (16, 2)
    assert list(pred.columns) == ["p1", "p2"]


def test_steadystatetrainer_get_estimator(
    ss_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    features, targets = ss_data
    trainer = SteadyStateTrainer(features=features, targets=targets).train(epochs=2)
    estimator = trainer.get_estimator()
    assert isinstance(estimator, SteadyState)
    assert estimator.model is trainer.model
    assert estimator.parameter_names == ["k"]
    assert estimator.predict(features).shape == (16, 1)


def test_steadystatetrainer_get_loss(
    ss_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    features, targets = ss_data
    trainer = SteadyStateTrainer(features=features, targets=targets)
    trainer.train(epochs=3).train(epochs=2)
    loss = trainer.get_loss()
    assert isinstance(loss, pd.Series)
    assert len(loss) == 5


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


def test_timecourse_predict(
    time_course_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    features, _ = time_course_data
    model = LSTM(n_inputs=2, n_outputs=2, n_hidden=4, key=jax.random.PRNGKey(0))
    pred = TimeCourse(model=model, parameter_names=["p1", "p2"]).predict(features)
    assert pred.shape == (8, 2)
    assert list(pred.columns) == ["p1", "p2"]


def test_timecoursetrainer_get_estimator(
    time_course_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    features, targets = time_course_data
    trainer = TimeCourseTrainer(features=features, targets=targets).train(epochs=2)
    estimator = trainer.get_estimator()
    assert isinstance(estimator, TimeCourse)
    assert estimator.model is trainer.model
    assert estimator.parameter_names == ["p1", "p2"]
    assert estimator.predict(features).shape == (8, 2)


def test_timecoursetrainer_get_loss(
    time_course_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    features, targets = time_course_data
    trainer = TimeCourseTrainer(features=features, targets=targets)
    trainer.train(epochs=3, batch_size=4).train(epochs=2, batch_size=4)
    loss = trainer.get_loss()
    assert isinstance(loss, pd.Series)
    assert len(loss) == 5
    assert np.isfinite(loss).all()


def test_timecoursetrainer_train(
    time_course_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    features, targets = time_course_data
    model = LSTM(n_inputs=2, n_outputs=2, n_hidden=8, key=jax.random.PRNGKey(0))
    trainer = TimeCourseTrainer(
        features=features,
        targets=targets,
        model=model,
        optimizer=optax.adam(1e-2),
        loss_fn=mean_squared_error,
    )
    x = _sequences(features, len(targets))
    y = jnp.asarray(targets.to_numpy(), dtype=jnp.float32)
    before = float(mean_squared_error(model, x, y))

    trainer.train(epochs=50, batch_size=4)

    assert trainer.model is not model
    assert float(mean_squared_error(trainer.model, x, y)) < 0.5 * before


def test_train_steady_state(ss_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    features, targets = ss_data
    estimator, losses = train_steady_state(
        features=features, targets=targets, epochs=3, batch_size=4
    )
    assert isinstance(estimator, SteadyState)
    assert len(losses) == 3
    assert estimator.predict(features).shape == (16, 1)


def test_train_time_course(
    time_course_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    features, targets = time_course_data
    estimator, losses = train_time_course(
        features=features, targets=targets, epochs=3, batch_size=4
    )
    assert isinstance(estimator, TimeCourse)
    assert len(losses) == 3
    assert estimator.predict(features).shape == (8, 2)
