# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Neural network architectures for keras.

References
----------
- LSTM: Hochreiter & Schmidhuber (1997). Long short-term memory. Neural Comput. 9(8).
  https://doi.org/10.1162/neco.1997.9.8.1735
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import keras
import pandas as pd
from tqdm.keras import TqdmCallback

if TYPE_CHECKING:
    from mxlpy.types import Array

__all__ = [
    "LSTM",
    "MLP",
    "train",
]


def train(
    model: keras.Model,
    features: pd.DataFrame | Array,
    targets: pd.DataFrame | Array,
    epochs: int,
    batch_size: int | None,
) -> pd.Series:
    """Train the neural network using mini-batch gradient descent.

    Parameters
    ----------
    model
        Neural network model to train.
    features
        Input features as a tensor.
    targets
        Target values as a tensor.
    epochs
        Number of training epochs.
    optimizer
        Optimizer for training.
    device
        torch device
    batch_size
        Size of mini-batches for training.
    loss_fn
        Loss function

    Returns
    -------
    pd.Series
        Series containing the training loss history.

    """
    history = model.fit(
        features,
        targets,
        batch_size=batch_size,
        epochs=epochs,
        verbose=cast(str, 0),
        callbacks=[TqdmCallback()],
    )
    return pd.Series(history.history["loss"])


def MLP(  # noqa: N802
    n_inputs: int,
    neurons_per_layer: list[int],
    activation: None = None,
    output_activation: None = None,
) -> keras.Sequential:
    """Multilayer Perceptron (MLP) for surrogate modeling and neural posterior estimation.

    Parameters
    ----------
    n_inputs
        Number of input features.
    neurons_per_layer
        Number of neurons per layer (last entry is the output layer).
    activation
        Activation function for hidden layers.
    output_activation
        Activation function for the output layer.

    Returns
    -------
    keras.Sequential
        Compiled Keras sequential model.

    """
    model = keras.Sequential([keras.Input(shape=(n_inputs,))])
    for neurons in neurons_per_layer[:-1]:
        model.add(keras.layers.Dense(neurons, activation=activation))
    model.add(keras.layers.Dense(neurons_per_layer[-1], activation=output_activation))
    return model


def LSTM(  # noqa: N802
    n_inputs: int,
    n_outputs: int,
    n_hidden: int,
) -> keras.Sequential:
    """Long Short-Term Memory (LSTM) network for time series modeling.

    Parameters
    ----------
    n_inputs
        Number of input features.
    n_outputs
        Number of output features.
    n_hidden
        Number of hidden units in the LSTM layer.

    Returns
    -------
    keras.Sequential
        Compiled Keras sequential model.

    """
    model = keras.Sequential(
        [
            keras.Input(
                shape=(n_inputs),
            )
        ]
    )
    model.add(keras.layers.LSTM(n_hidden))
    model.add(keras.layers.Dense(n_outputs))
    return model
