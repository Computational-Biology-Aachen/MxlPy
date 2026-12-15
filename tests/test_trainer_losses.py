# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""The loss history of every trainer."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize("backend", ["equinox", "torch", "keras"])
@pytest.mark.parametrize(
    ("package", "trainer"), [("npe", "SteadyStateTrainer"), ("surrogates", "Trainer")]
)
def test_training_again_continues_the_epochs(
    package: str, trainer: str, backend: str
) -> None:
    """The second `train` starts at the epoch after the first one's last."""
    pytest.importorskip(backend, exc_type=ImportError)
    cls = getattr(import_module(f"mxlpy.{package}._{backend}"), trainer)
    features = pd.DataFrame({"x": np.linspace(0, 1, 8), "y": np.linspace(1, 2, 8)})
    targets = pd.DataFrame({"k": features["x"] + features["y"]})
    loss = cls(features, targets).train(epochs=3).train(epochs=2).get_loss()
    assert list(loss.index) == list(range(5))
