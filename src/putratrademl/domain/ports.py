"""What application services need from any model backend."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

import numpy as np

from putratrademl.domain.models import ModelManifest


class Predictor(Protocol):
    """A loaded model that can infer and explain one observation."""

    manifest: ModelManifest

    def predict_proba(self, values: Mapping[str, float]) -> np.ndarray:
        """Class probabilities, shape (n_classes,), ordered by class index."""

    def explain(
        self, values: Mapping[str, float], class_index: int
    ) -> tuple[np.ndarray, float]:
        """Per-feature contributions for one class and the base value."""


PredictorFactory = Callable[[Path, ModelManifest], Predictor]


class ModelCatalog(Protocol):
    """What the service and gRPC layer need from a model catalog."""

    def get(self, ticker: str) -> Predictor: ...

    def available_tickers(self) -> tuple[str, ...]: ...

    def is_ready(self) -> bool: ...

    def errors(self) -> Mapping[str, str]: ...
