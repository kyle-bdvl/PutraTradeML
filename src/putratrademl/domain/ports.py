"""What application services need from any model backend."""

from __future__ import annotations

from collections.abc import Mapping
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


class ModelRegistryPort(Protocol):
    """Registry lookups needed by the application service."""

    def get(self, ticker: str) -> Predictor: ...

    def available_tickers(self) -> tuple[str, ...]: ...
