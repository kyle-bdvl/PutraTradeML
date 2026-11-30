"""Prediction and class-probability tests."""

from __future__ import annotations

import numpy as np
import pytest

from putratrademl.services.prediction_service import PredictionService
from putratrademl.adapters.outbound.registry import ModelRegistry

CASES = [
    ("1155.KL", "maybank"),
    ("0097.KL", "vitrox"),
]


@pytest.mark.parametrize(("ticker", "slug"), CASES)
def test_valid_prediction_with_three_probabilities(
    registry: ModelRegistry,
    example_features: dict[str, dict[str, float]],
    ticker: str,
    slug: str,
) -> None:
    service = PredictionService(registry)
    result = service.predict(ticker, example_features[slug])
    model = service.get_model(ticker)

    assert result.ticker == ticker
    assert result.predicted_label in {"STILL", "UP", "DOWN"}
    assert set(result.probabilities) == {"STILL", "UP", "DOWN"}
    assert all(np.isfinite(value) and 0.0 <= value <= 1.0 for value in result.probabilities.values())
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert result.prediction_policy == model.manifest.prediction_policy
    assert result.model_version == model.manifest.model_version
    assert result.prediction_horizon == model.manifest.prediction_horizon


@pytest.mark.parametrize(("ticker", "slug"), CASES)
def test_matches_direct_model_probabilities(
    registry: ModelRegistry,
    example_features: dict[str, dict[str, float]],
    ticker: str,
    slug: str,
) -> None:
    service = PredictionService(registry)
    values = example_features[slug]
    result = service.predict(ticker, values)
    model = service.get_model(ticker)

    direct = model.predict_proba(values)
    for label, index in model.manifest.class_mapping.items():
        assert result.probabilities[label] == pytest.approx(float(direct[index]), abs=1e-12)


@pytest.mark.parametrize(("ticker", "slug"), CASES)
def test_selected_policy_is_applied(
    registry: ModelRegistry,
    example_features: dict[str, dict[str, float]],
    ticker: str,
    slug: str,
) -> None:
    service = PredictionService(registry)
    model = service.get_model(ticker)
    result = service.predict(ticker, example_features[slug])
    probabilities = result.probabilities

    if model.manifest.prediction_policy == "argmax":
        expected = max(probabilities, key=probabilities.get)
    else:
        threshold = model.manifest.confidence_threshold
        assert threshold is not None
        up, down = probabilities["UP"], probabilities["DOWN"]
        if up >= threshold and up > down:
            expected = "UP"
        elif down >= threshold and down > up:
            expected = "DOWN"
        else:
            expected = "STILL"
    assert result.predicted_label == expected
