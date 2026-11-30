"""Predicted-class SHAP explanation tests."""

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
def test_shap_matches_manifest_and_request(
    registry: ModelRegistry,
    example_features: dict[str, dict[str, float]],
    ticker: str,
    slug: str,
) -> None:
    service = PredictionService(registry)
    model = service.get_model(ticker)
    values = example_features[slug]
    result = service.predict(ticker, values)

    assert [item.feature for item in result.shap_contributions] == list(model.manifest.feature_names)
    for item in result.shap_contributions:
        assert item.feature_value == pytest.approx(values[item.feature])
        assert np.isfinite(item.shap_value)
    assert np.isfinite(result.shap_base_value)
    assert "margin" in result.shap_scale.lower()


@pytest.mark.parametrize(("ticker", "slug"), CASES)
def test_shap_is_indexed_to_predicted_class_margin(
    registry: ModelRegistry,
    example_features: dict[str, dict[str, float]],
    ticker: str,
    slug: str,
) -> None:
    service = PredictionService(registry)
    model = service.get_model(ticker)
    values = example_features[slug]
    manifest = model.manifest
    result = service.predict(ticker, values)
    class_index = manifest.class_mapping[result.predicted_label]

    raw = model.raw_contributions(values)
    expected_margin = float(raw[0, class_index, -1] + raw[0, class_index, :-1].sum())
    actual_margin = result.shap_base_value + sum(
        item.shap_value for item in result.shap_contributions
    )
    assert actual_margin == pytest.approx(expected_margin, abs=1e-6)
