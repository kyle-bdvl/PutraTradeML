"""Predicted-class SHAP explanation tests."""

from __future__ import annotations

import numpy as np
import pytest
from xgboost import DMatrix

from putratrademl.shipment.inference import predict
from putratrademl.shipment.model_registry import ModelRegistry
from putratrademl.shipment.shap_explainer import attach_shap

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
    model = registry.get(ticker)
    values = example_features[slug]
    result = attach_shap(predict(model, values), model, values)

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
    model = registry.get(ticker)
    values = example_features[slug]
    manifest = model.manifest
    result = attach_shap(predict(model, values), model, values)
    class_index = manifest.class_mapping[result.predicted_label]

    dmatrix = DMatrix(
        [[values[name] for name in manifest.feature_names]],
        feature_names=list(manifest.feature_names),
    )
    raw = np.asarray(model.booster.predict(dmatrix, pred_contribs=True))
    expected_margin = float(raw[0, class_index, -1] + raw[0, class_index, :-1].sum())
    actual_margin = result.shap_base_value + sum(
        item.shap_value for item in result.shap_contributions
    )
    assert actual_margin == pytest.approx(expected_margin, abs=1e-6)
