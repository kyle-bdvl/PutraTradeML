"""Golden snapshots of the exact numeric pipeline output.

These snapshots were captured before the hexagonal refactor. They must keep
passing unchanged so that moving code between layers cannot alter predictions
or SHAP values. Timestamps are deliberately excluded.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from putratrademl.shipment.feature_validator import validate_features
from putratrademl.shipment.inference import predict
from putratrademl.shipment.model_registry import ModelRegistry
from putratrademl.shipment.shap_explainer import attach_shap

CASES = [("1155.KL", "maybank"), ("0097.KL", "vitrox")]
GOLDEN_DIR = Path(__file__).parent / "golden"


@pytest.mark.parametrize(("ticker", "slug"), CASES)
def test_pipeline_output_matches_golden_snapshot(
    registry: ModelRegistry,
    example_features: dict[str, dict[str, float]],
    ticker: str,
    slug: str,
) -> None:
    model = registry.get(ticker)
    values = validate_features(example_features[slug], model.manifest)
    result = attach_shap(predict(model, values), model, values)

    snapshot = json.loads((GOLDEN_DIR / f"{slug}.json").read_text(encoding="utf-8"))
    assert result.predicted_label == snapshot["predicted_label"]
    assert result.probabilities == pytest.approx(snapshot["probabilities"], rel=1e-9)
    assert result.shap_base_value == pytest.approx(snapshot["shap_base_value"], rel=1e-9)
    assert result.shap_scale == snapshot["shap_scale"]
    assert [item.feature for item in result.shap_contributions] == [
        item["feature"] for item in snapshot["shap_contributions"]
    ]
    assert [item.shap_value for item in result.shap_contributions] == pytest.approx(
        [item["shap_value"] for item in snapshot["shap_contributions"]], rel=1e-9
    )
