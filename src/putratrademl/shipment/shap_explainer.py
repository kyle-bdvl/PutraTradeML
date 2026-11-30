"""SHAP explanations for the predicted class of a model prediction."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from putratrademl.domain.models import (
    DEFAULT_SHAP_SCALE,
    FeatureContribution,
    PredictionResult,
)
from putratrademl.domain.ports import Predictor
from putratrademl.shipment.inference import predicted_class_index


def attach_shap(
    result: PredictionResult,
    model: Predictor,
    feature_values: dict[str, float],
) -> PredictionResult:
    """Attach predicted-class SHAP values to an existing prediction result."""
    manifest = model.manifest
    class_index = predicted_class_index(result, manifest)
    values, base_value = model.explain(feature_values, class_index)

    contributions: Sequence[FeatureContribution] = tuple(
        FeatureContribution(
            feature=name,
            feature_value=float(feature_values[name]),
            shap_value=float(value),
        )
        for name, value in zip(manifest.feature_names, values, strict=True)
    )
    scale = str(manifest.shap_config.get("scale", DEFAULT_SHAP_SCALE))

    return replace(
        result,
        shap_contributions=contributions,
        shap_base_value=base_value,
        shap_scale=scale,
    )


def predict_with_shap(
    model: Predictor,
    feature_values: dict[str, float],
    prediction_timestamp: str | None = None,
) -> PredictionResult:
    """Convenience wrapper: infer, then explain the exact same prediction."""
    from putratrademl.shipment.inference import predict

    result = predict(model, feature_values, prediction_timestamp)
    return attach_shap(result, model, feature_values)
