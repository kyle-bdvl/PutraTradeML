"""SHAP explanations for the predicted class of an XGBoost prediction."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import pandas as pd
from xgboost import DMatrix

from putratrademl.shipment.inference import predicted_class_index
from putratrademl.shipment.model_registry import LoadedModel
from putratrademl.shipment.schemas import FeatureContribution, ModelManifest, PredictionResult

DEFAULT_SHAP_SCALE = (
    "Raw class-margin contributions (log-odds-like). For the predicted class, "
    "base value + sum(feature contributions) = model margin; these are not "
    "probability percentage points."
)


class ShapError(RuntimeError):
    """SHAP computation failed; no explanation should be fabricated."""


def _extract_class_contributions(
    raw: np.ndarray, manifest: ModelManifest, class_index: int
) -> tuple[np.ndarray, float]:
    """Normalise native ``pred_contribs`` output to (n_features,) for one class."""
    n_features = len(manifest.feature_names)
    n_classes = len(manifest.class_mapping)

    if raw.ndim == 3 and raw.shape[1] == n_classes and raw.shape[2] == n_features + 1:
        # XGBoost 3.x multiclass: (samples, classes, features + 1).
        contributions = np.transpose(raw[:, :, :-1], (0, 2, 1))
        base_values = raw[:, :, -1]
    elif raw.ndim == 3 and raw.shape[1] == n_features + 1 and raw.shape[2] == n_classes:
        # Defensive fallback for alternative axis ordering.
        contributions = raw[:, :-1, :]
        base_values = raw[:, -1, :]
    else:
        raise ShapError(
            f"Unexpected pred_contribs shape {raw.shape}; expected "
            f"(1, {n_classes}, {n_features + 1})."
        )

    if raw.shape[0] < 1:
        raise ShapError("pred_contribs returned no rows.")

    values = np.asarray(contributions[0, :, class_index], dtype=float)
    if values.shape != (n_features,):
        raise ShapError(
            f"SHAP class slice has shape {values.shape}, expected ({n_features},)."
        )
    if not np.all(np.isfinite(values)):
        raise ShapError("SHAP returned non-finite contributions.")

    base_value = float(base_values[0, class_index])
    if not np.isfinite(base_value):
        raise ShapError("SHAP returned a non-finite base value.")
    return values, base_value


def attach_shap(
    result: PredictionResult,
    model: LoadedModel,
    feature_values: dict[str, float],
) -> PredictionResult:
    """Attach predicted-class SHAP values to an existing prediction result."""
    manifest = model.manifest
    class_index = predicted_class_index(result, manifest)
    frame = pd.DataFrame(
        [[feature_values[name] for name in manifest.feature_names]],
        columns=list(manifest.feature_names),
    )
    dmatrix = DMatrix(frame, feature_names=list(manifest.feature_names))

    try:
        raw = np.asarray(
            model.booster.predict(dmatrix, pred_contribs=True), dtype=float
        )
        values, base_value = _extract_class_contributions(raw, manifest, class_index)
    except Exception as exc:  # noqa: BLE001 - caller decides how to surface the error
        raise ShapError(f"SHAP computation failed: {exc}") from exc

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
    model: LoadedModel,
    feature_values: dict[str, float],
    prediction_timestamp: str | None = None,
) -> PredictionResult:
    """Convenience wrapper: infer, then explain the exact same prediction."""
    from putratrademl.shipment.inference import predict

    result = predict(model, feature_values, prediction_timestamp)
    return attach_shap(result, model, feature_values)
