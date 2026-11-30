"""Transport-independent model inference and decision policies."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping

import numpy as np
import pandas as pd

from putratrademl.shipment.model_registry import LoadedModel
from putratrademl.shipment.schemas import ModelManifest, PredictionResult


class InferenceError(RuntimeError):
    """Model inference or policy application failed."""


def _predicted_index(proba: np.ndarray, manifest: ModelManifest) -> int:
    """Apply the model's selected prediction policy to its class probabilities."""
    class_index = manifest.class_mapping
    policy = manifest.prediction_policy

    if policy == "argmax":
        return int(np.argmax(proba))

    if policy == "directional_confidence_threshold":
        threshold = manifest.confidence_threshold
        if threshold is None:
            raise InferenceError(
                "directional_confidence_threshold policy requires confidence_threshold"
            )
        p_up = float(proba[class_index["UP"]])
        p_down = float(proba[class_index["DOWN"]])
        if p_up >= threshold and p_up > p_down:
            return class_index["UP"]
        if p_down >= threshold and p_down > p_up:
            return class_index["DOWN"]
        return class_index["STILL"]

    raise InferenceError(f"Unknown prediction policy: {policy!r}")


def predict(
    model: LoadedModel,
    feature_values: Mapping[str, float],
    prediction_timestamp: str | None = None,
) -> PredictionResult:
    """Run one prediction using values already validated against the manifest."""
    manifest = model.manifest
    ordered_values = [float(feature_values[name]) for name in manifest.feature_names]
    frame = pd.DataFrame([ordered_values], columns=list(manifest.feature_names))

    try:
        raw_proba = model.estimator.predict_proba(frame)
    except Exception as exc:  # noqa: BLE001 - transport layer maps this to INTERNAL
        raise InferenceError(f"XGBoost inference failed: {exc}") from exc

    proba = np.asarray(raw_proba, dtype=float).reshape(-1)
    if proba.shape != (len(manifest.class_mapping),):
        raise InferenceError(
            f"Expected {len(manifest.class_mapping)} class probabilities, got shape {proba.shape}"
        )
    if not np.all(np.isfinite(proba)):
        raise InferenceError("Model returned non-finite class probabilities.")

    predicted_index = _predicted_index(proba, manifest)
    probabilities = {
        label: float(proba[index]) for index, label in manifest.index_to_label.items()
    }
    predicted_label = manifest.index_to_label[predicted_index]

    timestamp = prediction_timestamp or datetime.now(timezone.utc).isoformat()

    return PredictionResult(
        ticker=manifest.ticker,
        predicted_label=predicted_label,
        probabilities=probabilities,
        feature_values=dict(feature_values),
        shap_contributions=(),  # populated by shap_explainer.attach_shap
        shap_base_value=0.0,
        shap_scale="",
        prediction_timestamp=timestamp,
        prediction_policy=manifest.prediction_policy,
        model_name=manifest.model_name,
        model_version=manifest.model_version,
        prediction_horizon=manifest.prediction_horizon,
    )


def predicted_class_index(result: PredictionResult, manifest: ModelManifest) -> int:
    """Return the integer class index for a completed prediction."""
    try:
        return manifest.class_mapping[result.predicted_label]
    except KeyError as exc:
        raise InferenceError(
            f"Predicted label {result.predicted_label!r} is not in the manifest class mapping."
        ) from exc
