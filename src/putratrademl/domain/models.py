"""Typed configuration and result schemas for the shipment service."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from putratrademl.domain.errors import ManifestError

FeatureInput = Mapping[str, Any] | Sequence[tuple[str, Any]]

DEFAULT_SHAP_SCALE = (
    "Raw class-margin contributions (log-odds-like). For the predicted class, "
    "base value + sum(feature contributions) = model margin; these are not "
    "probability percentage points."
)


@dataclass(frozen=True)
class ModelManifest:
    """Source of truth for a single ticker's model artifact."""

    ticker: str
    model_name: str
    model_version: str
    model_type: str
    feature_names: tuple[str, ...]
    class_mapping: dict[str, int]
    prediction_horizon: int
    prediction_policy: str
    hyperparameters: dict[str, Any]
    training_data_start: str
    training_data_end: str
    training_data_cutoff: str
    training_timestamp: str
    model_artifact_format: str
    shap_config: dict[str, Any]
    confidence_threshold: float | None = None
    secondary_prediction_policy: dict[str, Any] | None = None
    label_thresholds: dict[str, float] = field(default_factory=dict)
    stock_name: str | None = None
    training_rows: int | None = None
    training_class_distribution: dict[str, float] = field(default_factory=dict)
    historical_evaluation_reference: str | None = None

    @property
    def class_labels(self) -> tuple[str, ...]:
        """Class labels ordered by their integer model index."""
        ordered = [""] * len(self.class_mapping)
        for label, index in self.class_mapping.items():
            if not 0 <= index < len(ordered):
                raise ManifestError(f"Class index {index} for {label!r} is out of range.")
            if ordered[index]:
                raise ManifestError(f"Duplicate class index {index} in manifest.")
            ordered[index] = label
        return tuple(ordered)

    @property
    def index_to_label(self) -> dict[int, str]:
        return {index: label for label, index in self.class_mapping.items()}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelManifest":
        required = (
            "ticker",
            "model_name",
            "model_version",
            "model_type",
            "feature_names",
            "class_mapping",
            "prediction_horizon",
            "prediction_policy",
            "hyperparameters",
            "training_data_start",
            "training_data_end",
            "training_data_cutoff",
            "training_timestamp",
            "model_artifact_format",
            "shap_config",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ManifestError(f"Manifest missing required keys: {', '.join(missing)}")

        feature_names = tuple(payload["feature_names"])
        if not feature_names or any(not isinstance(name, str) or not name for name in feature_names):
            raise ManifestError("feature_names must be a non-empty list of non-empty strings.")
        if len(set(feature_names)) != len(feature_names):
            raise ManifestError("feature_names contains duplicates.")

        class_mapping = dict(payload["class_mapping"])
        expected_labels = {"STILL", "UP", "DOWN"}
        if set(class_mapping) != expected_labels:
            raise ManifestError(
                f"class_mapping must contain exactly {sorted(expected_labels)}, got {sorted(class_mapping)}."
            )
        if sorted(class_mapping.values()) != [0, 1, 2]:
            raise ManifestError("class_mapping values must be exactly 0, 1 and 2.")

        horizon = int(payload["prediction_horizon"])
        if horizon <= 0:
            raise ManifestError("prediction_horizon must be positive.")

        return cls(
            ticker=str(payload["ticker"]),
            model_name=str(payload["model_name"]),
            model_version=str(payload["model_version"]),
            model_type=str(payload["model_type"]),
            feature_names=feature_names,
            class_mapping=class_mapping,
            prediction_horizon=horizon,
            prediction_policy=str(payload["prediction_policy"]),
            hyperparameters=dict(payload["hyperparameters"]),
            training_data_start=str(payload["training_data_start"]),
            training_data_end=str(payload["training_data_end"]),
            training_data_cutoff=str(payload["training_data_cutoff"]),
            training_timestamp=str(payload["training_timestamp"]),
            model_artifact_format=str(payload["model_artifact_format"]),
            shap_config=dict(payload["shap_config"]),
            confidence_threshold=(
                None
                if payload.get("confidence_threshold") is None
                else float(payload["confidence_threshold"])
            ),
            secondary_prediction_policy=(
                None
                if payload.get("secondary_prediction_policy") is None
                else dict(payload["secondary_prediction_policy"])
            ),
            label_thresholds=dict(payload.get("label_thresholds", {})),
            stock_name=(
                None if payload.get("stock_name") is None else str(payload["stock_name"])
            ),
            training_rows=(
                None if payload.get("training_rows") is None else int(payload["training_rows"])
            ),
            training_class_distribution=dict(payload.get("training_class_distribution", {})),
            historical_evaluation_reference=(
                None
                if payload.get("historical_evaluation_reference") is None
                else str(payload["historical_evaluation_reference"])
            ),
        )


@dataclass(frozen=True)
class FeatureContribution:
    """SHAP contribution for one feature to the predicted class."""

    feature: str
    feature_value: float
    shap_value: float


@dataclass(frozen=True)
class PredictionResult:
    """Transport-independent prediction output."""

    ticker: str
    predicted_label: str
    probabilities: dict[str, float]
    feature_values: dict[str, float]
    shap_contributions: Sequence[FeatureContribution]
    shap_base_value: float
    shap_scale: str
    prediction_timestamp: str
    prediction_policy: str
    model_name: str
    model_version: str
    prediction_horizon: int
    experimental: bool = True
