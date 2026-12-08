"""XGBoost adapter implementing the domain Predictor port."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import DMatrix, XGBClassifier

from putratrademl.domain.errors import InferenceError, ModelLoadError, ShapError
from putratrademl.domain.models import ModelManifest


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


class XGBoostPredictor:
    """Adapts xgboost.XGBClassifier / Booster to the Predictor port."""

    def __init__(
        self,
        manifest: ModelManifest,
        estimator: XGBClassifier,
        model_path: Path | None = None,
        manifest_path: Path | None = None,
    ) -> None:
        self.manifest = manifest
        self._estimator = estimator
        self.model_path = model_path
        self.manifest_path = manifest_path

    @classmethod
    def from_artifact(cls, directory: Path, manifest: ModelManifest) -> "XGBoostPredictor":
        """Load one XGBoost artifact and verify it against the manifest."""
        if manifest.model_type != "xgboost.XGBClassifier":
            raise ModelLoadError(f"Unsupported model type: {manifest.model_type!r}")

        model_path = directory / "model.json"
        manifest_path = directory / "manifest.json"
        if not model_path.is_file():
            raise ModelLoadError(f"Missing {model_path.name}")

        estimator = XGBClassifier()
        try:
            estimator.load_model(str(model_path))
        except Exception as exc:  # noqa: BLE001 - surfaced as an unavailable artifact
            raise ModelLoadError(
                f"Failed to load XGBoost model {model_path}: {exc}"
            ) from exc

        predictor = cls(manifest, estimator, model_path, manifest_path)
        booster_names = predictor.feature_names
        if booster_names and booster_names != list(manifest.feature_names):
            raise ModelLoadError(
                "Model feature names do not match manifest order: "
                f"model={booster_names}, manifest={list(manifest.feature_names)}"
            )
        return predictor

    @property
    def feature_names(self) -> list[str]:
        return list(self._estimator.get_booster().feature_names or [])

    def _frame(self, values: Mapping[str, float]) -> pd.DataFrame:
        names = list(self.manifest.feature_names)
        return pd.DataFrame([[float(values[name]) for name in names]], columns=names)

    def predict_proba(self, values: Mapping[str, float]) -> np.ndarray:
        """Build the frame in manifest order and return validated probabilities."""
        try:
            raw_proba = self._estimator.predict_proba(self._frame(values))
        except Exception as exc:  # noqa: BLE001 - transport layer maps this to INTERNAL
            raise InferenceError(f"XGBoost inference failed: {exc}") from exc

        proba = np.asarray(raw_proba, dtype=float).reshape(-1)
        if proba.shape != (len(self.manifest.class_mapping),):
            raise InferenceError(
                f"Expected {len(self.manifest.class_mapping)} class probabilities, got shape {proba.shape}"
            )
        if not np.all(np.isfinite(proba)):
            raise InferenceError("Model returned non-finite class probabilities.")
        return proba

    def raw_contributions(self, values: Mapping[str, float]) -> np.ndarray:
        """Native ``pred_contribs`` output, exposed for direct verification."""
        frame = self._frame(values)
        dmatrix = DMatrix(frame, feature_names=list(self.manifest.feature_names))
        return np.asarray(
            self._estimator.get_booster().predict(dmatrix, pred_contribs=True), dtype=float
        )

    def explain(
        self, values: Mapping[str, float], class_index: int
    ) -> tuple[np.ndarray, float]:
        """Return per-feature contributions and the base value for one class."""
        try:
            raw = self.raw_contributions(values)
            return _extract_class_contributions(raw, self.manifest, class_index)
        except Exception as exc:  # noqa: BLE001 - caller decides how to surface the error
            raise ShapError(f"SHAP computation failed: {exc}") from exc
