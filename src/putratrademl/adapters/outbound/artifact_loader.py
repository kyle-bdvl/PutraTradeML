"""Read model artifacts and dispatch them to the right outbound adapter."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from putratrademl.adapters.outbound.xgboost_predictor import XGBoostPredictor
from putratrademl.domain.errors import ModelLoadError
from putratrademl.domain.models import ModelManifest


def load_xgboost_predictor(
    manifest: ModelManifest, model_path: Path, manifest_path: Path
) -> XGBoostPredictor:
    """Load one XGBoost artifact and verify its feature order."""
    predictor = XGBoostPredictor(manifest, _estimator(model_path), model_path, manifest_path)
    booster_names = predictor.feature_names
    if booster_names and booster_names != list(manifest.feature_names):
        raise ModelLoadError(
            "Model feature names do not match manifest order: "
            f"model={booster_names}, manifest={list(manifest.feature_names)}"
        )
    return predictor


def _estimator(model_path: Path):
    from xgboost import XGBClassifier

    estimator = XGBClassifier()
    estimator.load_model(str(model_path))
    return estimator


ADAPTERS: dict[str, Callable[[ModelManifest, Path, Path], XGBoostPredictor]] = {
    "xgboost.XGBClassifier": load_xgboost_predictor,
}


def load_artifact(directory: Path) -> XGBoostPredictor:
    """Read one artifact directory and return the loaded predictor."""
    manifest_path = directory / "manifest.json"
    model_path = directory / "model.json"
    if not manifest_path.is_file():
        raise ModelLoadError(f"Missing {manifest_path.name}")
    if not model_path.is_file():
        raise ModelLoadError(f"Missing {model_path.name}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ModelManifest.from_dict(payload)
    try:
        loader = ADAPTERS[manifest.model_type]
    except KeyError:
        raise ModelLoadError(f"Unsupported model type: {manifest.model_type!r}") from None
    return loader(manifest, model_path, manifest_path)
