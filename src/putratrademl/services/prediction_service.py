"""Single orchestration path for model discovery and prediction."""

from __future__ import annotations

from datetime import datetime, timezone

from putratrademl.domain.models import (
    DEFAULT_SHAP_SCALE,
    FeatureContribution,
    FeatureInput,
    ModelManifest,
    PredictionResult,
)
from putratrademl.domain.ports import ModelCatalog, Predictor
from putratrademl.domain.policies import select_class
from putratrademl.services.feature_validator import validate_features


class PredictionService:
    """Validate, infer, explain and build one prediction result."""

    def __init__(self, catalog: ModelCatalog) -> None:
        self._catalog = catalog

    def get_model(self, ticker: str) -> Predictor:
        return self._catalog.get(ticker)

    def model_info(self, ticker: str) -> ModelManifest:
        return self.get_model(ticker).manifest

    def list_tickers(self) -> list[str]:
        return list(self._catalog.available_tickers())

    def list_models(self) -> list[str]:
        return list(self._catalog.available_tickers())

    def is_ready(self) -> bool:
        return self._catalog.is_ready()

    def errors(self) -> dict[str, str]:
        return dict(self._catalog.errors())

    def predict(
        self,
        ticker: str,
        features: FeatureInput,
        *,
        now: str | None = None,
    ) -> PredictionResult:
        model = self._catalog.get(ticker)
        manifest = model.manifest
        values = validate_features(features, manifest)

        proba = model.predict_proba(values)
        class_index = select_class(proba, manifest)
        contributions, base_value = model.explain(values, class_index)

        return PredictionResult(
            ticker=manifest.ticker,
            predicted_label=manifest.index_to_label[class_index],
            probabilities={
                label: float(proba[index])
                for index, label in manifest.index_to_label.items()
            },
            feature_values=dict(values),
            shap_contributions=tuple(
                FeatureContribution(
                    feature=name,
                    feature_value=float(values[name]),
                    shap_value=float(value),
                )
                for name, value in zip(manifest.feature_names, contributions, strict=True)
            ),
            shap_base_value=float(base_value),
            shap_scale=str(manifest.shap_config.get("scale", DEFAULT_SHAP_SCALE)),
            prediction_timestamp=now or datetime.now(timezone.utc).isoformat(),
            prediction_policy=manifest.prediction_policy,
            model_name=manifest.model_name,
            model_version=manifest.model_version,
            prediction_horizon=manifest.prediction_horizon,
        )
