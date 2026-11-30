# Code templates for the target layout

These are shapes, not drop-in files. Move the existing logic into them rather than rewriting it.

## domain/ports.py

```python
from __future__ import annotations
from collections.abc import Mapping
from typing import Protocol

import numpy as np

from putratrademl.domain.models import ModelManifest


class Predictor(Protocol):
    """What the service needs from any model backend."""

    manifest: ModelManifest

    def predict_proba(self, values: Mapping[str, float]) -> np.ndarray:
        """Class probabilities, shape (n_classes,), ordered by class index."""

    def explain(
        self, values: Mapping[str, float], class_index: int
    ) -> tuple[np.ndarray, float]:
        """Per-feature contributions for one class (ordered like manifest.feature_names) and the base value."""
```

## adapters/outbound/xgboost_predictor.py

```python
class XGBoostPredictor:
    """Adapts xgboost.XGBClassifier / Booster to the Predictor port."""

    def __init__(self, manifest: ModelManifest, estimator: XGBClassifier) -> None:
        self.manifest = manifest
        self._estimator = estimator

    def predict_proba(self, values):
        # moved from inference.predict(): build DataFrame in manifest order, call predict_proba,
        # reshape(-1), check shape == (len(class_mapping),), check np.isfinite, wrap failures in InferenceError
        ...

    def explain(self, values, class_index):
        # moved from shap_explainer.attach_shap(): DMatrix(frame, feature_names=...),
        # self._estimator.get_booster().predict(dmatrix, pred_contribs=True),
        # _extract_class_contributions(raw, self.manifest, class_index), wrap failures in ShapError
        ...
```

`_extract_class_contributions` moves in unchanged as a module-level helper.

Loading (`artifact_loader.py`) returns an `XGBoostPredictor`; the feature-name-order check against the booster stays there and raises `ModelLoadError`. If `manifest.model_type` is not `xgboost.XGBClassifier`, raise `ModelLoadError`. That is the future extension point for other adapters:

```python
ADAPTERS = {"xgboost.XGBClassifier": load_xgboost_predictor}
```

## domain/policies.py

```python
class PredictionPolicy(Protocol):
    def select(self, proba: np.ndarray, manifest: ModelManifest) -> int: ...


class ArgmaxPolicy:
    def select(self, proba, manifest):
        return int(np.argmax(proba))


class DirectionalConfidencePolicy:
    def select(self, proba, manifest):
        # moved verbatim from inference._predicted_index
        ...


POLICIES: dict[str, PredictionPolicy] = {
    "argmax": ArgmaxPolicy(),
    "directional_confidence_threshold": DirectionalConfidencePolicy(),
}

def select_class(proba, manifest) -> int:
    try:
        policy = POLICIES[manifest.prediction_policy]
    except KeyError:
        raise InferenceError(f"Unknown prediction policy: {manifest.prediction_policy!r}") from None
    return policy.select(proba, manifest)
```

## services/prediction_service.py

```python
class PredictionService:
    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    def get_model(self, ticker: str) -> Predictor:
        return self._registry.get(ticker)

    def predict(self, ticker, features, prediction_timestamp=None) -> PredictionResult:
        model = self._registry.get(ticker)
        manifest = model.manifest
        values = validate_features(features, manifest)
        proba = model.predict_proba(values)
        index = select_class(proba, manifest)
        contribs, base = model.explain(values, index)

        return PredictionResult(
            ticker=manifest.ticker,
            predicted_label=manifest.index_to_label[index],
            probabilities={label: float(proba[i]) for i, label in manifest.index_to_label.items()},
            feature_values=dict(values),
            shap_contributions=tuple(
                FeatureContribution(feature=n, feature_value=float(values[n]), shap_value=float(v))
                for n, v in zip(manifest.feature_names, contribs, strict=True)
            ),
            shap_base_value=base,
            shap_scale=str(manifest.shap_config.get("scale", DEFAULT_SHAP_SCALE)),
            prediction_timestamp=prediction_timestamp or datetime.now(timezone.utc).isoformat(),
            prediction_policy=manifest.prediction_policy,
            model_name=manifest.model_name,
            model_version=manifest.model_version,
            prediction_horizon=manifest.prediction_horizon,
        )
```

Move `DEFAULT_SHAP_SCALE` into `domain/models.py` (or `domain/constants.py`) so the service does not import an adapter.

## adapters/inbound/grpc/error_mapping.py

```python
_STATUS: dict[type[Exception], grpc.StatusCode] = {
    ModelNotFoundError: grpc.StatusCode.NOT_FOUND,
    ModelLoadError: grpc.StatusCode.UNAVAILABLE,
    FeatureValidationError: grpc.StatusCode.INVALID_ARGUMENT,
    InferenceError: grpc.StatusCode.INTERNAL,
    ShapError: grpc.StatusCode.INTERNAL,
}

def _message(exc: Exception) -> str:
    if isinstance(exc, FeatureValidationError):
        detail = f" ({', '.join(exc.details)})" if exc.details else ""
        return f"{exc.code}: {exc.message}{detail}"
    if isinstance(exc, InferenceError):
        return f"INFERENCE_ERROR: {exc}"
    if isinstance(exc, ShapError):
        return f"SHAP_ERROR: {exc}"
    return str(exc)

def abort_with(context: grpc.ServicerContext, exc: Exception) -> NoReturn:
    for exc_type, code in _STATUS.items():
        if isinstance(exc, exc_type):
            context.abort(code, _message(exc))
    context.abort(grpc.StatusCode.INTERNAL, f"PREDICTION_ERROR: {exc}")
```

Careful: `context.abort` raises. Never wrap the `abort_with` call itself in a broad `except Exception`.

Servicer `Predict` shape:

```python
def Predict(self, request, context):
    ticker = request.ticker.strip()
    if not ticker:
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, "ticker must not be empty")
    try:
        result = self._service.predict(
            ticker, features_from_request(request), request.prediction_timestamp or None
        )
    except Exception as exc:  # noqa: BLE001 - mapped to a gRPC status below
        logger.exception("Predict failed ticker=%s", ticker)
        abort_with(context, exc)
    logger.info("Predict ticker=%s predicted=%s ...", ...)
    return to_predict_response(result)
```

(`logger.exception` was only called for inference, SHAP and unhandled errors before, not for not-found or validation errors. If you want identical logging, log inside `abort_with` only for the `INTERNAL` branch.)

## adapters/outbound/registry.py: slug rule

```python
def slugify(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())
```