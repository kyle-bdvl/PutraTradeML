"""Domain <-> protobuf mapping for the gRPC adapter."""

from __future__ import annotations

from collections.abc import Sequence

from putratrademl.domain.models import ModelManifest, PredictionResult
from putratrademl.proto import shipment_pb2


def to_model_info(manifest: ModelManifest) -> shipment_pb2.ModelInfo:
    return shipment_pb2.ModelInfo(
        ticker=manifest.ticker,
        model_name=manifest.model_name,
        model_version=manifest.model_version,
        model_type=manifest.model_type,
        prediction_horizon=manifest.prediction_horizon,
        class_labels=[shipment_pb2.ClassLabel.Value(label) for label in manifest.class_labels],
        feature_names=list(manifest.feature_names),
        expected_feature_count=len(manifest.feature_names),
        training_data_cutoff=manifest.training_data_cutoff,
        training_timestamp=manifest.training_timestamp,
        available=True,
        prediction_policy=manifest.prediction_policy,
    )


def features_from_request(request: shipment_pb2.PredictRequest) -> Sequence[tuple[str, float]]:
    """Keep duplicates visible so the validator can reject them."""
    return [(item.name, item.value) for item in request.features]


def to_predict_response(result: PredictionResult) -> shipment_pb2.PredictResponse:
    return shipment_pb2.PredictResponse(
        ticker=result.ticker,
        prediction=shipment_pb2.ClassLabel.Value(result.predicted_label),
        predicted_label=result.predicted_label,
        probabilities=[
            shipment_pb2.ClassProbability(
                label=shipment_pb2.ClassLabel.Value(label), probability=value
            )
            for label, value in result.probabilities.items()
        ],
        model=shipment_pb2.ModelReference(
            name=result.model_name,
            version=result.model_version,
            prediction_horizon=result.prediction_horizon,
        ),
        explanation=shipment_pb2.PredictionExplanation(
            predicted_class_shap=[
                shipment_pb2.FeatureContribution(
                    feature=item.feature,
                    feature_value=item.feature_value,
                    shap_value=item.shap_value,
                )
                for item in result.shap_contributions
            ],
            feature_values=result.feature_values,
            shap_scale=result.shap_scale,
            shap_base_value=result.shap_base_value,
        ),
        metadata=shipment_pb2.PredictionMetadata(
            prediction_timestamp=result.prediction_timestamp,
            experimental=result.experimental,
            prediction_policy=result.prediction_policy,
        ),
    )
