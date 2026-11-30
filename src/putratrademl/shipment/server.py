"""Python gRPC inference service for the two PutraTrade XGBoost models."""

from __future__ import annotations

import argparse
import logging
import os
import signal
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

from putratrademl.domain.errors import (
    FeatureValidationError,
    InferenceError,
    ModelLoadError,
    ModelNotFoundError,
    ShapError,
)
from putratrademl.domain.models import ModelManifest
from putratrademl.proto import shipment_pb2, shipment_pb2_grpc
from putratrademl.services.feature_validator import validate_features
from putratrademl.shipment.inference import predict
from putratrademl.shipment.model_registry import ModelRegistry
from putratrademl.shipment.shap_explainer import attach_shap

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "artifacts"
SHIPMENT_SERVICE_NAME = shipment_pb2.DESCRIPTOR.services_by_name["ShipmentService"].full_name
HEALTH_SERVICE_NAME = health_pb2.DESCRIPTOR.services_by_name["Health"].full_name


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration sourced from environment variables."""

    host: str = field(default_factory=lambda: os.getenv("GRPC_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("GRPC_PORT", "50051")))
    artifact_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_ARTIFACT_DIR", str(DEFAULT_ARTIFACT_DIR))
        )
    )
    max_workers: int = field(default_factory=lambda: int(os.getenv("GRPC_MAX_WORKERS", "10")))
    enable_reflection: bool = field(
        default_factory=lambda: _env_bool("GRPC_ENABLE_REFLECTION", True)
    )


class ShipmentServicer(shipment_pb2_grpc.ShipmentServiceServicer):
    """Implements model discovery and prediction over the protobuf contract."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    @staticmethod
    def _build_model_info(manifest: ModelManifest) -> shipment_pb2.ModelInfo:
        """Build the shared discovery payload from a model manifest."""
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

    def ListModels(
        self,
        request: shipment_pb2.ListModelRequest,
        context: grpc.ServicerContext,
    ) -> shipment_pb2.ListModelResponse:
        """Return only the tickers of the currently loaded models."""
        tickers = list(self.registry.available_tickers())
        logger.info("ListModels count=%d tickers=%s", len(tickers), tickers)
        return shipment_pb2.ListModelResponse(tickers=tickers)

    def GetModelInfo(
        self,
        request: shipment_pb2.GetModelInfoRequest,
        context: grpc.ServicerContext,
    ) -> shipment_pb2.ModelInfo:
        ticker = request.ticker.strip()
        if not ticker:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "ticker must not be empty")
        try:
            model = self.registry.get(ticker)
        except ModelNotFoundError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except ModelLoadError as exc:
            context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))

        manifest = model.manifest
        logger.info("GetModelInfo ticker=%s version=%s", ticker, manifest.model_version)
        return self._build_model_info(manifest)

    def Predict(
        self,
        request: shipment_pb2.PredictRequest,
        context: grpc.ServicerContext,
    ) -> shipment_pb2.PredictResponse:
        ticker = request.ticker.strip()
        if not ticker:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "ticker must not be empty")

        try:
            model = self.registry.get(ticker)
        except ModelNotFoundError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except ModelLoadError as exc:
            context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))

        try:
            validated = validate_features(
                [(item.name, item.value) for item in request.features],
                model.manifest,
            )
        except FeatureValidationError as exc:
            detail = f" ({', '.join(exc.details)})" if exc.details else ""
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"{exc.code}: {exc.message}{detail}",
            )

        try:
            result = predict(model, validated, request.prediction_timestamp or None)
            result = attach_shap(result, model, validated)
        except InferenceError as exc:
            logger.exception("Inference failed ticker=%s", ticker)
            context.abort(grpc.StatusCode.INTERNAL, f"INFERENCE_ERROR: {exc}")
        except ShapError as exc:
            logger.exception("SHAP failed ticker=%s", ticker)
            context.abort(grpc.StatusCode.INTERNAL, f"SHAP_ERROR: {exc}")
        except Exception as exc:  # noqa: BLE001 - never leak a traceback to the client
            logger.exception("Unhandled prediction failure ticker=%s", ticker)
            context.abort(grpc.StatusCode.INTERNAL, f"PREDICTION_ERROR: {exc}")

        logger.info(
            "Predict ticker=%s predicted=%s policy=%s probabilities=%s",
            result.ticker,
            result.predicted_label,
            result.prediction_policy,
            {
                label: round(value, 6) for label, value in result.probabilities.items()
            },
        )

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


def build_server(
    config: ServerConfig | None = None,
    registry: ModelRegistry | None = None,
) -> tuple[grpc.Server, int, ModelRegistry]:
    """Create a configured (not yet started) gRPC server.

    Returns the server, the actually bound port (port 0 is allowed in tests),
    and the registry so callers can inspect readiness.
    """
    config = config or ServerConfig()
    registry = registry or ModelRegistry(config.artifact_dir)
    if not registry.available_tickers():
        registry.load()

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=config.max_workers)
    )

    shipment_pb2_grpc.add_ShipmentServiceServicer_to_server(
        ShipmentServicer(registry), server
    )

    health_servicer = health.HealthServicer()
    status = (
        health_pb2.HealthCheckResponse.SERVING
        if registry.is_ready()
        else health_pb2.HealthCheckResponse.NOT_SERVING
    )
    health_servicer.set("", status)
    health_servicer.set(SHIPMENT_SERVICE_NAME, status)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    if config.enable_reflection:
        reflection.enable_server_reflection(
            (SHIPMENT_SERVICE_NAME, HEALTH_SERVICE_NAME, reflection.SERVICE_NAME),
            server,
        )

    bound_port = server.add_insecure_port(f"{config.host}:{config.port}")
    if bound_port == 0:
        raise RuntimeError(f"Failed to bind {config.host}:{config.port}")
    logger.info(
        "gRPC server configured host=%s port=%d models=%s ready=%s reflection=%s",
        config.host,
        bound_port,
        list(registry.available_tickers()),
        registry.is_ready(),
        config.enable_reflection,
    )
    return server, bound_port, registry


def serve(config: ServerConfig | None = None) -> None:
    """Start the service and block until terminated."""
    server, bound_port, _ = build_server(config)

    def shutdown(signum: int, _frame: object) -> None:
        logger.info("Received signal=%s; stopping gRPC server", signum)
        server.stop(grace=5).wait(timeout=5)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    server.start()
    logger.info("gRPC server serving on port=%d", bound_port)
    server.wait_for_termination()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    configure_logging()
    defaults = ServerConfig()
    parser = argparse.ArgumentParser(description="PutraTradeML shipment gRPC server")
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument("--artifact-dir", type=Path, default=defaults.artifact_dir)
    parser.add_argument("--max-workers", type=int, default=defaults.max_workers)
    parser.add_argument("--no-reflection", action="store_true")
    args = parser.parse_args(argv)

    config = ServerConfig(
        host=args.host,
        port=args.port,
        artifact_dir=args.artifact_dir,
        max_workers=args.max_workers,
        enable_reflection=defaults.enable_reflection and not args.no_reflection,
    )
    serve(config)


if __name__ == "__main__":
    main()
