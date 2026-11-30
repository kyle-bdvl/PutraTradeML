"""Thin gRPC servicer delegating to the application service."""

from __future__ import annotations

import logging

import grpc

from putratrademl.adapters.inbound.grpc.error_mapping import abort_with
from putratrademl.adapters.inbound.grpc.mappers import (
    features_from_request,
    to_model_info,
    to_predict_response,
)
from putratrademl.adapters.outbound.registry import ModelRegistry
from putratrademl.domain.errors import (
    FeatureValidationError,
    ModelLoadError,
    ModelNotFoundError,
)
from putratrademl.proto import shipment_pb2, shipment_pb2_grpc
from putratrademl.services.prediction_service import PredictionService

logger = logging.getLogger(__name__)


class ShipmentServicer(shipment_pb2_grpc.ShipmentServiceServicer):
    """Implements model discovery and prediction over the protobuf contract."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self._service = PredictionService(registry)

    def ListModels(
        self,
        request: shipment_pb2.ListModelRequest,
        context: grpc.ServicerContext,
    ) -> shipment_pb2.ListModelResponse:
        tickers = self._service.list_tickers()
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
            model = self._service.get_model(ticker)
        except Exception as exc:  # noqa: BLE001 - mapped to a gRPC status below
            abort_with(context, exc)

        manifest = model.manifest
        logger.info("GetModelInfo ticker=%s version=%s", ticker, manifest.model_version)
        return to_model_info(manifest)

    def Predict(
        self,
        request: shipment_pb2.PredictRequest,
        context: grpc.ServicerContext,
    ) -> shipment_pb2.PredictResponse:
        ticker = request.ticker.strip()
        if not ticker:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "ticker must not be empty")

        try:
            result = self._service.predict(
                ticker,
                features_from_request(request),
                now=request.prediction_timestamp or None,
            )
        except Exception as exc:  # noqa: BLE001 - mapped to a gRPC status below
            if not isinstance(
                exc, (FeatureValidationError, ModelNotFoundError, ModelLoadError)
            ):
                logger.exception("Predict failed ticker=%s", ticker)
            abort_with(context, exc)

        logger.info(
            "Predict ticker=%s predicted=%s policy=%s probabilities=%s",
            result.ticker,
            result.predicted_label,
            result.prediction_policy,
            {label: round(value, 6) for label, value in result.probabilities.items()},
        )
        return to_predict_response(result)
