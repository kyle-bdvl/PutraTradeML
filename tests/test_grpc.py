"""In-process gRPC integration tests (reflection, health, both RPCs)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection_pb2, reflection_pb2_grpc

from putratrademl.adapters.inbound.grpc.server import build_server
from putratrademl.cli import build_service
from putratrademl.config import ServerConfig
from putratrademl.proto import shipment_pb2, shipment_pb2_grpc

CASES = [
    ("1155.KL", "maybank"),
    ("0097.KL", "vitrox"),
]


@pytest.fixture(scope="module")
def channel(artifact_dir: Path) -> Iterator[grpc.Channel]:
    config = ServerConfig(
        host="127.0.0.1",
        port=0,
        artifact_dir=artifact_dir,
        enable_reflection=True,
    )
    service = build_service(config)
    server, port, built_service = build_server(config, service)
    assert built_service is service
    server.start()
    with grpc.insecure_channel(f"127.0.0.1:{port}") as open_channel:
        yield open_channel
    server.stop(0).wait(timeout=5)


@pytest.fixture(scope="module")
def stub(channel: grpc.Channel) -> shipment_pb2_grpc.ShipmentServiceStub:
    return shipment_pb2_grpc.ShipmentServiceStub(channel)


@pytest.mark.parametrize(("ticker", "_slug"), CASES)
def test_get_model_info(stub: shipment_pb2_grpc.ShipmentServiceStub, ticker: str, _slug: str) -> None:
    info = stub.GetModelInfo(shipment_pb2.GetModelInfoRequest(ticker=ticker))
    assert info.ticker == ticker
    assert info.available
    assert info.expected_feature_count == len(info.feature_names)
    assert info.expected_feature_count == 12
    assert info.prediction_horizon == 5
    assert {shipment_pb2.ClassLabel.Name(value) for value in info.class_labels} == {
        "STILL",
        "UP",
        "DOWN",
    }
    assert info.training_data_cutoff
    assert info.training_timestamp


def test_list_models(stub: shipment_pb2_grpc.ShipmentServiceStub) -> None:
    response = stub.ListModels(shipment_pb2.ListModelRequest())
    assert list(response.tickers) == ["0097.KL", "1155.KL"]


@pytest.mark.parametrize(("ticker", "slug"), CASES)
def test_predict(
    stub: shipment_pb2_grpc.ShipmentServiceStub,
    example_features: dict[str, dict[str, float]],
    ticker: str,
    slug: str,
) -> None:
    request = shipment_pb2.PredictRequest(
        ticker=ticker,
        features=[
            shipment_pb2.NamedFeature(name=name, value=value)
            for name, value in example_features[slug].items()
        ],
    )
    response = stub.Predict(request)

    assert response.ticker == ticker
    assert shipment_pb2.ClassLabel.Name(response.prediction) in {"STILL", "UP", "DOWN"}
    assert {item.label for item in response.probabilities} == {
        shipment_pb2.ClassLabel.Value("STILL"),
        shipment_pb2.ClassLabel.Value("UP"),
        shipment_pb2.ClassLabel.Value("DOWN"),
    }
    assert sum(item.probability for item in response.probabilities) == pytest.approx(1.0, abs=1e-6)
    assert len(response.explanation.predicted_class_shap) == 12
    assert response.explanation.feature_values == pytest.approx(example_features[slug])
    assert response.metadata.experimental
    assert response.metadata.prediction_timestamp
    assert response.model.version


def test_invalid_requests_return_errors(stub: shipment_pb2_grpc.ShipmentServiceStub) -> None:
    with pytest.raises(grpc.RpcError) as exc:
        stub.GetModelInfo(shipment_pb2.GetModelInfoRequest(ticker="0001.KL"))
    assert exc.value.code() == grpc.StatusCode.NOT_FOUND

    with pytest.raises(grpc.RpcError) as exc:
        stub.Predict(shipment_pb2.PredictRequest(ticker="1155.KL", features=[]))
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "MISSING_FEATURE" in exc.value.details()

    request = shipment_pb2.PredictRequest(
        ticker="0097.KL",
        features=[
            shipment_pb2.NamedFeature(name="rsi_14", value=float("nan")),
        ],
    )
    with pytest.raises(grpc.RpcError) as exc:
        stub.Predict(request)
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "INVALID_NUMERIC_VALUE" in exc.value.details()


def test_health_reports_ready(channel: grpc.Channel) -> None:
    health_stub = health_pb2_grpc.HealthStub(channel)
    response = health_stub.Check(health_pb2.HealthCheckRequest(service=""))
    assert response.status == health_pb2.HealthCheckResponse.SERVING

    response = health_stub.Check(
        health_pb2.HealthCheckRequest(service="putratrademl.shipment.ShipmentService")
    )
    assert response.status == health_pb2.HealthCheckResponse.SERVING


def test_reflection_lists_shipment_and_health(channel: grpc.Channel) -> None:
    reflection_stub = reflection_pb2_grpc.ServerReflectionStub(channel)
    responses = reflection_stub.ServerReflectionInfo(
        iter([reflection_pb2.ServerReflectionRequest(list_services="")])
    )
    services = {item.name for item in next(responses).list_services_response.service}
    assert "putratrademl.shipment.ShipmentService" in services
    assert "grpc.health.v1.Health" in services
