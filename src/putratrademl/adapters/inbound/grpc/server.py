"""gRPC server bootstrap: health, reflection and service registration."""

from __future__ import annotations

import logging
import signal
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

from putratrademl.adapters.inbound.grpc.servicer import ShipmentServicer
from putratrademl.adapters.outbound.registry import ModelRegistry
from putratrademl.config import ServerConfig
from putratrademl.proto import shipment_pb2, shipment_pb2_grpc

logger = logging.getLogger(__name__)

SHIPMENT_SERVICE_NAME = shipment_pb2.DESCRIPTOR.services_by_name["ShipmentService"].full_name
HEALTH_SERVICE_NAME = health_pb2.DESCRIPTOR.services_by_name["Health"].full_name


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

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=config.max_workers))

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
