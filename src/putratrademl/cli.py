"""Composition root: wire the outbound and inbound adapters together."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from putratrademl.adapters.inbound.grpc.server import serve
from putratrademl.adapters.outbound.registry import ModelRegistry
from putratrademl.adapters.outbound.xgboost_predictor import XGBoostPredictor
from putratrademl.config import ServerConfig
from putratrademl.services.prediction_service import PredictionService


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )


def build_service(config: ServerConfig) -> PredictionService:
    """Load the catalog and return the single application service."""
    registry = ModelRegistry(config.artifact_dir, XGBoostPredictor.from_artifact)
    registry.load()
    return PredictionService(registry)


def main(argv: list[str] | None = None) -> None:
    """Parse CLI flags, build the service and start the gRPC server."""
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
    serve(config, build_service(config))
