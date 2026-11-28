"""PutraTradeML gRPC Server and Service Implementation."""

from concurrent import futures
import argparse
from datetime import datetime, timezone
import logging
import signal
import sys
from typing import Optional

import grpc

from putratrademl.proto import prediction_pb2, prediction_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s in %(name)s: %(message)s",
)
logger = logging.getLogger("putratrademl")


class PutraTradeServicer(prediction_pb2_grpc.PutraTradeServiceServicer):
    """Implementation of the PutraTradeService gRPC service."""

    def __init__(self, model_version: str = "1.0.0") -> None:
        self.model_version = model_version
        logger.info("PutraTradeServicer initialized (model_version: %s)", self.model_version)

    def Predict(
        self,
        request: prediction_pb2.PredictRequest,
        context: grpc.ServicerContext,
    ) -> prediction_pb2.PredictResponse:
        """Handle incoming stock trend prediction requests."""
        ticker = request.ticker.strip()
        if not ticker:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Ticker cannot be empty.")

        logger.info(
            "Predict request received for ticker=%s, horizon=%d days, candles_count=%d",
            ticker,
            request.horizon_days,
            len(request.candles),
        )

        # Example prediction logic (placeholder for trained XGBoost model inference)
        # In production, extract features from request.candles or request.custom_features
        # and invoke xgb_model.predict_proba(...)
        down_prob = 0.20
        sideways_prob = 0.25
        up_prob = 0.55

        probs = {"DOWN": down_prob, "SIDEWAYS": sideways_prob, "UP": up_prob}
        predicted_label = max(probs, key=probs.get)
        confidence = probs[predicted_label]

        trend_direction_map = {
            "DOWN": prediction_pb2.DOWN,
            "SIDEWAYS": prediction_pb2.SIDEWAYS,
            "UP": prediction_pb2.UP,
        }

        probabilities = prediction_pb2.PredictionProbability(
            down=down_prob,
            sideways=sideways_prob,
            up=up_prob,
        )

        return prediction_pb2.PredictResponse(
            ticker=ticker,
            trend=trend_direction_map[predicted_label],
            trend_label=predicted_label,
            confidence=confidence,
            probabilities=probabilities,
            model_version=self.model_version,
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

    def CheckHealth(
        self,
        request: prediction_pb2.HealthCheckRequest,
        context: grpc.ServicerContext,
    ) -> prediction_pb2.HealthCheckResponse:
        """Health check endpoint to verify service availability."""
        return prediction_pb2.HealthCheckResponse(
            status=prediction_pb2.HealthCheckResponse.SERVING,
            message=f"PutraTradeML service is healthy and serving (v{self.model_version})",
        )


def create_server(
    host: str = "0.0.0.0",
    port: int = 50051,
    max_workers: int = 10,
    model_version: str = "1.0.0",
) -> tuple[grpc.Server, str]:
    """Create and configure the gRPC server."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    servicer = PutraTradeServicer(model_version=model_version)
    prediction_pb2_grpc.add_PutraTradeServiceServicer_to_server(servicer, server)

    server_address = f"{host}:{port}"
    server.add_insecure_port(server_address)
    return server, server_address


def serve(
    host: str = "0.0.0.0",
    port: int = 50051,
    max_workers: int = 10,
    model_version: str = "1.0.0",
) -> None:
    """Start the gRPC server and block until terminated."""
    server, server_address = create_server(
        host=host,
        port=port,
        max_workers=max_workers,
        model_version=model_version,
    )
    server.start()
    logger.info("PutraTradeML gRPC server listening at %s", server_address)

    def shutdown(signum, frame) -> None:
        logger.info("Shutdown signal received (%s). Stopping gRPC server...", signum)
        stop_event = server.stop(grace=5)
        stop_event.wait(timeout=5)
        logger.info("gRPC server stopped cleanly.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    server.wait_for_termination()


def main() -> None:
    """CLI entry point to launch the server or run a client test."""
    parser = argparse.ArgumentParser(description="PutraTradeML gRPC Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=50051, help="Port to listen on (default: 50051)")
    parser.add_argument("--workers", type=int, default=10, help="Max worker threads (default: 10)")
    parser.add_argument("--version", default="1.0.0", help="Model version identifier")
    parser.add_argument(
        "--test-client",
        action="store_true",
        help="Run a quick self-test request against a running server",
    )

    args = parser.parse_args()

    if args.test_client:
        target = f"localhost:{args.port}"
        print(f"Connecting to gRPC server at {target}...")
        with grpc.insecure_channel(target) as channel:
            stub = prediction_pb2_grpc.PutraTradeServiceStub(channel)
            health = stub.CheckHealth(prediction_pb2.HealthCheckRequest(service="putratrademl"))
            print(f"Health Status: {health.status} - {health.message}")

            req = prediction_pb2.PredictRequest(
                ticker="1155.KL",
                horizon_days=5,
            )
            resp = stub.Predict(req)
            print(f"Predict Response: {resp.ticker} => {resp.trend_label} (Confidence: {resp.confidence:.2%})")
            print(f"Probabilities: UP={resp.probabilities.up:.2f}, DOWN={resp.probabilities.down:.2f}, SIDEWAYS={resp.probabilities.sideways:.2f}")
    else:
        serve(host=args.host, port=args.port, max_workers=args.workers, model_version=args.version)


if __name__ == "__main__":
    main()
