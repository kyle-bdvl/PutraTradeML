# PutraTradeML

Stock market trend prediction service (UP, DOWN, SIDEWAYS) with a high-performance gRPC server.

## Overview

- **Protobuf definition**: [prediction.proto](file:///C:/Users/Kyle%20John%20Boudville/PutraTradeML/src/putratrademl/proto/prediction.proto)
- **gRPC Server & Implementation**: [__init__.py](file:///C:/Users/Kyle%20John%20Boudville/PutraTradeML/src/putratrademl/__init__.py)
- **Compilation script**: [generate_proto.py](file:///C:/Users/Kyle%20John%20Boudville/PutraTradeML/scripts/generate_proto.py)

---

## Quickstart

### 1. Compile Protobuf Files (if modified)

```bash
uv run python scripts/generate_proto.py
```

### 2. Start the gRPC Server

```bash
uv run putratrademl --port 50051
```

Or via module execution:

```bash
uv run python -m putratrademl --port 50051
```

### 3. Test with Built-in Client

In another terminal:

```bash
uv run python -m putratrademl --port 50051 --test-client
```

---

## Service Definition

The gRPC service `PutraTradeService` defines two RPC methods:

- `Predict (PredictRequest) -> PredictResponse`: Predicts whether a stock ticker (e.g. `1155.KL`) will go UP, DOWN, or SIDEWAYS.
- `CheckHealth (HealthCheckRequest) -> HealthCheckResponse`: Verifies service status and version.
