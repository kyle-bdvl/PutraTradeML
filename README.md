# PutraTradeML — Shipment

Independently deployable Python gRPC service serving two full-history XGBoost
multiclass models:

| Ticker | Stock | Artifact dir | Prediction policy |
| --- | --- | --- | --- |
| `1155.KL` | Maybank | `artifacts/maybank/` | directional confidence threshold `0.3673` |
| `0097.KL` | ViTrox | `artifacts/vitrox/` | `argmax` (directional threshold `0.3500` recorded as secondary) |

This is an ML deployment service only. It does **not** connect to the Go
backend, implement frontend routes, add authentication/database dependencies,
or perform LLM orchestration. The `.proto` file is the integration contract for
future backend work.

## Repository layout

```text
notebooks/                          # original training notebooks (unchanged)
src/putratrademl/
├── proto/shipment.proto            # gRPC contract (unchanged location)
├── proto/shipment_pb2*.py          # generated bindings
├── domain/                         # models, errors, ports, prediction policies
├── services/                       # feature validation, PredictionService
├── adapters/inbound/grpc/          # servicer, mappers, error mapping, server
├── adapters/outbound/              # registry, artifact loader, XGBoost predictor
├── config.py, cli.py               # config and the sole composition root
artifacts/maybank/                  # model.json, manifest.json, background, example features
artifacts/vitrox/
scripts/export_models.py            # full-history retrain + artifact export
scripts/generate_proto.py           # regenerate Python bindings
scripts/make_grpcurl_requests.py    # build grpcurl request JSON from real features
tests/                              # unit + in-process gRPC integration tests
tests/golden/                       # pre-refactor numeric snapshots
docs/historical_evaluation.md       # notebook results, kept separate from production claims
```

The dependency rule is one-way: `domain` knows no transport or ML library,
`services` imports only `domain`, and `adapters` translate between them.
Inbound and outbound adapters never import each other; `cli.py` is the only
composition root, wiring registry → `PredictionService` → gRPC server.

## 1. Install dependencies

```bash
uv sync
```

## 2. Generate Python protobuf bindings

Only needed after editing `src/putratrademl/proto/shipment.proto`:

```bash
uv run python scripts/generate_proto.py
```

## 3. Export production model artifacts

Retrains both models on all eligible historical data available now, using the
notebooks' exact feature engineering, hyperparameters, and decision policies.

```bash
uv run python scripts/export_models.py
# or one stock at a time:
uv run python scripts/export_models.py --stock maybank
```

Each artifact directory contains:

- `model.json` — native XGBoost serialization (`Booster.save_model`).
- `manifest.json` — ticker, version, exact ordered features, class mapping,
  horizon, policy, hyperparameters, training dates/timestamp, SHAP config.
- `shap_background.npy` — reference training sample (SHAP uses native
  `pred_contribs`, so no background is required at inference time).
- `example_features.json` — real feature values from the final training row,
  used by tests and grpcurl examples.

Historical test results are documented in `docs/historical_evaluation.md` and
are **not** treated as independent performance for these full-data models.

## 4. Run tests

```bash
uv run pytest -q
```

`tests/golden/` holds numeric snapshots captured before the hexagonal refactor.
They must keep passing unchanged; do not regenerate them when moving code
between layers.

## 5. Start the gRPC server

```bash
uv run putratrademl --host 127.0.0.1 --port 50051
# equivalent:
uv run python -m putratrademl --host 127.0.0.1 --port 50051
```

Configuration environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GRPC_HOST` | `0.0.0.0` | Bind address |
| `GRPC_PORT` | `50051` | Bind port |
| `MODEL_ARTIFACT_DIR` | `<repo>/artifacts` | Artifact root |
| `GRPC_MAX_WORKERS` | `10` | gRPC thread pool size |
| `GRPC_ENABLE_REFLECTION` | `1` | Enable grpcurl reflection in dev |

The standard gRPC health service reports `SERVING` when at least one model is
loaded and no artifact failed verification; otherwise `NOT_SERVING`.

## 6. gRPC contract

Protobuf wire package: `putratrademl.shipment` (not a Python module path);
gRPC service: `ShipmentService`.

- `ListModels(ListModelRequest) -> ListModelResponse`
  — just the tickers of the currently loaded models, e.g.
  `{"tickers":["0097.KL","1155.KL"]}`. Call `GetModelInfo` for the full schema
  of one model.
- `GetModelInfo(GetModelInfoRequest) -> ModelInfo`
  — ticker, version, horizon, class labels, exact ordered feature schema,
  training cutoff/timestamp, availability, policy.
- `Predict(PredictRequest) -> PredictResponse`
  — ticker + `repeated NamedFeature features` + optional ISO-8601 timestamp;
  returns predicted class, all three probabilities, model reference,
  predicted-class SHAP contributions with feature values, and metadata.
- Standard `grpc.health.v1.Health.Check`.

Class mapping (preserved from the notebooks): `STILL = 0`, `UP = 1`, `DOWN = 2`.

Probabilities are the fitted model's `predict_proba` output for all three
classes. SHAP values are **raw class-margin** contributions (log-odds-like):
base value + sum of contributions = predicted-class margin, not probability
percentage points. Only the predicted class slice is returned.

Invalid requests return meaningful statuses:

| Condition | gRPC status |
| --- | --- |
| Empty ticker | `INVALID_ARGUMENT` |
| Unsupported ticker | `NOT_FOUND` |
| Missing / unexpected / duplicate feature, NaN / infinity | `INVALID_ARGUMENT` (with code and names) |
| Model artifact failed to load | `UNAVAILABLE` |
| Inference or SHAP failure | `INTERNAL` |

Missing features are never silently defaulted to zero.

## 7. grpcurl examples

Install `grpcurl` (v1.9.4 or later), then build request payloads from the real
exported feature values:

```bash
uv run python scripts/make_grpcurl_requests.py --out /tmp
```

PowerShell:

```powershell
uv run python scripts\make_grpcurl_requests.py --out $env:TEMP
```

### List services and methods

```bash
grpcurl -plaintext localhost:50051 list
grpcurl -plaintext localhost:50051 list putratrademl.shipment.ShipmentService
```

### Health

```bash
grpcurl -plaintext -d '{}' localhost:50051 grpc.health.v1.Health.Check
```

### List available models

```bash
grpcurl -plaintext -d '{}' localhost:50051 \
  putratrademl.shipment.ShipmentService.ListModels
```

### Model information

```bash
grpcurl -plaintext -d '{"ticker":"1155.KL"}' localhost:50051 \
  putratrademl.shipment.ShipmentService.GetModelInfo

grpcurl -plaintext -d '{"ticker":"0097.KL"}' localhost:50051 \
  putratrademl.shipment.ShipmentService.GetModelInfo
```

PowerShell (quote handling):

```powershell
@{ticker='1155.KL'} | ConvertTo-Json -Compress | Set-Content "$env:TEMP\info_maybank.json" -NoNewline
Get-Content "$env:TEMP\info_maybank.json" -Raw | grpcurl -plaintext -d '@' localhost:50051 putratrademl.shipment.ShipmentService.GetModelInfo
```

### Predictions

```bash
grpcurl -plaintext -d @ localhost:50051 \
  putratrademl.shipment.ShipmentService.Predict < /tmp/grpcurl_maybank.json

grpcurl -plaintext -d @ localhost:50051 \
  putratrademl.shipment.ShipmentService.Predict < /tmp/grpcurl_vitrox.json
```

PowerShell:

```powershell
Get-Content "$env:TEMP\grpcurl_maybank.json" -Raw | grpcurl -plaintext -d '@' localhost:50051 putratrademl.shipment.ShipmentService.Predict
Get-Content "$env:TEMP\grpcurl_vitrox.json" -Raw | grpcurl -plaintext -d '@' localhost:50051 putratrademl.shipment.ShipmentService.Predict
```

### Invalid request

```bash
printf '%s' '{"ticker":"1155.KL","features":[]}' | grpcurl -plaintext -d @ localhost:50051 \
  putratrademl.shipment.ShipmentService.Predict
# Code: InvalidArgument, Message: MISSING_FEATURE: ... (lists all 12 expected names)
```

## Design notes

- Feature order is defined once, in each `manifest.json`; the artifact loader,
  validator, predictor and policies all read it from there.
- Models are loaded once at startup, keyed by ticker, and cannot cross-load.
- `domain` is pure Python. `services` owns validation and the single
  prediction pipeline. `adapters/inbound/grpc` handles transport;
  `adapters/outbound` handles artifact loading and XGBoost/SHAP. `cli.py`
  alone imports both adapter families and injects the predictor factory.
- A Go client should call `ListModels` to discover tickers at startup, then
  `GetModelInfo` / `Predict` with those tickers; do not hardcode model metadata.
- Logging uses the standard `logging` module.
- Go backend integration is intentionally out of scope.
