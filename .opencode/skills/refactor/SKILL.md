---
name: putratrademl-refactor
description: Restructures the PutraTradeML Python gRPC inference service (src/putratrademl) into a hexagonal / ports-and-adapters layout, with an XGBoost outbound adapter, a gRPC inbound adapter, a Strategy for prediction policies, and a single PredictionService. Use whenever the user asks to clean up, refactor, restructure, reorganize, or apply a design pattern (adapter, ports and adapters, hexagonal, strategy) to PutraTradeML, its server.py, inference.py, shap_explainer.py or model_registry.py, or asks for a better folder structure for this repo. Behaviour-preserving, so the gRPC contract and numeric outputs must not change.
---

# PutraTradeML refactor: hexagonal layout with adapters

Refactor `src/putratrademl` so that the gRPC transport and the XGBoost library each sit behind an adapter, and the core logic knows about neither. This is a **behaviour-preserving** refactor. Nothing a gRPC client or the test suite can observe may change.

Read `references/templates.md` before writing code in phases 3 to 5. It holds the target code shapes.

## Frozen contract (never change)

- Proto package `putratrademl.shipment`, service `ShipmentService`, all message and field names. A Go backend and `grpcurl` depend on them.
- The location of `src/putratrademl/proto/` and the generated `shipment_pb2*.py`. The generated stubs import `putratrademl.proto`, so leave the proto folder and `scripts/generate_proto.py` alone.
- gRPC status codes and error message formats:
  - empty ticker: `INVALID_ARGUMENT`, `ticker must not be empty`
  - unknown ticker: `NOT_FOUND`, `str(exc)`
  - model failed to load: `UNAVAILABLE`, `str(exc)`
  - validation: `INVALID_ARGUMENT`, `"{code}: {message}"` plus `" (a, b)"` when details exist
  - `INTERNAL` with prefixes `INFERENCE_ERROR: `, `SHAP_ERROR: `, `PREDICTION_ERROR: `
- Health service names and SERVING / NOT_SERVING behaviour, reflection toggle, env vars (`GRPC_HOST`, `GRPC_PORT`, `MODEL_ARTIFACT_DIR`, `GRPC_MAX_WORKERS`, `GRPC_ENABLE_REFLECTION`) and CLI flags.
- The console script `putratrademl = "putratrademl:main"` and `python -m putratrademl`.
- `artifacts/*/manifest.json` schema. Do not touch `artifacts/` or `notebooks/` except as listed in phase 1.
- Numeric outputs: probabilities, predicted label, SHAP values and base value must be identical to before.

If a change would break any of these, stop and ask the user.

## Target layout

```
src/putratrademl/
├── __init__.py              # lazy main (no grpc import at package import)
├── __main__.py
├── cli.py                   # argparse + main() + configure_logging()
├── config.py                # ServerConfig, env parsing, DEFAULT_ARTIFACT_DIR
├── domain/                  # pure Python: NO grpc, xgboost, pandas, shap, numpy-model code
│   ├── models.py            # ModelManifest, FeatureContribution, PredictionResult (from schemas.py)
│   ├── errors.py            # ALL domain exceptions
│   ├── ports.py             # Predictor protocol
│   └── policies.py          # PredictionPolicy strategies + POLICIES registry
├── services/
│   ├── feature_validator.py
│   └── prediction_service.py
├── adapters/
│   ├── inbound/grpc/
│   │   ├── server.py        # build_server(), serve(), health, reflection
│   │   ├── servicer.py      # thin ShipmentServicer
│   │   ├── mappers.py       # domain <-> proto
│   │   └── error_mapping.py # domain exception -> StatusCode + message
│   └── outbound/
│       ├── artifact_loader.py
│       ├── registry.py      # ModelRegistry, ticker-agnostic
│       └── xgboost_predictor.py
└── proto/                   # UNCHANGED
```

Dependency rule, enforced by grep in phase 6: `domain` imports only the stdlib and numpy. `services` imports only `domain`. `adapters` may import `domain` and `services`. Nothing imports `adapters.inbound` except `cli.py`.

Note: `numpy` is allowed in `domain` because `Predictor.predict_proba` returns an ndarray and policies operate on it. `xgboost`, `pandas`, `shap`, `grpc` are not.

## Workflow

Work on a git branch (`git switch -c refactor/hexagonal`) and **commit after every phase** with the test suite green. Run tests with `uv run pytest -q` (fall back to `python -m pytest -q` with `PYTHONPATH=src`). Move files with `git mv` so history is kept. After each move, grep the whole repo for the old import path (`src`, `tests`, `scripts`, `README.md`, `.opencode`, `.agents`) and fix every hit. There are no compatibility shims; update imports directly.

### Phase 0: baseline safety net
1. Run the full test suite and record the result. If anything fails before you start, tell the user and stop.
2. Add `tests/test_golden.py` that, for each ticker in `artifacts/*/example_features.json`, calls the **current** pipeline (`validate_features` → `predict` → `attach_shap`) and compares against a snapshot saved to `tests/golden/<slug>.json` (predicted label, probabilities, every SHAP value, base value, scale string). Generate the snapshots now, before any refactor, and commit. Compare floats with `pytest.approx(rel=1e-9)`. Leave the timestamp out.
3. Commit as `test: add golden snapshots before refactor`.

### Phase 1: housekeeping
- `git rm` `notebooks/*.ipynb.bak` and `notebooks/*Zone.Identifier`. Add `*.bak` and `*Zone.Identifier` to `.gitignore`.
- Remove the stray `sys.exit(0)` after `main()` in `server.py`.
- Make `src/putratrademl/__init__.py` lazy so `import putratrademl` does not import grpc:
  ```python
  def main(argv=None):
      from putratrademl.cli import main as _main
      _main(argv)
  ```
  The console script `putratrademl:main` must still work.

### Phase 2: domain layer (pure moves)
- `shipment/schemas.py` → `domain/models.py` (move `ManifestError` to `domain/errors.py` and import it).
- Create `domain/errors.py` collecting `ModelRegistryError`, `ModelNotFoundError`, `ModelLoadError`, `ManifestError`, `FeatureValidationError`, `InferenceError`, `ShapError`. Keep the original base classes (`RuntimeError` / `ValueError`) and `FeatureValidationError`'s `code`, `message`, `details` attributes.
- `shipment/feature_validator.py` → `services/feature_validator.py`.
- Update imports everywhere. Tests green, commit.

### Phase 3: ports and the XGBoost adapter
- Create `domain/ports.py` with the `Predictor` protocol (see templates).
- Create `adapters/outbound/xgboost_predictor.py` containing `XGBoostPredictor`. Move into it, **verbatim where possible**:
  - the DataFrame construction and `predict_proba` call, the shape and finite checks, and the `InferenceError` wrapping from `inference.py`
  - `_extract_class_contributions`, the `DMatrix` / `pred_contribs` call and `ShapError` wrapping from `shap_explainer.py`
- `LoadedModel` goes away. The registry stores `Predictor` objects, and `predictor.manifest` replaces `model.manifest`. Remove `booster` / `estimator` access from everything outside the adapter.
- Do not delete `inference.py` / `shap_explainer.py` yet if tests still import them; port the tests in phase 4.

### Phase 4: policies and PredictionService
- Move `_predicted_index` into `domain/policies.py` as two strategy classes and a `POLICIES` dict keyed by the manifest's `prediction_policy` string. Keep the exact comparison logic (`>=` threshold and strict `>` between UP and DOWN). Unknown policy raises `InferenceError("Unknown prediction policy: ...")`; a missing threshold raises the same message as today.
- Create `services/prediction_service.py` with the single orchestration: registry lookup → validate → `predict_proba` → policy → `explain` → build the final `PredictionResult` **once** (no placeholder SHAP fields, no `dataclasses.replace`). It sets the default UTC timestamp.
- Delete `predict_with_shap`, `attach_shap`, `inference.py`, `shap_explainer.py`. Port `tests/test_predictions.py` and `tests/test_shap.py` to call `PredictionService` (or the adapter directly for SHAP shape tests).
- `tests/test_golden.py` must still pass without regenerating snapshots. If it fails, the refactor changed behaviour. Fix the code, not the snapshot.

### Phase 5: registry and gRPC adapter
Registry (`adapters/outbound/registry.py`, with the file-reading part in `artifact_loader.py`):
- Remove `SUPPORTED_TICKERS` and `TICKER_TO_SLUG`. Discover tickers from manifests.
- Keep the directory check: the directory name must equal `slugify(manifest.stock_name)` (lowercase, alphanumerics only; `"ViTrox"` → `vitrox`, `"Maybank"` → `maybank`). Fall back to skipping this check only if `stock_name` is `None`.
- `is_ready()` is true when at least one model is loaded and `errors()` is empty. With the current artifacts this equals the old "both loaded" behaviour.
- `get()` keeps the same exceptions and messages; the "Supported: ..." list now comes from loaded tickers.
- Keep the "one bad artifact must not hide the other" behaviour: per-directory try/except, errors stored by directory name.

gRPC adapter (`adapters/inbound/grpc/`):
- `mappers.py`: `to_model_info(manifest)` and `to_predict_response(result)`, moved from the servicer bodies. `features_from_request(request)` returns the ordered `(name, value)` list (duplicates must still be detectable).
- `error_mapping.py`: one table of exception → status code and message formatter, plus `abort_with(context, exc)`. See templates. Preserve the exact message formats from the frozen-contract list.
- `servicer.py`: each RPC is: check empty ticker → call the service/registry → map result, with domain exceptions routed through `abort_with`. Keep the `logger.exception` calls and the `Predict` log line.
- `server.py`: `build_server()` / `serve()` / health / reflection moved over. Keep `build_server` signature and return value `(server, bound_port, registry)`, since `tests/test_grpc.py` uses it.
- `config.py` and `cli.py` are split out of the old `server.py`. **Gotcha:** `DEFAULT_ARTIFACT_DIR` was `Path(__file__).resolve().parents[3] / "artifacts"` from `shipment/server.py`. From `src/putratrademl/config.py` the repo root is `parents[2]`. Verify with a test or an assert that it resolves to the real `artifacts/` directory.
- Delete the old `shipment/` package once empty. Update `scripts/export_models.py` (imports `ModelManifest`) and the `tests/` imports.

### Phase 6: verify and document
1. `uv run pytest -q` is fully green, including the untouched golden snapshots.
2. Start the server (`uv run putratrademl --port 0` or a fixed port) and confirm `python -m putratrademl` also starts. If `grpcurl` is available, run the README's `GetModelInfo` and `Predict` calls for both tickers.
3. Dependency-rule grep, expecting no output from either:
   ```bash
   grep -RnE "^(import|from) (grpc|xgboost|pandas|shap)" src/putratrademl/domain src/putratrademl/services
   grep -Rn "adapters" src/putratrademl/domain src/putratrademl/services
   ```
4. `grep -Rn "putratrademl.shipment" src tests scripts` may only match the proto package name strings (`putratrademl.shipment.ShipmentService`, `shipment_pb2` imports), never Python module paths.
5. Update `README.md` (the layout block and the "Package: `putratrademl.shipment`" line refer to the old modules, but keep the gRPC service name as is), `CHANGELOG.md` (one entry), and the paths mentioned in `.opencode/skills/shipment/SKILL.md`.

## Scope discipline

- Do not add a DI container, plugin system, async, or new dependencies.
- Do not "improve" the models, features, thresholds, SHAP scale text or notebooks.
- Do not rename the proto package or move `proto/`.
- If you find a bug while moving code (for example, the directional policy can predict UP when STILL has the highest probability; `.opencode/skills/code-update` discusses this), **do not fix it in this refactor**. List it in the final report instead.
- Prefer small readable modules over more abstraction. Two strategy classes and one protocol are enough.

## Final report to the user

End with a short summary: phases completed, the commit list, the new tree, anything you deliberately left unchanged, any bugs or oddities noticed but not fixed, and the exact commands to run the tests and the server.