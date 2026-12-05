---
name: putratrademl-refactor
description: Restructures the PutraTradeML Python gRPC inference service (src/putratrademl) into a hexagonal / ports-and-adapters layout, with an XGBoost outbound adapter, a gRPC inbound adapter, a Strategy for prediction policies, a single PredictionService, and cli.py as the only composition root. Use whenever the user asks to clean up, refactor, restructure, reorganize, or apply a design pattern (adapter, ports and adapters, hexagonal, strategy) to PutraTradeML, its server.py, inference.py, shap_explainer.py or model_registry.py, or asks for a better folder structure for this repo. Behaviour-preserving, so the gRPC contract and numeric outputs must not change.
---

# PutraTradeML refactor: hexagonal layout with adapters

Refactor `src/putratrademl` so that the gRPC transport and the XGBoost library each sit behind an adapter, and the core logic knows about neither. Inbound and outbound adapters must also not know about each other; only `cli.py` wires them together. This is a **behaviour-preserving** refactor. Nothing a gRPC client or the test suite can observe may change.

Read `references/templates.md` before writing code in phases 3 to 5. It holds the target code shapes. Where it differs from the "Wiring" section at the bottom of this file, **Wiring wins**.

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
├── __init__.py              # lazy main (no grpc/xgboost import at package import)
├── __main__.py
├── cli.py                   # COMPOSITION ROOT: argparse, main(), configure_logging(), build_service()
├── config.py                # ServerConfig, env parsing, DEFAULT_ARTIFACT_DIR
├── domain/                  # pure Python: NO grpc, xgboost, pandas, shap
│   ├── models.py            # ModelManifest, FeatureContribution, PredictionResult, FeatureInput alias
│   ├── errors.py            # ALL domain exceptions
│   ├── ports.py             # Predictor, ModelCatalog protocols, PredictorFactory alias
│   └── policies.py          # PredictionPolicy strategies + POLICIES registry
├── services/
│   ├── feature_validator.py
│   └── prediction_service.py   # depends on ModelCatalog (port), not on any adapter
├── adapters/
│   ├── inbound/grpc/
│   │   ├── server.py        # build_server(config, service), serve(), health, reflection
│   │   ├── servicer.py      # thin ShipmentServicer, receives PredictionService only
│   │   ├── mappers.py       # domain <-> proto
│   │   └── error_mapping.py # domain exception -> StatusCode + message
│   └── outbound/
│       ├── artifact_loader.py   # reads manifest.json only; format-agnostic
│       ├── registry.py          # ModelRegistry, ticker-agnostic, implements ModelCatalog
│       └── xgboost_predictor.py # the ONLY module that names XGBoost
└── proto/                   # UNCHANGED
```

### Dependency rules (enforced by grep in phase 6)

1. `domain` imports only the stdlib and numpy.
2. `services` imports only `domain`.
3. `adapters.inbound` imports only `domain` and `services`. It never imports `adapters.outbound`.
4. `adapters.outbound` imports only `domain` (and `services` if truly needed). It never imports `adapters.inbound`.
5. `adapters.outbound.registry` and `artifact_loader` never name `XGBoostPredictor` or `xgboost`. Only `xgboost_predictor.py` does.
6. **Only `cli.py` imports both adapter families** and builds the object graph: registry → `PredictionService` → gRPC server.

`numpy` is allowed in `domain` because `Predictor.predict_proba` returns an ndarray and policies operate on it. `xgboost`, `pandas`, `shap`, `grpc` are not.

## Workflow

Work on a git branch (`git switch -c refactor/hexagonal`) and **commit after every phase** with the test suite green. Run tests with `uv run pytest -q` (fall back to `python -m pytest -q` with `PYTHONPATH=src`). Move files with `git mv` so history is kept. After each move, grep the whole repo for the old import path (`src`, `tests`, `scripts`, `README.md`, `.opencode`, `.agents`) and fix every hit. There are no compatibility shims; update imports directly.

### Phase 0: baseline safety net
1. Run the full test suite and record the result. If anything fails before you start, tell the user and stop.
2. Add `tests/test_golden.py` that, for each ticker in `artifacts/*/example_features.json`, calls the **current** pipeline (`validate_features` → `predict` → `attach_shap`) and compares against a snapshot saved to `tests/golden/<slug>.json` (predicted label, probabilities, every SHAP value, base value, scale string). Generate the snapshots now, before any refactor, and commit. Compare floats with `pytest.approx(rel=1e-9)`. Leave the timestamp out.
3. Commit as `test: add golden snapshots before refactor`.

### Phase 1: housekeeping
- `git rm` `notebooks/*.ipynb.bak` and `notebooks/*Zone.Identifier`. Add `*.bak` and `*Zone.Identifier` to `.gitignore`.
- Remove the stray `sys.exit(0)` after `main()` in `server.py`.
- Make `src/putratrademl/__init__.py` lazy so `import putratrademl` does not import grpc or xgboost:
  ```python
  def main(argv=None):
      from putratrademl.cli import main as _main
      _main(argv)
  ```
  This lazy import is intentional and does real work (it keeps heavy deps out of package import). The console script `putratrademl:main` must still work.

### Phase 2: domain layer (pure moves)
- `shipment/schemas.py` → `domain/models.py` (move `ManifestError` to `domain/errors.py` and import it).
- Create `domain/errors.py` collecting `ModelRegistryError`, `ModelNotFoundError`, `ModelLoadError`, `ManifestError`, `FeatureValidationError`, `InferenceError`, `ShapError`. Keep the original base classes (`RuntimeError` / `ValueError`) and `FeatureValidationError`'s `code`, `message`, `details` attributes.
- Add to `domain/models.py` the input alias used by the service and validator:
  ```python
  from collections.abc import Mapping, Sequence
  from typing import Any
  FeatureInput = Mapping[str, Any] | Sequence[tuple[str, Any]]
  ```
- `shipment/feature_validator.py` → `services/feature_validator.py`. Type its input as `FeatureInput` too.
- Update imports everywhere. Tests green, commit.

### Phase 3: ports and the XGBoost adapter
- Create `domain/ports.py` with:
  - the `Predictor` protocol (see templates),
  - the `ModelCatalog` protocol (what `PredictionService` and the gRPC layer need from a registry: `get`, listing of tickers/manifests, `is_ready`, `errors`; mirror the methods the servicer and health loop call today),
  - `PredictorFactory = Callable[[Path, ModelManifest], Predictor]`.
- Create `adapters/outbound/xgboost_predictor.py` containing `XGBoostPredictor`. Move into it, **verbatim where possible**:
  - the DataFrame construction and `predict_proba` call, the shape and finite checks, and the `InferenceError` wrapping from `inference.py`
  - `_extract_class_contributions`, the `DMatrix` / `pred_contribs` call and `ShapError` wrapping from `shap_explainer.py`
  - the model-file loading (`XGBClassifier().load_model(...)`) with its `ModelLoadError` wrapping, exposed as a classmethod `XGBoostPredictor.from_artifact(directory: Path, manifest: ModelManifest) -> XGBoostPredictor`. This is the `PredictorFactory` that `cli.py` injects.
- **Import `xgboost` / `XGBClassifier` / `pandas` / `shap` at the top of this module.** Do not carry over function-level lazy imports such as the one in `_estimator()`: the module is only imported by the composition root, so a lazy import there achieves nothing. Package-level laziness is handled by `__init__.py`, not here.
- `LoadedModel` goes away. The registry stores `Predictor` objects, and `predictor.manifest` replaces `model.manifest`. Remove `booster` / `estimator` access from everything outside the adapter.
- Do not delete `inference.py` / `shap_explainer.py` yet if tests still import them; port the tests in phase 4.

### Phase 4: policies and PredictionService
- Move `_predicted_index` into `domain/policies.py` as two strategy classes and a `POLICIES` dict keyed by the manifest's `prediction_policy` string. Keep the exact comparison logic (`>=` threshold and strict `>` between UP and DOWN). Unknown policy raises `InferenceError("Unknown prediction policy: ...")`; a missing threshold raises the same message as today.
- Create `services/prediction_service.py` with the single orchestration: catalog lookup → validate → `predict_proba` → policy → `explain` → build the final `PredictionResult` **once** (no placeholder SHAP fields, no `dataclasses.replace`). It sets the default UTC timestamp.
  - Constructor takes a `ModelCatalog` (the port), never a concrete registry.
  - `predict(self, ticker: str, features: FeatureInput, *, now=None) -> PredictionResult`. The `features` parameter is typed `FeatureInput` (`Mapping[str, Any] | Sequence[tuple[str, Any]]`), **not** `object`.
  - Also expose pass-throughs the gRPC layer needs so the servicer never touches the catalog directly: `model_info(ticker)`, `list_models()`, `is_ready()`, `errors()` (names may follow the existing RPCs).
- Delete `predict_with_shap`, `attach_shap`, `inference.py`, `shap_explainer.py`. Port `tests/test_predictions.py` and `tests/test_shap.py` to call `PredictionService` (or the adapter directly for SHAP shape tests).
- `tests/test_golden.py` must still pass without regenerating snapshots. If it fails, the refactor changed behaviour. Fix the code, not the snapshot.

### Phase 5: registry, gRPC adapter, composition root
Registry (`adapters/outbound/registry.py`, with the file-reading part in `artifact_loader.py`):
- `ModelRegistry(artifact_dir, predictor_factory: PredictorFactory)` implements `ModelCatalog`. All annotations use `Predictor`, never `XGBoostPredictor`. `artifact_loader.py` only reads and validates `manifest.json` and returns the manifest plus its directory; building the predictor is the injected factory's job. Adding a LightGBM adapter must require **zero edits** to these two files.
- Remove `SUPPORTED_TICKERS` and `TICKER_TO_SLUG`. Discover tickers from manifests.
- Keep the directory check: the directory name must equal `slugify(manifest.stock_name)` (lowercase, alphanumerics only; `"ViTrox"` → `vitrox`, `"Maybank"` → `maybank`). Fall back to skipping this check only if `stock_name` is `None`.
- `is_ready()` is true when at least one model is loaded and `errors()` is empty. With the current artifacts this equals the old "both loaded" behaviour.
- `get()` keeps the same exceptions and messages; the "Supported: ..." list now comes from loaded tickers.
- Keep the "one bad artifact must not hide the other" behaviour: per-directory try/except, errors stored by directory name.

gRPC adapter (`adapters/inbound/grpc/`):
- `mappers.py`: `to_model_info(manifest)` and `to_predict_response(result)`, moved from the servicer bodies. `features_from_request(request)` returns the ordered `(name, value)` list (duplicates must still be detectable).
- `error_mapping.py`: one table of exception → status code and message formatter, plus `abort_with(context, exc)`. See templates. Preserve the exact message formats from the frozen-contract list.
- `servicer.py`: `ShipmentServicer(service: PredictionService)`. Each RPC is: check empty ticker → call the service → map result, with domain exceptions routed through `abort_with`. Keep the `logger.exception` calls and the `Predict` log line. **It must not import `ModelRegistry` or anything from `adapters.outbound`.**
- `server.py`: `build_server(config, service)`, `serve()`, health, reflection. It receives an already-built `PredictionService`; it never constructs a registry. Health SERVING / NOT_SERVING is driven by `service.is_ready()`. Keep the 3-tuple return `(server, bound_port, <third>)`; the third element is now the `PredictionService`. This is the one deliberate signature change, so update `tests/test_grpc.py` to build the service through `cli.build_service(config)` and say so in the final report.

Composition root (`cli.py`, the only module allowed to import both adapter families):
- `build_service(config) -> PredictionService`: create `ModelRegistry(config.artifact_dir, XGBoostPredictor.from_artifact)`, call its load, wrap in `PredictionService`.
- `main()` parses args, builds config, calls `build_service`, then `serve(config, service)`.

Config:
- `config.py` and `cli.py` are split out of the old `server.py`. **Gotcha:** `DEFAULT_ARTIFACT_DIR` was `Path(__file__).resolve().parents[3] / "artifacts"` from `shipment/server.py`. From `src/putratrademl/config.py` the repo root is `parents[2]`. Verify with a test or an assert that it resolves to the real `artifacts/` directory.
- Delete the old `shipment/` package once empty. Update `scripts/export_models.py` (imports `ModelManifest`) and the `tests/` imports.

### Phase 6: verify and document
1. `uv run pytest -q` is fully green, including the untouched golden snapshots.
2. Start the server (`uv run putratrademl --port 0` or a fixed port) and confirm `python -m putratrademl` also starts. If `grpcurl` is available, run the README's `GetModelInfo` and `Predict` calls for both tickers.
3. Dependency-rule greps. **Every command must print nothing:**
   ```bash
   # 1-2: pure core
   grep -RnE "^\s*(import|from) (grpc|xgboost|pandas|shap)" src/putratrademl/domain src/putratrademl/services
   grep -Rn "adapters" src/putratrademl/domain src/putratrademl/services
   # 3-4: adapters do not know each other
   grep -Rn "adapters.outbound" src/putratrademl/adapters/inbound
   grep -Rn "adapters.inbound" src/putratrademl/adapters/outbound
   # 5: registry and loader are library-agnostic
   grep -nE "XGBoost|xgboost" src/putratrademl/adapters/outbound/registry.py src/putratrademl/adapters/outbound/artifact_loader.py
   # 6: only cli.py wires both families (expect only cli.py in this listing)
   grep -RlE "adapters\.(inbound|outbound)" src/putratrademl | grep -v "^src/putratrademl/cli.py$"
   # no lazy imports left inside the xgboost adapter, and no loose typing on the service
   grep -nE "^\s{4,}(import|from) " src/putratrademl/adapters/outbound/xgboost_predictor.py
   grep -n "features: object" src/putratrademl/services/prediction_service.py
   ```
   For the sixth grep, the only allowed hits are files inside `adapters/` that reference their *own* family by relative or absolute path; if any appears, inspect it and confirm it is not a cross-family import.
4. `grep -Rn "putratrademl.shipment" src tests scripts` may only match the proto package name strings (`putratrademl.shipment.ShipmentService`, `shipment_pb2` imports), never Python module paths.
5. Update `README.md` (the layout block and the "Package: `putratrademl.shipment`" line refer to the old modules, but keep the gRPC service name as is), `CHANGELOG.md` (one entry), and the paths mentioned in `.opencode/skills/shipment/SKILL.md`.

## Wiring (supersedes references/templates.md where different)

```python
# domain/ports.py (additions)
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

PredictorFactory = Callable[[Path, "ModelManifest"], "Predictor"]

class ModelCatalog(Protocol):
    def get(self, ticker: str) -> "Predictor": ...
    def is_ready(self) -> bool: ...
    def errors(self) -> "Mapping[str, str]": ...
    # plus the listing methods the servicer uses today
```

```python
# services/prediction_service.py
class PredictionService:
    def __init__(self, catalog: ModelCatalog) -> None:
        self._catalog = catalog

    def predict(self, ticker: str, features: FeatureInput, *, now=None) -> PredictionResult:
        predictor = self._catalog.get(ticker)
        ...
```

```python
# adapters/outbound/registry.py
class ModelRegistry:  # implements ModelCatalog
    def __init__(self, artifact_dir: Path, predictor_factory: PredictorFactory) -> None: ...
    def get(self, ticker: str) -> Predictor: ...
```

```python
# adapters/inbound/grpc/servicer.py
class ShipmentServicer(shipment_pb2_grpc.ShipmentServiceServicer):
    def __init__(self, service: PredictionService) -> None:
        self._service = service
```

```python
# cli.py (composition root)
from putratrademl.adapters.inbound.grpc.server import serve
from putratrademl.adapters.outbound.registry import ModelRegistry
from putratrademl.adapters.outbound.xgboost_predictor import XGBoostPredictor

def build_service(config: ServerConfig) -> PredictionService:
    registry = ModelRegistry(config.artifact_dir, XGBoostPredictor.from_artifact)
    registry.load()
    return PredictionService(registry)
```

## Scope discipline

- Do not add a DI container, plugin system, async, or new dependencies. Constructor injection from `cli.py` is the whole DI story.
- Do not "improve" the models, features, thresholds, SHAP scale text or notebooks.
- Do not rename the proto package or move `proto/`.
- If you find a bug while moving code (for example, the directional policy can predict UP when STILL has the highest probability; `.opencode/skills/code-update` discusses this), **do not fix it in this refactor**. List it in the final report instead.
- Prefer small readable modules over more abstraction. Two strategy classes and two small protocols (`Predictor`, `ModelCatalog`) are enough.

## Final report to the user

End with a short summary: phases completed, the commit list, the new tree, anything you deliberately left unchanged, the `build_server` signature change and updated tests, any bugs or oddities noticed but not fixed, and the exact commands to run the tests and the server.