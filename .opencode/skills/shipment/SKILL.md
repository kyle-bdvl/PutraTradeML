---
name: shipment
description: Packages, trains, validates, exports, and serves the Maybank and ViTrox XGBoost multiclassification models for PutraTrade through an independently testable Python gRPC inference service. Use when shipping ML models, implementing model information or prediction RPCs, creating protobuf contracts, preparing production model artifacts, or testing model inference before backend integration.
---

# Shipment — PutraTrade ML Model Deployment

## 1. Objective

Build an independently deployable and testable Python ML inference service that ships two stock-specific XGBoost models:

1. **Maybank** — Malaysian stock ticker `1155.KL`.
2. **ViTrox** — Malaysian stock ticker `0097.KL`.

The service must expose gRPC endpoints that allow an external client to:

- Retrieve information about an available model.
- Submit engineered features to the appropriate model.
- Receive multiclass predictions, class probabilities, SHAP explanations, and metadata.

This is an ML deployment task, NOT a backend integration task.

### Strict architectural boundary

- Python owns model loading, feature validation, inference, and SHAP computation.
- The service must operate independently.
- Do NOT connect to the Go backend.
- Do NOT implement Go gRPC clients or backend routes.
- Do NOT implement frontend integration.
- Do NOT introduce unnecessary authentication, database, or LLM dependencies.
- Keep the service ready for future Go backend integration through a stable `.proto` contract.

The service must be locally executable and testable before any integration work begins.

---

## 2. Mandatory repository inspection

Before writing implementation code, inspect the existing repository.

Locate and examine:

- Maybank XGBoost training notebook.
- ViTrox XGBoost training notebook.
- Existing feature engineering implementations.
- Final model evaluation results.
- Hyperparameter selection methodology.
- Class mapping and prediction policies.
- SHAP implementation.
- Existing Python package structure and dependencies.

Do not assume both models share the same features.

### Critical feature-schema requirement

The gRPC prediction request MUST contain the exact engineered numerical features used to train the corresponding model.

It must NOT accept raw OHLCV as a substitute for engineered features.

For example, if a model was trained using:

- RSI
- MACD
- SMA
- EMA
- Previous_Close
- Other engineered features

The prediction request must contain those exact features.

Do not invent feature names, reorder features arbitrarily, remove features, or introduce new indicators.

Extract the actual feature list directly from each notebook and its fitted model.

Produce a separate feature manifest for each stock.

If the notebooks contain inconsistent feature definitions or unclear prediction policies, stop and report the discrepancy before proceeding.

---

## 3. Model training and production artifacts

Both production models must be retrained using all eligible historical training data available at shipment time.

### Training requirements

1. Preserve the existing validated feature engineering methodology.
2. Preserve the selected hyperparameters.
3. Preserve the selected prediction policy.
4. Use chronological historical data.
5. Exclude observations whose forward prediction labels cannot yet be calculated.
6. Ensure no future information enters feature generation.
7. Record the final training data cutoff.
8. Record the training timestamp.
9. Export the final fitted model.

Do not use the historical test results as evidence of independent performance after training on the full dataset.

The historical evaluation results must remain documented separately.

Do not perform fresh hyperparameter optimization during production artifact generation unless explicitly requested.

### Required model artifacts

Each stock must have its own artifact directory.

Suggested structure:

```text
artifacts/
├── maybank/
│   ├── model.json
│   ├── manifest.json
│   └── shap_background.npy
│
└── vitrox/
    ├── model.json
    ├── manifest.json
    └── shap_background.npy
```

The manifest must contain:

- Stock ticker.
- Model name.
- Model version.
- Model type.
- Feature names and their exact order.
- Class mapping.
- Prediction horizon.
- Selected prediction policy.
- Hyperparameters.
- Training data start and end dates.
- Training timestamp.
- Model artifact format.
- Relevant SHAP configuration.

Use XGBoost's native model serialization (`save_model`) where appropriate.

Do not rely on loading a notebook or rerunning a notebook every time the service starts.

The inference service must load the exported artifacts.

---

## 4. gRPC architecture

Use Python and gRPC as the primary communication protocol.

Create a `.proto` file as the source of truth for the service contract.

Suggested structure:

```text
shipment/
├── proto/
│   └── shipment.proto
│
├── artifacts/
│   ├── maybank/
│   └── vitrox/
│
├── src/
│   └── putratrademl/
│       ├── proto/                  # shipment.proto + generated bindings
│       ├── domain/                 # models, errors, ModelCatalog/Predictor ports, policies
│       ├── services/               # feature_validator, prediction_service
│       ├── adapters/
│       │   ├── inbound/grpc/       # servicer, mappers, errors, server
│       │   └── outbound/           # registry, artifact_loader, xgboost_predictor
│       ├── config.py
│       ├── cli.py                  # sole composition root: registry -> service -> server
│       └── __init__.py, __main__.py
│
├── tests/
│   ├── test_model_loading.py
│   ├── test_feature_validation.py
│   ├── test_predictions.py
│   ├── test_shap.py
│   └── test_grpc.py
│
├── scripts/
│   └── export_models.py
│
├── generated/
│   └── Python protobuf and gRPC files
│
└── README.md
```

Adapt this structure to the existing repository instead of duplicating existing modules.

### Required RPC methods

Implement the following:

#### A. ListModels

Returns only the tickers of the currently loaded models so a client can
discover which models exist before requesting full metadata.

Input: none.

Output: repeated ticker strings. Use `GetModelInfo` for the full schema.

#### B. GetModelInfo

Returns information about a specific stock model.

Input:
- Ticker.

Output:
- Ticker.
- Model name.
- Model version.
- Model type.
- Prediction horizon.
- Class labels.
- Exact ordered feature schema.
- Number of expected features.
- Training data cutoff.
- Training timestamp.
- Model availability.

This endpoint allows a client to discover which model is available and precisely which features it expects.

#### C. Predict

Accepts engineered features and returns a prediction.

Input:
- Ticker.
- Engineered feature values.
- Prediction timestamp or feature observation timestamp.

Output:
- Ticker.
- Predicted class.
- Class probabilities.
- Model information.
- Predicted-class SHAP values.
- Feature values.
- Prediction timestamp.
- Experimental status.

Both Maybank and ViTrox must use this same RPC, with model selection determined by ticker.

Return a meaningful gRPC error for:
- Unsupported ticker.
- Missing feature.
- Unexpected feature.
- Duplicate feature.
- Invalid numerical value.
- Model loading failure.
- Inference failure.

Do not silently fill missing features with zero or arbitrary defaults.

#### D. Health checking

Implement the standard gRPC health checking protocol if practical.

The service must report whether it is ready to serve predictions, not merely whether its process is running.

---

## 5. Protobuf contract

Create `proto/shipment.proto`.

The protobuf contract must support:

- Both stock models.
- Model discovery.
- Engineered feature input.
- Multiclass prediction output.
- Class probabilities.
- SHAP explanations.
- Model metadata.
- Timestamps.

Use strongly typed protobuf messages.

Represent feature inputs as named numerical values so the service can validate them against each model's manifest.

Represent class probabilities and SHAP contributions using repeated structured messages.

Do not use an arbitrary JSON string as the primary prediction request or response.

The generated gRPC service must be usable with `grpcurl`.

### Prediction class mapping

Preserve the mapping used in the actual training notebooks.

The expected output labels are:

- `STILL`
- `UP`
- `DOWN`

Do not assume the model's integer encoding without inspecting the training code.

### Probability requirements

Return the probability for all three classes.

Example:

- STILL: 0.31
- UP: 0.36
- DOWN: 0.33

Probabilities must come from the fitted model's prediction probabilities, not fabricated values.

They should sum to approximately 1.0.

---

## 6. Prediction response and SHAP

The prediction response should be structured so that the future Go backend can consume it and pass relevant information to the LLM explanation agent.

Example logical JSON representation:

```json
{
  "ticker": "0097.KL",
  "prediction": "UP",
  "probabilities": {
    "STILL": 0.31,
    "UP": 0.36,
    "DOWN": 0.33
  },
  "model": {
    "name": "XGBoost",
    "version": "vitrox-v1",
    "prediction_horizon": 5
  },
  "explanation": {
    "predicted_class_shap": [
      {
        "feature": "rsi",
        "feature_value": 62.5,
        "shap_value": 0.18
      }
    ],
    "feature_values": {}
  },
  "metadata": {
    "prediction_timestamp": "2026-11-30T00:00:00+08:00",
    "experimental": true
  }
}
```

This is a logical representation. The actual transport contract must use protobuf messages.

### SHAP requirements

1. Use the SHAP methodology compatible with the actual fitted XGBoost model.
2. Return SHAP contributions for the predicted class.
3. Preserve the feature names.
4. Include the corresponding feature values.
5. Ensure the SHAP values are correctly indexed for the predicted class.
6. Document the SHAP output's scale and interpretation.
7. Do not confuse raw model margins with probability-space SHAP values.

The SHAP output must be traceable to the same prediction returned by the model.

Do not fabricate explanations if SHAP computation fails. Return an appropriate error or explicitly mark the explanation unavailable.

---

## 7. Model registry

Implement a format-agnostic model registry that loads both stock models. The
artifact loader reads only `manifest.json`; a predictor factory injected by
`cli.py` builds the backend-specific predictor from the artifact directory.

The registry must:

- Load Maybank independently.
- Load ViTrox independently.
- Associate each model with its own manifest.
- Validate feature schemas.
- Prevent one ticker from accidentally loading another ticker's model.
- Expose model metadata to GetModelInfo.
- Avoid repeatedly loading model files for every prediction.

Use the ticker to select the appropriate model.

Do not hardcode feature order separately in multiple modules. The manifest must be the source of truth.

---

## 8. Testing requirements

The service must be testable without the Go backend.

### Required tests

**Model loading**
- Maybank model loads.
- ViTrox model loads.
- Unsupported models are rejected.
- Model metadata matches the manifests.

**Feature validation**
- Correct features are accepted.
- Missing features are rejected.
- Unexpected features are rejected.
- Duplicate features are rejected.
- Incorrect feature counts are rejected.
- NaN and infinity are rejected.

**Prediction**
- Maybank produces a valid prediction.
- ViTrox produces a valid prediction.
- All three class probabilities are returned.
- Probabilities sum approximately to one.
- Prediction labels match the trained class mapping.

**SHAP**
- SHAP values correspond to the predicted class.
- Feature names match the manifest.
- Feature values match the request.
- SHAP output is finite.

**gRPC**
- GetModelInfo works for both tickers.
- Predict works for both tickers.
- Invalid requests return meaningful errors.
- Health checking works.

Where possible, compare service predictions against direct predictions from the loaded model using identical feature inputs.

---

## 9. Local execution and testing

Provide clear instructions to:

1. Install dependencies.
2. Generate Python protobuf and gRPC files.
3. Export the production models.
4. Start the gRPC server.
5. Inspect available models.
6. Submit a prediction request.
7. Test invalid requests.

Use environment variables for configuration such as:

- `GRPC_HOST`
- `GRPC_PORT`
- `MODEL_ARTIFACT_DIR`

Do not require a Go backend to start the service.

### grpcurl testing

Enable gRPC reflection in the development environment.

Provide working grpcurl examples for:

- Listing available services.
- Listing service methods.
- Retrieving Maybank model information.
- Retrieving ViTrox model information.
- Sending a Maybank prediction.
- Sending a ViTrox prediction.

Use actual feature names and valid example numerical values obtained from the notebooks or generated test fixtures. Never invent feature schemas.

Document the commands in README.md.

---

## 10. Engineering standards

- Use Python type hints.
- Keep inference separate from gRPC transport logic.
- Use structured logging.
- Handle exceptions explicitly.
- Avoid duplicated feature definitions.
- Keep protobuf definitions version-controlled.
- Make model versions explicit.
- Keep model artifacts outside source code.
- Add tests for all critical inference paths.
- Keep dependencies minimal.
- Follow the existing repository's conventions.
- Do not rewrite existing training notebooks unnecessarily.

Do not introduce a new ML architecture or replace XGBoost.

Do not add LLM integration to the Python inference service. The future Go backend will handle LLM orchestration.

---

## 11. Definition of Done

The shipment is complete only when all conditions below are satisfied.

- [ ] Maybank model trained on all eligible available historical data.
- [ ] ViTrox model trained on all eligible available historical data.
- [ ] Both production model artifacts exported.
- [ ] Separate feature manifests generated.
- [ ] Exact trained feature schemas verified.
- [ ] `shipment.proto` created.
- [ ] Python gRPC server implemented.
- [ ] GetModelInfo works for both stocks.
- [ ] Predict works for both stocks.
- [ ] Three class probabilities returned.
- [ ] Predicted-class SHAP values returned.
- [ ] Model metadata returned.
- [ ] Invalid features properly rejected.
- [ ] Unit tests pass.
- [ ] gRPC integration tests pass.
- [ ] grpcurl examples tested successfully.
- [ ] README contains complete local setup and testing instructions.
- [ ] No Go backend integration performed.

## 12. Execution strategy

Work in this order:

1. Inspect both notebooks and document their exact feature schemas.
2. Confirm the selected model configurations and prediction policies.
3. Implement production model export and full-data retraining.
4. Generate the two model manifests.
5. Define the protobuf contract.
6. Implement the model registry.
7. Implement inference and feature validation.
8. Implement SHAP explanations.
9. Implement the gRPC server.
10. Generate protobuf Python bindings.
11. Run unit and integration tests.
12. Test both models using grpcurl.
13. Write the final README.

Do not skip validation steps to reach deployment faster.

If an existing notebook does not contain sufficient information to safely produce a production artifact, report the missing information instead of making assumptions.

**Final objective:** Deliver two independently loaded, fully trained XGBoost models behind one working Python gRPC service, ready for future integration with the PutraTrade Go backend.