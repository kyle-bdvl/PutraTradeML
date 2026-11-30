# Historical notebook evaluation (reference only)

These results were recorded in the original training notebooks **before** the
production artifacts were regenerated on the full eligible history. They are
kept for provenance and methodology comparison only.

They are **not** an independent performance estimate for the shipped
`artifacts/` models: those models were refit on all eligible data through
2026-11-20, so the old test windows are now part of their training data.

## Shared setup

- Labels: `STILL = 0`, `UP = 1`, `DOWN = 2`.
- Horizon: 5 trading days.
- Label thresholds: `UP` when forward return `> +1.0%`, `DOWN` when `< -1.0%`,
  otherwise `STILL`.
- Chronological splits with a 5-bar purge/embargo gap.
- Balanced class sample weights via `compute_sample_weight("balanced", y)`.
- 12 engineered features per stock: 7 stock technicals, 3 KLCI market-context
  features, and 2 stock-vs-KLCI relative features.

## Maybank (`1155.KL`)

Source: `notebooks/maybank_xgboost_prediction_multiclassifier.ipynb`.

Historical split: train 2010-03-18 → 2020-03-10 (2,434 rows), validation
2020-03-19 → 2023-07-20 (808 rows), test 2023-07-28 → 2026-11-20 (813 rows).

Selected hyperparameters (Optuna, 50 trials, 4-fold purged walk-forward mean
macro F1 = 0.3832):

| Parameter | Value |
| --- | --- |
| learning_rate | 0.0522 |
| max_depth | 2 |
| min_child_weight | 25 |
| subsample | 0.6811 |
| colsample_bytree | 0.6535 |
| gamma | 0.0946 |
| reg_alpha | 1.4216 |
| reg_lambda | 1.9405 |
| best_iteration | 50 |
| confidence_threshold | 0.3673 |

Historical test results using the selected directional-confidence policy:

| Metric | Value |
| --- | --- |
| Accuracy | 0.5141 |
| Precision (macro) | 0.4228 |
| Recall (macro) | 0.4164 |
| F1 (macro) | 0.4184 |
| ROC-AUC (OvR macro) | 0.5811 |
| Always-`STILL` baseline accuracy | 0.5658 |

Rolling purged walk-forward (23 folds, 2015-05-07 → 2026-11-20, 2,805 bars):
accuracy 0.5191, macro F1 0.3395, ROC-AUC 0.5483.

Selected production policy: `directional_confidence_threshold` at 0.3673.
`UP`/`DOWN` is emitted only when the directional probability clears the
threshold and beats the opposite direction; otherwise `STILL`.

## ViTrox (`0097.KL`)

Source: `notebooks/vitrox_xgboost_prediction_multiclassifier.ipynb`.

Historical split: train 2019-03-19 → 2023-10-23 (1,117 rows), validation
2023-10-31 → 2025-05-05 (369 rows), test 2025-05-14 → 2026-11-20 (374 rows).

Selected hyperparameters (Optuna, 50 trials, 4-fold purged walk-forward mean
macro F1 = 0.1642); tree count frozen at the median non-zero early-stopping
round across selection folds:

| Parameter | Value |
| --- | --- |
| learning_rate | 0.0410 |
| max_depth | 2 |
| min_child_weight | 34 |
| subsample | 0.8038 |
| colsample_bytree | 0.7085 |
| gamma | 0.5335 |
| reg_alpha | 0.1445 |
| reg_lambda | 4.6808 |
| n_estimators | 30 |
| confidence_threshold (secondary policy only) | 0.3500 |

Historical test results, primary `argmax` classifier:

| Metric | Value |
| --- | --- |
| Accuracy | 0.3904 |
| Precision (macro) | 0.4214 |
| Recall (macro) | 0.4102 |
| F1 (macro) | 0.3576 |
| Log loss | 1.0937 |
| Brier (summed) | 0.6636 |
| ROC-AUC (OvR macro) | 0.5468 |
| Always-`UP` baseline accuracy | 0.4866 |

Separate directional-confidence policy (not the primary production rule):
accuracy 0.3636, precision 0.4220, recall 0.4010, macro F1 0.3376.

Selected production policy: `argmax`. The directional threshold was evaluated
separately and is recorded in the manifest as
`secondary_prediction_policy`; it is not used by the service.

## SHAP methodology carried into production

- Maybank notebook: `shap.TreeExplainer(final_model)` on the held-out test set,
  shape `(samples, features, classes)`.
- ViTrox notebook: native `Booster.predict(pred_contribs=True)` with shape
  `(samples, classes, features + 1)`, transposed to
  `(samples, features, classes)`.

The service uses the native `pred_contribs` path for both models (XGBoost 3.4.1
with SHAP 0.54.1). Contributions are on the **raw class-margin** scale; they
add to the class base value to reproduce the model margin, not a probability.
Each response returns only the slice for the predicted class.
