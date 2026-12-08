## Shipment service (2026-11-30)

- `ListModels` now returns only the loaded tickers; full model metadata remains on `GetModelInfo`.
- Restructured `src/putratrademl` into a hexagonal layout: `domain`, `services`, inbound gRPC adapter and outbound artifact/XGBoost adapters. gRPC contract and numeric outputs are unchanged (verified by `tests/golden`).
- Tightened the composition root: `cli.py` alone imports both adapter families, injects the predictor factory into a format-agnostic registry, and builds the single `PredictionService` consumed by the gRPC server. `build_server(config, service)` now receives that service instead of constructing a registry.
- Removed notebook `.bak` / `Zone.Identifier` leftovers.

# CHANGELOG — YTL Power 3-class notebook

Notebook: `notebooks/ytl_xgboost_prediction_multiclassifier_new.ipynb`
Reference: `patched_pipeline.py` (supplied while work was in progress; used for cross-checking).

"Before" values come from the notebook's previously saved outputs. "After" values come from a fresh `jupyter nbconvert --to notebook --execute --inplace` run; they match `python patched_pipeline.py data` to four decimals.

## Key metrics before → after

| Metric | Before | After |
|---|---|---|
| STILL share, Train / Valid / Test | 55.1% / 46.0% / 27.9% | 58.8% / 58.8% / 52.3% |
| Optuna best CV macro AUC | 0.5629 (early stopping on validation fold) | 0.5377 (no early stopping, tuned tree count) |
| OOF macro AUC | 0.5358 | 0.5038 |
| OOF directional AUC | not reported | 0.5046 |
| Test macro OvR AUC | 0.5531 | 0.5548 |
| Test directional AUC | not reported | 0.6197 |
| Test accuracy | 0.4119 (threshold 0.36) | 0.3881 (margin 0.05, 57.0% action rate) |
| Walk-forward mean fold AUC (std) | 0.5244 (0.0790), "pooled" 0.5354 | 0.5387 (0.0831), no pooled AUC |
| Walk-forward mean fold directional AUC | not reported | 0.5832 (std 0.1822); post-2024 folds 0.5322 |
| Simulation total return | +45.79% (same-close fills, uncompounded fees, cash counted in win rate) | -8.58% (1-bar lag, compounded fees, in-market win rate 48.69%) |
| Bootstrap p vs Buy & Hold / RSI+MACD | 0.3160 / 0.0940 (iid sign-flip) | 0.689 / 0.205 (moving-block, block 10) |
| Logistic Regression mean fold directional AUC | not reported | 0.6210 (higher than XGBoost's 0.5946) |

## Fixes

1. **Volatility-scaled target** — cells 0, 3, 13, 14: `0.7 * rolling(60) std(daily returns) * sqrt(5)`; NaN barriers dropped; removed every mention of the fixed ±2% label. Train/Test STILL share moved from 55.1%/27.9% to 58.8%/52.3%.
2. **Unbiased Optuna objective** — cells 18–23: no early stopping or `eval_set`; `n_estimators` tuned 30–300; `min_child_weight` 5–60; `make_xgb(params)`; removed `best_n_estimators`, `xgb_best_params`, MAX_ESTIMATORS=400, `EARLY_STOP_ROUNDS`. CV AUC fell 0.5629 → 0.5377 (the old number benefited from using the scoring fold for stopping).
3. **Margin decision rule** — cells 0, 18, 19, 23, 27, 36, 41, 45: threshold sweep and `CONFIDENCE_THRESHOLD` deleted; `predict_with_margin` with `MARGIN = 0.05` in evaluation, SHAP, simulation, walk-forward and ablation. Action rate 72.6% → 57.0%.
4. **Honest baselines** — cells 24, 25, 32–34: all three constant-class baselines plus random-from-dev-prior (500 draws) with accuracy and macro-F1. "Always STILL" drops from apparently useful in dev to 52.3% accuracy in Test.
5. **Ablation feature lists** — cell 49: explicit `["rsi_14","adx_14","ret_5d","ret_20d"]`; KLCI drop uses `if "klci" not in c`. Only-momentum variant now has 4 features, not 5.
6. **No pooled AUC** — cells 40, 41, 48, 49: report mean/std of per-fold AUC only. Headline walk-forward AUC 0.5387 ± 0.0831.
7. **Directional AUC** — cells 19, 23, 26, 27, 33, 41, 49: OOF 0.5046, Test 0.6197, per-fold mean 0.5832, ablation column added.
8. **Nested walk-forward** — cells 40, 41, 49: Optuna inside each fold (10 trials, `TimeSeriesSplit(3, gap=5)`), fixed `DEFAULT_PARAMS` for ablation, separate post-2024-02-19 summary (5 folds, AUC 0.5510, DirAUC 0.5322).
9. **Simulation fixes** — cells 35–39, 46, 47: 1-bar execution lag, in-market-only win rate, fees against previous equity with compounding, moving-block bootstrap (block 10), constant-STILL strategy removed, paired difference relabelled as mean daily difference. Return +45.79% → -8.58%; fees MYR 450 (uncompounded) → MYR 437.47 (compounded with fewer trades).
10. **True return spread** — cells 10, 12: `ytl_vs_klci_ret_5d = YTL Close.pct_change(5) - KLCI Close.pct_change(5)`.
11. **Hygiene** — cells 0, 2–5, 11, 30, 34: repo-relative `Path.cwd().parent / "data"`; all stale outputs cleared before execution; no global warning filter; no Yahoo download; only the one used KLCI feature computed; NumPy/IPython imports explicit; seaborn calls fixed so no warning leaks a local path into outputs. Grep confirms no `Users`, person name, or forbidden identifiers remain in the `.ipynb`.

## New subsection (Section 11.3)

Cells 50–51: sensitivity over `BARRIER_K` {0.5, 0.7, 1.0} and `RANDOM_STATE` {42, 7, 123}, with a reduced but equal search budget in every row.

| BARRIER_K | RANDOM_STATE | Test DirAUC | WF mean DirAUC | Sim return |
|---|---|---|---|---|
| 0.5 | 42 | 0.6111 | 0.5800 | +23.79% |
| 0.7 | 42 | 0.6332 | 0.5795 | +4.41% |
| 1.0 | 42 | 0.5937 | 0.6804 | -2.56% |
| 0.7 | 7 | 0.6413 | 0.5768 | +4.58% |
| 0.7 | 123 | 0.6461 | 0.5989 | +18.55% |

Spreads: Test DirAUC 0.0524, WF mean DirAUC 0.1036, simulation return 26.35 percentage points — the result is fragile, and no tradable edge is demonstrated.
