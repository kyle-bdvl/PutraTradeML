# PutraTrade ViTrox XGBoost Notebook --- Recommended Changes

This document is a change plan for:

`notebooks/vitrox_xgboost_prediction_multiclassifier.ipynb`

The goal is to improve the reliability of the experiment and make the
model's UP / DOWN / STILL predictions easier to evaluate and explain.
The priority is **trustworthy evaluation and explainability**, not
maximizing simulated trading returns.

------------------------------------------------------------------------

## 1. Fix the prediction decision rule

### Problem

The current `predict_with_confidence()` logic checks only `P(UP)` and
`P(DOWN)`. It assigns STILL whenever neither directional probability
passes the threshold.

That means it can predict UP even when STILL has the highest
probability. For example:

    STILL     UP   DOWN Current result (threshold 0.366)   Argmax result
  ------- ------ ------ ---------------------------------- ---------------
     0.60   0.38   0.02 UP                                 STILL

This makes the output different from a normal three-class classifier.

### Change

Keep two separate prediction methods and report them separately:

**A. Standard three-class prediction**

``` python
y_pred_argmax = np.argmax(proba_matrix, axis=1)
```

This selects the class with the highest predicted probability.

**B. Directional-confidence policy**

Keep the existing threshold policy only if the intended meaning is:

> Predict UP or DOWN only when the model is sufficiently confident;
> otherwise return STILL.

Rename it to something explicit, such as
`predict_with_directional_threshold()`. Document that this is a decision
policy, not ordinary argmax classification.

### Evaluate both

For both methods, report:

-   Accuracy
-   Macro precision
-   Macro recall
-   Macro F1
-   Confusion matrix
-   Per-class precision, recall and F1
-   One-vs-rest ROC-AUC, where it can be calculated

Do not compare the threshold policy's metrics with argmax metrics as
though they were the same prediction method.

------------------------------------------------------------------------

## 2. Re-run the notebook from a clean kernel

### Problem

The saved outputs in the GitHub notebook do not consistently match the
current code or the newer metrics reported during analysis. Some saved
class-distribution and baseline outputs also disagree with each other.

The rolling walk-forward section also ends with:

``` text
ValueError: need at least one array to concatenate
```

at:

``` python
wf_probs_arr = np.vstack(wf_probs_all)
```

This indicates that `wf_probs_all` is empty when the stacking operation
runs. It may be caused by stale execution state, a dataset that is
shorter than expected at runtime, or cells being run out of order.

### Change

1.  Restart the Jupyter kernel.
2.  Clear all notebook outputs.
3.  Run every cell from top to bottom.
4.  Save the notebook only after the complete run finishes.
5.  Confirm that the displayed outputs all come from the same execution.

Add checks before stacking walk-forward predictions:

``` python
print("Dataset rows:", len(dataset))
print("Walk-forward folds:", len(wf_probs_all))

if not wf_probs_all:
    raise ValueError(
        "No walk-forward folds were generated. "
        "Check dataset length, window size, test step and loop boundaries."
    )

wf_probs_arr = np.vstack(wf_probs_all)
```

Also print the number of generated folds inside the loop or immediately
after it.

### Acceptance check

The notebook should contain one internally consistent set of:

-   Dataset row counts and date ranges
-   Train / validation / test class distributions
-   Baseline metrics
-   Model metrics
-   Walk-forward fold count and results

Do not use old saved outputs to support conclusions about the current
code.

------------------------------------------------------------------------

## 3. Make validation use clearer and more independent

### Current setup

Optuna tuning uses a time-series cross-validation process over the
combined training and validation data. The final model is then fitted on
the training set and uses the validation set for early stopping.

The test set remains separate, which is good. However, validation data
is involved in both model selection and early stopping, so validation
metrics are not an independent estimate of generalization.

### Recommended change

For the next iteration, use a clearly separated process:

1.  **Training period:** fit candidate models.
2.  **Validation period / walk-forward folds:** tune hyperparameters and
    select the model configuration.
3.  **Final fit:** fit the selected configuration using the permitted
    pre-test data, with a documented early-stopping strategy.
4.  **Test period:** evaluate once, after all choices are fixed.

For a stronger evaluation, use nested chronological validation:

-   The outer chronological fold estimates performance on a later unseen
    period.
-   The inner chronological folds tune hyperparameters using only data
    before that outer fold's test period.

If nested validation is too expensive, keep the current approach but
clearly label validation results as model-selection results rather than
independent performance estimates.

Do not use the final test period to select features, thresholds,
hyperparameters or decision rules.

------------------------------------------------------------------------

## 4. Prevent leakage in the historical rolling walk-forward experiment

### Problem

The rolling walk-forward section uses `xgb_best_params` and
`CONFIDENCE_THRESHOLD` selected earlier using data that includes later
historical periods.

If those globally selected values are then used to evaluate earlier
walk-forward folds, information from the future has influenced the
earlier folds' model configuration.

This does not necessarily contaminate the separate final holdout test,
but it makes the full historical rolling walk-forward result optimistic
as a simulation of what could have been known at each point in time.

### Change

For a strict historical walk-forward evaluation, each fold must use only
information available before that fold's test period:

-   Tune hyperparameters using only that fold's past training data, or
    freeze parameters selected using an earlier development period.
-   Calibrate any confidence threshold using only that fold's past data.
-   Do not use future folds or the full dataset to select a threshold.

A practical alternative is to use `argmax` predictions for the rolling
evaluation. This avoids carrying a globally optimized confidence
threshold into every historical fold.

Document exactly how each fold obtains its parameters and threshold.

------------------------------------------------------------------------

## 5. Test feature improvements as controlled experiments

Do not replace the existing feature set immediately. Keep the current
12-feature model as the baseline and compare one change at a time.

### Existing feature set

-   `rsi_14`
-   `macd_diff`
-   `price_to_sma20`
-   `sma20_to_sma50`
-   `adx_14`
-   `ret_std_10`
-   `volume_sma_ratio`
-   `klci_price_to_sma20`
-   `klci_macd_diff`
-   `klci_ret_std_10`
-   `vitrox_vs_klci_ret_5d`
-   `vitrox_vs_klci_rsi_diff`

### Experiment A: Normalize MACD histogram features

The current `macd_diff` and `klci_macd_diff` are absolute price-scale
values. Their magnitude can vary with the stock's price level.

Test normalized versions:

``` python
feat["macd_diff_pct"] = macd.macd_diff() / close
feat["klci_macd_diff_pct"] = klci_macd.macd_diff() / klci_close
```

Use the same historical data and evaluation splits as the baseline.
Compare the normalized version against the original rather than assuming
it is better.

### Experiment B: Add RSI momentum changes

Test whether changes in RSI provide useful information beyond the
current RSI level:

``` python
feat["rsi_change_1d"] = feat["rsi_14"].diff(1)
feat["rsi_change_5d"] = feat["rsi_14"].diff(5)
```

Add these as a separate experiment. Do not add many new features at
once.

### Suggested experiment table

  -----------------------------------------------------------------------
  Experiment              Feature change          Purpose
  ----------------------- ----------------------- -----------------------
  Baseline                Existing 12 features    Reference result

  A                       Normalize both MACD     Reduce price-scale
                          histogram features      dependence

  B                       Add RSI 1-day and 5-day Capture momentum
                          changes                 direction

  C                       A + B                   Check whether the
                                                  combination helps
  -----------------------------------------------------------------------

Compare macro F1, per-class recall, confusion matrices, fold-to-fold
stability and calibration. Prefer a feature change only if it improves
results consistently across chronological folds, not just one test
period.

------------------------------------------------------------------------

## 6. Review the target definition, but keep it fixed for the first comparison

### Current target

The notebook uses a five-trading-day forward return:

``` python
HORIZON = 5
UP_THRESHOLD = 0.010
DOWN_THRESHOLD = -0.010

forward_return = (
    vitrox_clean["Close"].shift(-HORIZON)
    / vitrox_clean["Close"]
    - 1
)
```

The labels are:

-   `UP`: forward return greater than +1%
-   `DOWN`: forward return less than -1%
-   `STILL`: forward return between -1% and +1%

This is a reasonable starting definition for a five-trading-day movement
classifier.

### Change

Do not change the target at the same time as the feature experiments.
Otherwise, it becomes difficult to tell which change caused a metric
difference.

After establishing a clean baseline, you can separately test whether the
±1% boundaries make sense for ViTrox's volatility. If you test
alternative thresholds, report the class distribution for every
threshold and select thresholds using training / validation data only.

Keep the label names `UP`, `DOWN` and `STILL`. They describe predicted
price movement; they are not BUY / SELL / HOLD recommendations.

------------------------------------------------------------------------

## 7. Correct the trading simulation's execution assumptions

### Problem

The simulation currently uses:

``` python
daily_actual_return = (
    vitrox_clean["Close"].pct_change().shift(-1).loc[test_df.index]
)
```

This effectively applies a signal generated using the close of day *t*
to the close-to-close return from day *t* to day *t+1*. That assumes
execution at the same closing price used to generate the signal.

In a realistic workflow, the model cannot observe the final closing
price and then also guarantee a trade at that exact price.

### Change

Choose and document an executable assumption. For example:

-   Generate the prediction after day *t* closes.
-   Enter at day *t+1* open.
-   Exit according to the chosen holding rule using a later executable
    price.
-   Include transaction costs, slippage and any relevant trading
    constraints.

Be careful with overnight price gaps between the signal close and
next-day open.

Also document the holding logic. The current
`signals_to_holding_positions()` behavior appears to renew or reset a
five-day holding period when another directional signal occurs. STILL
appears to keep an existing position until its holding period expires.
That is a rolling position policy, not simply one independent five-day
trade per signal.

If the main objective is model explainability rather than trading
profitability, keep this simulation secondary. Do not use simulated
returns as the only measure of whether the classifier is useful.

------------------------------------------------------------------------

## 8. Improve probability evaluation

Accuracy and macro F1 alone do not tell you whether the predicted
probabilities are trustworthy.

Add probability-quality metrics where practical:

-   Multiclass log loss
-   Multiclass Brier score, with the definition used stated clearly
-   Reliability / calibration plots, one-vs-rest by class
-   Predicted class probabilities alongside actual labels

For example, inspect whether predictions assigned a 70% probability of
UP are actually UP approximately 70% of the time over a sufficiently
large sample.

Do not interpret a model probability such as `0.70` as a guaranteed 70%
chance unless calibration has been assessed.

This is especially important because PutraTrade will pass prediction
probabilities and SHAP explanations to an LLM. The LLM should explain
the model output, not make an uncalibrated probability sound certain.

------------------------------------------------------------------------

## 9. Make SHAP explanations faithful to the model

For each prediction, retain:

-   The predicted class: `UP`, `DOWN` or `STILL`
-   The probability for each of the three classes
-   The feature values used for that prediction
-   The SHAP values for the relevant class
-   The model version and prediction timestamp

For a multiclass XGBoost model, make sure the SHAP values being sent to
the LLM correspond to the correct class output. Do not mix UP-class SHAP
values with DOWN-class probabilities.

The LLM should be instructed to:

1.  Explain the strongest positive and negative feature contributions
    for the predicted class.
2.  Use the actual feature values and SHAP contributions supplied by the
    backend.
3.  Explain that SHAP contributions describe how features influenced
    this model prediction, not proof of causation.
4.  Avoid inventing news, company events or financial explanations not
    present in the supplied data.
5.  State uncertainty clearly, especially when class probabilities are
    close.
6.  Never turn `UP` into an automatic BUY recommendation or `DOWN` into
    an automatic SELL recommendation.

------------------------------------------------------------------------

## 10. Recommended order of work

Complete the changes in this order so that each experiment has a
trustworthy reference point.

-   [ ] **First:** fix the prediction logic and report argmax separately
    from the directional threshold policy.
-   [ ] **Second:** restart the kernel, clear outputs and run the
    complete notebook from top to bottom.
-   [ ] **Third:** fix the empty walk-forward fold handling and verify
    the fold count.
-   [ ] **Fourth:** document the validation, tuning and early-stopping
    procedure.
-   [ ] **Fifth:** prevent future information from influencing
    historical walk-forward parameters and thresholds.
-   [ ] **Sixth:** preserve the current 12-feature baseline and run the
    MACD normalization experiment.
-   [ ] **Seventh:** run the RSI-change experiment separately.
-   [ ] **Eighth:** add probability calibration evaluation.
-   [ ] **Ninth:** correct the trading simulation's entry / exit
    assumptions if you intend to report its results.
-   [ ] **Tenth:** verify class-specific SHAP outputs and the LLM
    explanation contract.

------------------------------------------------------------------------

## Final recommendation

Do not make all the changes at once. The most important immediate fixes
are:

1.  **Correctly distinguish argmax classification from the
    directional-confidence policy.**
2.  **Get one clean, reproducible notebook run with consistent
    outputs.**
3.  **Make the walk-forward evaluation free from future-informed
    parameter selection.**
4.  **Keep the current 12-feature model as a baseline before testing
    feature changes.**

Only after those are done should you decide whether normalized MACD or
additional RSI features genuinely improve the model.

A model with modest performance but honest, reproducible evaluation is
more useful for PutraTrade than a model with impressive-looking metrics
produced by a flawed evaluation process.
