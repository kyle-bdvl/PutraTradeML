"""Retrain and export the two production XGBoost artifacts.

The feature engineering, labels, hyperparameters and decision policies here
are transcribed directly from the training notebooks:

* notebooks/maybank_xgboost_prediction_multiclassifier.ipynb
* notebooks/vitrox_xgboost_prediction_multiclassifier.ipynb

No fresh hyperparameter optimisation is performed. Historical test results
are documented separately in docs/historical_evaluation.md and are NOT
reported as evidence of performance for these full-data production models.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import ta
import yfinance as yf
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from putratrademl.shipment.schemas import ModelManifest

KLCI_TICKER = "^KLSE"
HORIZON = 5
UP_THRESHOLD = 0.010
DOWN_THRESHOLD = -0.010
RANDOM_STATE = 42
CLASS_MAPPING = {"STILL": 0, "UP": 1, "DOWN": 2}
LABEL_NAMES = {index: label for label, index in CLASS_MAPPING.items()}
SHAP_SCALE = (
    "Raw class-margin contributions (log-odds-like). For the predicted class, "
    "base value + sum(feature contributions) = model margin; these are not "
    "probability percentage points."
)


@dataclass(frozen=True)
class StockConfig:
    slug: str
    stock_name: str
    ticker: str
    start_date: str
    relative_prefix: str
    model_version: str
    n_estimators: int
    n_jobs: int
    params: dict[str, Any]
    prediction_policy: str
    confidence_threshold: float | None
    secondary_prediction_policy: dict[str, Any] | None


STOCKS: tuple[StockConfig, ...] = (
    StockConfig(
        slug="maybank",
        stock_name="Maybank",
        ticker="1155.KL",
        start_date="2010-01-01",
        relative_prefix="maybank",
        model_version="maybank_xgboost_multiclassifier_baseline12_v1",
        n_estimators=50,
        n_jobs=-1,
        params={
            "learning_rate": 0.0522,
            "max_depth": 2,
            "min_child_weight": 25,
            "subsample": 0.6811,
            "colsample_bytree": 0.6535,
            "gamma": 0.0946,
            "reg_alpha": 1.4216,
            "reg_lambda": 1.9405,
        },
        prediction_policy="directional_confidence_threshold",
        confidence_threshold=0.3673,
        secondary_prediction_policy=None,
    ),
    StockConfig(
        slug="vitrox",
        stock_name="ViTrox",
        ticker="0097.KL",
        start_date="2019-01-01",
        relative_prefix="vitrox",
        model_version="vitrox_xgboost_multiclassifier_baseline12_v1",
        n_estimators=30,
        n_jobs=1,
        params={
            "learning_rate": 0.0410,
            "max_depth": 2,
            "min_child_weight": 34,
            "subsample": 0.8038,
            "colsample_bytree": 0.7085,
            "gamma": 0.5335,
            "reg_alpha": 0.1445,
            "reg_lambda": 4.6808,
        },
        prediction_policy="argmax",
        confidence_threshold=None,
        secondary_prediction_policy={
            "name": "directional_confidence_threshold",
            "threshold": 0.3500,
            "note": (
                "Evaluated separately in the notebook; not the primary "
                "prediction policy for this production artifact."
            ),
        },
    ),
)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def clean_ohlcv(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Keep valid, positive-volume OHLCV rows (notebook methodology)."""
    ohlcv_cols = ["Open", "High", "Low", "Close", "Volume"]
    before = len(df)
    df = df.dropna(subset=ohlcv_cols)
    df = df[df["Volume"] > 0]
    print(f"[{name}] dropped {before - len(df)} invalid OHLCV rows of {before}")
    return df.sort_index()


def build_pruned_features(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Rebuild the exact 12-signal feature family from the training notebooks."""
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    feat = pd.DataFrame(index=df.index)
    feat["rsi_14"] = ta.momentum.RSIIndicator(close, window=14).rsi()
    macd = ta.trend.MACD(close)
    feat["macd_diff"] = macd.macd_diff()

    sma_20 = ta.trend.SMAIndicator(close, window=20).sma_indicator()
    sma_50 = ta.trend.SMAIndicator(close, window=50).sma_indicator()
    feat["price_to_sma20"] = close / sma_20 - 1
    feat["sma20_to_sma50"] = sma_20 / sma_50 - 1

    feat["adx_14"] = ta.trend.ADXIndicator(high, low, close, window=14).adx()
    feat["ret_std_10"] = close.pct_change().rolling(10).std()
    feat["volume_sma_ratio"] = volume / volume.rolling(20).mean() - 1

    if prefix:
        feat = feat.add_prefix(prefix)
    return feat


def load_aligned_data(ticker: str, start_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download stock and KLCI history and align them on shared trading dates."""
    stock_raw = _flatten_columns(
        yf.download(ticker, start=start_date, end=None, auto_adjust=True, progress=False)
    )
    klci_raw = _flatten_columns(
        yf.download(KLCI_TICKER, start=start_date, end=None, auto_adjust=True, progress=False)
    )
    if stock_raw.empty or klci_raw.empty:
        raise RuntimeError(f"No history returned for {ticker} or {KLCI_TICKER}")

    stock = clean_ohlcv(stock_raw, ticker)
    klci = clean_ohlcv(klci_raw, KLCI_TICKER)
    common_dates = stock.index.intersection(klci.index)
    if common_dates.empty:
        raise RuntimeError(f"No overlapping trading dates for {ticker} and {KLCI_TICKER}")
    return stock.loc[common_dates].sort_index(), klci.loc[common_dates].sort_index()


def build_dataset(stock: pd.DataFrame, klci: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Create exact engineered features and 5-day forward labels."""
    stock_feat = build_pruned_features(stock)
    klci_feat = build_pruned_features(klci, prefix="klci_")
    klci_selected = klci_feat[["klci_price_to_sma20", "klci_macd_diff", "klci_ret_std_10"]]

    features = stock_feat.join(klci_selected, how="inner")
    stock_ret = stock["Close"].pct_change()
    klci_ret = klci["Close"].pct_change()
    features[f"{prefix}_vs_klci_ret_5d"] = (
        stock_ret.rolling(5).mean() - klci_ret.rolling(5).mean()
    )
    features[f"{prefix}_vs_klci_rsi_diff"] = (
        stock_feat["rsi_14"] - klci_feat["klci_rsi_14"]
    )
    features = features.replace([np.inf, -np.inf], np.nan)

    forward_return = (stock["Close"].shift(-HORIZON) / stock["Close"]) - 1
    target = pd.Series(0.0, index=stock.index, dtype=float)
    target[forward_return.isna()] = np.nan
    target[forward_return > UP_THRESHOLD] = 1.0
    target[forward_return < DOWN_THRESHOLD] = 2.0

    dataset = features.join(target.rename("target_signal"), how="inner")
    dataset = dataset.replace([np.inf, -np.inf], np.nan).dropna()
    if dataset.empty:
        raise RuntimeError("Training dataset is empty after warm-up/horizon filtering")
    dataset["target_signal"] = dataset["target_signal"].astype(int)
    return dataset


def expected_feature_names(prefix: str) -> list[str]:
    return [
        "rsi_14",
        "macd_diff",
        "price_to_sma20",
        "sma20_to_sma50",
        "adx_14",
        "ret_std_10",
        "volume_sma_ratio",
        "klci_price_to_sma20",
        "klci_macd_diff",
        "klci_ret_std_10",
        f"{prefix}_vs_klci_ret_5d",
        f"{prefix}_vs_klci_rsi_diff",
    ]


def export_stock(config: StockConfig, artifact_dir: Path) -> Path:
    stock, klci = load_aligned_data(config.ticker, config.start_date)
    dataset = build_dataset(stock, klci, config.relative_prefix)

    feature_names = expected_feature_names(config.relative_prefix)
    if list(dataset.columns[:-1]) != feature_names:
        raise RuntimeError(
            f"Feature order mismatch for {config.ticker}: "
            f"got {list(dataset.columns[:-1])}, expected {feature_names}"
        )

    X = dataset[feature_names]
    y = dataset["target_signal"]
    sample_weights = compute_sample_weight("balanced", y)

    hyperparameters: dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "random_state": RANDOM_STATE,
        "n_jobs": config.n_jobs,
        "n_estimators": config.n_estimators,
        **config.params,
    }
    model = XGBClassifier(**hyperparameters)
    model.fit(X, y, sample_weight=sample_weights)

    output_dir = artifact_dir / config.slug
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.json"
    model.save_model(str(model_path))

    rng = np.random.default_rng(RANDOM_STATE)
    background_size = min(100, len(X))
    background_rows = rng.choice(len(X), size=background_size, replace=False)
    np.save(output_dir / "shap_background.npy", X.to_numpy(dtype=np.float64)[background_rows])

    example_features = {
        name: float(X.iloc[-1][name]) for name in feature_names
    }
    (output_dir / "example_features.json").write_text(
        json.dumps(example_features, indent=2) + "\n", encoding="utf-8"
    )

    class_counts = y.value_counts(normalize=True).sort_index()
    manifest_payload: dict[str, Any] = {
        "ticker": config.ticker,
        "stock_name": config.stock_name,
        "model_name": "XGBoost",
        "model_version": config.model_version,
        "model_type": "xgboost.XGBClassifier",
        "feature_names": feature_names,
        "class_mapping": CLASS_MAPPING,
        "prediction_horizon": HORIZON,
        "label_thresholds": {
            "up": UP_THRESHOLD,
            "down": DOWN_THRESHOLD,
        },
        "prediction_policy": config.prediction_policy,
        "confidence_threshold": config.confidence_threshold,
        "secondary_prediction_policy": config.secondary_prediction_policy,
        "hyperparameters": hyperparameters,
        "training_data_start": str(dataset.index.min().date()),
        "training_data_end": str(dataset.index.max().date()),
        "training_data_cutoff": str(dataset.index.max().date()),
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(dataset)),
        "training_class_distribution": {
            LABEL_NAMES[int(index)]: float(value) for index, value in class_counts.items()
        },
        "model_artifact_format": "xgboost-json",
        "shap_config": {
            "method": "native_tree_pred_contribs",
            "api": "XGBoost Booster.predict(pred_contribs=True)",
            "background_file": "shap_background.npy",
            "background_used": False,
            "output_layout": "(samples, features, classes) after transpose of XGBoost 3.x output",
            "predicted_class_indexing": "class axis follows class_mapping integer values",
            "scale": SHAP_SCALE,
        },
        "historical_evaluation_reference": "docs/historical_evaluation.md",
    }
    ModelManifest.from_dict(manifest_payload)  # fail fast if manifest schema drifts
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"[{config.slug}] trained rows={len(dataset)} "
        f"dates={dataset.index.min().date()}..{dataset.index.max().date()} "
        f"trees={config.n_estimators} artifacts={output_dir}"
    )
    return output_dir


def main(argv: list[str] | None = None) -> int:
    default_artifact_dir = Path(__file__).resolve().parent.parent / "artifacts"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=default_artifact_dir)
    parser.add_argument(
        "--stock",
        choices=[config.slug for config in STOCKS],
        action="append",
        help="Export only the named stock (repeatable). Default: both.",
    )
    args = parser.parse_args(argv)

    selected = set(args.stock or [config.slug for config in STOCKS])
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    for config in STOCKS:
        if config.slug in selected:
            export_stock(config, args.artifact_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
