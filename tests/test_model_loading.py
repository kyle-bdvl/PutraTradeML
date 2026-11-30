"""Model loading and manifest verification tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from putratrademl.domain.errors import ModelNotFoundError
from putratrademl.adapters.outbound.registry import ModelRegistry

TICKERS = ("1155.KL", "0097.KL")


def test_maybank_and_vitrox_models_load(registry: ModelRegistry) -> None:
    assert registry.is_ready()
    assert set(registry.available_tickers()) == set(TICKERS)
    for ticker in TICKERS:
        model = registry.get(ticker)
        assert model.manifest.ticker == ticker
        assert model.model_path is not None and model.model_path.is_file()
        assert model.feature_names == list(model.manifest.feature_names)


def test_unsupported_ticker_is_rejected(registry: ModelRegistry) -> None:
    with pytest.raises(ModelNotFoundError):
        registry.get("0001.KL")
    with pytest.raises(ModelNotFoundError):
        registry.get("")


def test_metadata_matches_manifests(registry: ModelRegistry, artifact_dir: Path) -> None:
    for slug, ticker in (("maybank", "1155.KL"), ("vitrox", "0097.KL")):
        payload = json.loads((artifact_dir / slug / "manifest.json").read_text(encoding="utf-8"))
        manifest = registry.get(ticker).manifest
        assert manifest.ticker == payload["ticker"]
        assert manifest.model_version == payload["model_version"]
        assert list(manifest.feature_names) == payload["feature_names"]
        assert manifest.class_mapping == payload["class_mapping"]
        assert manifest.prediction_horizon == payload["prediction_horizon"]
        assert manifest.prediction_policy == payload["prediction_policy"]
        assert manifest.training_data_cutoff == payload["training_data_cutoff"]


def test_booster_feature_order_matches_manifest(registry: ModelRegistry) -> None:
    for ticker in TICKERS:
        model = registry.get(ticker)
        assert model.feature_names == list(model.manifest.feature_names)
