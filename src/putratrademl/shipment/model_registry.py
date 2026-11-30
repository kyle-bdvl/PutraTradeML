"""Ticker-keyed registry that loads each stock's model artifact exactly once."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xgboost import XGBClassifier

from putratrademl.shipment.schemas import ModelManifest

logger = logging.getLogger(__name__)

SUPPORTED_TICKERS = frozenset({"1155.KL", "0097.KL"})
TICKER_TO_SLUG = {"1155.KL": "maybank", "0097.KL": "vitrox"}


class ModelRegistryError(RuntimeError):
    """Base error for registry failures."""


class ModelNotFoundError(ModelRegistryError):
    """The requested ticker is not a supported model."""


class ModelLoadError(ModelRegistryError):
    """A supported model's artifact could not be loaded or verified."""


@dataclass(frozen=True)
class LoadedModel:
    """A verified model/artifact pair owned by exactly one ticker."""

    manifest: ModelManifest
    estimator: XGBClassifier
    model_path: Path
    manifest_path: Path

    @property
    def ticker(self) -> str:
        return self.manifest.ticker

    @property
    def booster(self) -> Any:
        return self.estimator.get_booster()


class ModelRegistry:
    """Eagerly load and verify all supported stock models."""

    def __init__(self, artifact_dir: Path | str) -> None:
        self.artifact_dir = Path(artifact_dir)
        self._models: dict[str, LoadedModel] = {}
        self._errors: dict[str, str] = {}

    def load(self) -> None:
        """Discover artifact directories and load each supported model."""
        self._models.clear()
        self._errors.clear()

        if not self.artifact_dir.is_dir():
            raise ModelRegistryError(f"Artifact directory not found: {self.artifact_dir}")

        for directory in sorted(path for path in self.artifact_dir.iterdir() if path.is_dir()):
            manifest_path = directory / "manifest.json"
            model_path = directory / "model.json"
            try:
                if not manifest_path.is_file():
                    raise ModelLoadError(f"Missing {manifest_path.name}")
                if not model_path.is_file():
                    raise ModelLoadError(f"Missing {model_path.name}")

                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest = ModelManifest.from_dict(payload)
                if manifest.ticker not in SUPPORTED_TICKERS:
                    raise ModelLoadError(f"Unsupported ticker in manifest: {manifest.ticker}")
                expected_slug = TICKER_TO_SLUG[manifest.ticker]
                if directory.name != expected_slug:
                    raise ModelLoadError(
                        f"Artifact directory {directory.name!r} does not match ticker "
                        f"{manifest.ticker!r} (expected {expected_slug!r})."
                    )

                estimator = XGBClassifier()
                estimator.load_model(str(model_path))
                booster = estimator.get_booster()
                booster_names = list(booster.feature_names or [])
                if booster_names and booster_names != list(manifest.feature_names):
                    raise ModelLoadError(
                        "Model feature names do not match manifest order: "
                        f"model={booster_names}, manifest={list(manifest.feature_names)}"
                    )

                self._models[manifest.ticker] = LoadedModel(
                    manifest=manifest,
                    estimator=estimator,
                    model_path=model_path,
                    manifest_path=manifest_path,
                )
                logger.info(
                    "Loaded model ticker=%s version=%s features=%d from %s",
                    manifest.ticker,
                    manifest.model_version,
                    len(manifest.feature_names),
                    model_path,
                )
            except Exception as exc:  # noqa: BLE001 - one bad artifact must not hide the other
                message = f"{type(exc).__name__}: {exc}"
                self._errors[directory.name] = message
                logger.exception("Failed to load model artifact from %s", directory)

        missing = sorted(SUPPORTED_TICKERS - set(self._models))
        if missing:
            logger.error("No usable artifact for tickers: %s", ", ".join(missing))

    def get(self, ticker: str) -> LoadedModel:
        """Return the model registered for ``ticker``."""
        if not isinstance(ticker, str) or not ticker.strip():
            raise ModelNotFoundError("Ticker must be a non-empty string.")
        canonical = ticker.strip().upper()
        if canonical not in SUPPORTED_TICKERS:
            raise ModelNotFoundError(
                f"Unsupported ticker {ticker!r}. Supported: {', '.join(sorted(SUPPORTED_TICKERS))}."
            )
        if canonical not in self._models:
            detail = self._errors.get(TICKER_TO_SLUG[canonical], "artifact was not loaded")
            raise ModelLoadError(f"Model for {canonical} is unavailable: {detail}")
        return self._models[canonical]

    def available_tickers(self) -> tuple[str, ...]:
        return tuple(sorted(self._models))

    def is_ready(self) -> bool:
        """True only when both models are loaded and verified."""
        return set(self._models) == SUPPORTED_TICKERS

    def errors(self) -> dict[str, str]:
        return dict(self._errors)
