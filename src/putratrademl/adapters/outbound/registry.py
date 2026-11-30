"""Ticker-keyed catalog that loads artifacts through an injected factory."""

from __future__ import annotations

import logging
from pathlib import Path

from putratrademl.adapters.outbound.artifact_loader import load_manifest
from putratrademl.domain.errors import (
    ModelLoadError,
    ModelNotFoundError,
    ModelRegistryError,
)
from putratrademl.domain.ports import Predictor, PredictorFactory

logger = logging.getLogger(__name__)


def slugify(name: str) -> str:
    """Directory slug for a stock name, e.g. ``ViTrox`` -> ``vitrox``."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


class ModelRegistry:
    """Discover and verify all available stock models."""

    def __init__(
        self,
        artifact_dir: Path | str,
        predictor_factory: PredictorFactory,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self._predictor_factory = predictor_factory
        self._models: dict[str, Predictor] = {}
        self._errors: dict[str, str] = {}

    def load(self) -> None:
        """Discover artifact directories and load each model."""
        self._models.clear()
        self._errors.clear()

        if not self.artifact_dir.is_dir():
            raise ModelRegistryError(f"Artifact directory not found: {self.artifact_dir}")

        for directory in sorted(path for path in self.artifact_dir.iterdir() if path.is_dir()):
            try:
                manifest, artifact_dir = load_manifest(directory)
                predictor = self._predictor_factory(artifact_dir, manifest)
                stock_name = manifest.stock_name
                if stock_name is not None:
                    expected_slug = slugify(stock_name)
                    if directory.name != expected_slug:
                        raise ModelLoadError(
                            f"Artifact directory {directory.name!r} does not match stock "
                            f"{stock_name!r} (expected {expected_slug!r})."
                        )

                self._models[manifest.ticker] = predictor
                logger.info(
                    "Loaded model ticker=%s version=%s features=%d from %s",
                    manifest.ticker,
                    manifest.model_version,
                    len(manifest.feature_names),
                    directory / "model.json",
                )
            except Exception as exc:  # noqa: BLE001 - one bad artifact must not hide the other
                message = f"{type(exc).__name__}: {exc}"
                self._errors[directory.name] = message
                logger.exception("Failed to load model artifact from %s", directory)

        if not self._models:
            logger.error("No usable model artifacts found in %s", self.artifact_dir)

    def get(self, ticker: str) -> Predictor:
        """Return the model registered for ``ticker``."""
        if not isinstance(ticker, str) or not ticker.strip():
            raise ModelNotFoundError("Ticker must be a non-empty string.")
        canonical = ticker.strip().upper()
        if canonical not in self._models:
            supported = ", ".join(sorted(self.available_tickers()))
            raise ModelNotFoundError(
                f"Unsupported ticker {ticker!r}. Supported: {supported}."
            )
        return self._models[canonical]

    def available_tickers(self) -> tuple[str, ...]:
        return tuple(sorted(self._models))

    def is_ready(self) -> bool:
        """True when at least one model is loaded and no artifact failed."""
        return bool(self._models) and not self._errors

    def errors(self) -> dict[str, str]:
        return dict(self._errors)
