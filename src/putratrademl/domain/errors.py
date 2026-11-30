"""All domain exceptions shared by services and adapters."""

from __future__ import annotations

from collections.abc import Sequence


class ModelRegistryError(RuntimeError):
    """Base error for registry failures."""


class ModelNotFoundError(ModelRegistryError):
    """The requested ticker is not a supported model."""


class ModelLoadError(ModelRegistryError):
    """A supported model's artifact could not be loaded or verified."""


class ManifestError(ValueError):
    """Raised when a model manifest is malformed or internally inconsistent."""


class FeatureValidationError(ValueError):
    """A feature payload does not match the trained model's exact schema."""

    def __init__(self, code: str, message: str, details: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = tuple(details or ())


class InferenceError(RuntimeError):
    """Model inference or policy application failed."""


class ShapError(RuntimeError):
    """SHAP computation failed; no explanation should be fabricated."""
