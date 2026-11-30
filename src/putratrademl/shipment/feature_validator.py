"""Strict validation of engineered feature payloads against a model manifest."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from putratrademl.shipment.schemas import ModelManifest


class FeatureValidationError(ValueError):
    """A feature payload does not match the trained model's exact schema."""

    def __init__(self, code: str, message: str, details: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = tuple(details or ())


def validate_features(
    features: Mapping[str, Any] | Sequence[tuple[str, Any]],
    manifest: ModelManifest,
) -> dict[str, float]:
    """Return values ordered/validated against ``manifest.feature_names``.

    ``features`` may be a mapping or an ordered sequence of ``(name, value)``
    pairs. The sequence form is required at the gRPC boundary because it lets
    us detect duplicate feature names before converting to a dictionary.
    """
    if isinstance(features, Mapping):
        items: list[tuple[str, Any]] = list(features.items())
    else:
        items = list(features)

    parsed: list[tuple[str, float]] = []
    for name, value in items:
        if not isinstance(name, str) or not name:
            raise FeatureValidationError(
                "INVALID_FEATURE_NAME", "Feature names must be non-empty strings."
            )
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise FeatureValidationError(
                "INVALID_NUMERIC_VALUE",
                f"Feature {name!r} is not a finite number.",
            ) from exc
        if not math.isfinite(numeric):
            raise FeatureValidationError(
                "INVALID_NUMERIC_VALUE",
                f"Feature {name!r} must be finite (NaN and infinity are rejected).",
            )
        parsed.append((name, numeric))

    seen: set[str] = set()
    duplicates: list[str] = []
    for name, _ in parsed:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise FeatureValidationError(
            "DUPLICATE_FEATURE",
            "Duplicate feature names are not allowed.",
            duplicates,
        )

    expected = set(manifest.feature_names)
    unexpected = sorted(name for name in seen if name not in expected)
    if unexpected:
        raise FeatureValidationError(
            "UNEXPECTED_FEATURE",
            "Request contains features that the trained model was not fitted with.",
            unexpected,
        )

    missing = [name for name in manifest.feature_names if name not in seen]
    if missing:
        raise FeatureValidationError(
            "MISSING_FEATURE",
            "Request is missing features required by the trained model.",
            missing,
        )

    if len(parsed) != len(manifest.feature_names):
        raise FeatureValidationError(
            "FEATURE_COUNT_MISMATCH",
            f"Expected exactly {len(manifest.feature_names)} features, got {len(parsed)}.",
        )

    by_name = dict(parsed)
    return {name: by_name[name] for name in manifest.feature_names}
