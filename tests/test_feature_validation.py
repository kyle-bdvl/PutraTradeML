"""Strict feature-schema validation tests."""

from __future__ import annotations

import math

import pytest

from putratrademl.domain.errors import FeatureValidationError
from putratrademl.services.feature_validator import validate_features
from putratrademl.adapters.outbound.registry import ModelRegistry


@pytest.mark.parametrize("ticker", ["1155.KL", "0097.KL"])
def test_correct_features_are_accepted(
    registry: ModelRegistry, example_features: dict[str, dict[str, float]], ticker: str
) -> None:
    slug = "maybank" if ticker == "1155.KL" else "vitrox"
    model = registry.get(ticker)
    values = validate_features(example_features[slug], model.manifest)
    assert list(values) == list(model.manifest.feature_names)


def test_missing_unexpected_duplicate_and_count_errors(
    registry: ModelRegistry, example_features: dict[str, dict[str, float]]
) -> None:
    manifest = registry.get("1155.KL").manifest
    valid = example_features["maybank"]

    missing = {k: v for k, v in valid.items() if k != manifest.feature_names[0]}
    with pytest.raises(FeatureValidationError) as exc:
        validate_features(missing, manifest)
    assert exc.value.code == "MISSING_FEATURE"
    assert manifest.feature_names[0] in exc.value.details

    unexpected = dict(valid)
    unexpected["invented_indicator"] = 1.0
    with pytest.raises(FeatureValidationError) as exc:
        validate_features(unexpected, manifest)
    assert exc.value.code == "UNEXPECTED_FEATURE"

    duplicated = [(name, value) for name, value in valid.items()]
    duplicated.append((manifest.feature_names[0], 1.0))
    with pytest.raises(FeatureValidationError) as exc:
        validate_features(duplicated, manifest)
    assert exc.value.code == "DUPLICATE_FEATURE"

    with pytest.raises(FeatureValidationError) as exc:
        validate_features(list(valid.items())[:2], manifest)
    assert exc.value.code in {"MISSING_FEATURE", "FEATURE_COUNT_MISMATCH"}


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_values_rejected(
    registry: ModelRegistry,
    example_features: dict[str, dict[str, float]],
    bad_value: float,
) -> None:
    manifest = registry.get("0097.KL").manifest
    values = dict(example_features["vitrox"])
    values["rsi_14"] = bad_value
    with pytest.raises(FeatureValidationError) as exc:
        validate_features(values, manifest)
    assert exc.value.code == "INVALID_NUMERIC_VALUE"
    assert not math.isfinite(bad_value)
