"""Shared fixtures for shipment tests (no Go backend required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from putratrademl.adapters.outbound.registry import ModelRegistry  # noqa: E402


@pytest.fixture(scope="session")
def artifact_dir() -> Path:
    return ROOT / "artifacts"


@pytest.fixture(scope="session")
def registry(artifact_dir: Path) -> ModelRegistry:
    instance = ModelRegistry(artifact_dir)
    instance.load()
    assert instance.is_ready(), instance.errors()
    return instance


@pytest.fixture(scope="session")
def example_features(artifact_dir: Path) -> dict[str, dict[str, float]]:
    """Real feature values taken from the final training row of each artifact."""
    return {
        slug: json.loads((artifact_dir / slug / "example_features.json").read_text(encoding="utf-8"))
        for slug in ("maybank", "vitrox")
    }
