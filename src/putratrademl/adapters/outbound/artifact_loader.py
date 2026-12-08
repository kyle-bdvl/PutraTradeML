"""Read and validate artifact manifests without choosing a model backend."""

from __future__ import annotations

import json
from pathlib import Path

from putratrademl.domain.errors import ModelLoadError
from putratrademl.domain.models import ModelManifest


def load_manifest(directory: Path) -> tuple[ModelManifest, Path]:
    """Return the validated manifest and the artifact directory it came from."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ModelLoadError(f"Missing {manifest_path.name}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ModelManifest.from_dict(payload), directory
