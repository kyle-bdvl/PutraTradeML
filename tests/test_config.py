"""Configuration sanity checks for the composition root."""

from __future__ import annotations

from putratrademl.config import DEFAULT_ARTIFACT_DIR


def test_default_artifact_dir_points_to_repo_artifacts() -> None:
    assert DEFAULT_ARTIFACT_DIR.is_dir()
    assert (DEFAULT_ARTIFACT_DIR / "maybank" / "manifest.json").is_file()
    assert (DEFAULT_ARTIFACT_DIR / "vitrox" / "manifest.json").is_file()
