"""Runtime configuration sourced from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration sourced from environment variables."""

    host: str = field(default_factory=lambda: os.getenv("GRPC_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("GRPC_PORT", "50051")))
    artifact_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_ARTIFACT_DIR", str(DEFAULT_ARTIFACT_DIR))
        )
    )
    max_workers: int = field(default_factory=lambda: int(os.getenv("GRPC_MAX_WORKERS", "10")))
    enable_reflection: bool = field(
        default_factory=lambda: _env_bool("GRPC_ENABLE_REFLECTION", True)
    )
