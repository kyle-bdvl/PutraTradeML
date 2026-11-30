"""Map domain exceptions onto gRPC statuses and client messages."""

from __future__ import annotations

from typing import NoReturn

import grpc

from putratrademl.domain.errors import (
    FeatureValidationError,
    InferenceError,
    ModelLoadError,
    ModelNotFoundError,
    ShapError,
)

_STATUS: dict[type[Exception], grpc.StatusCode] = {
    ModelNotFoundError: grpc.StatusCode.NOT_FOUND,
    ModelLoadError: grpc.StatusCode.UNAVAILABLE,
    FeatureValidationError: grpc.StatusCode.INVALID_ARGUMENT,
    InferenceError: grpc.StatusCode.INTERNAL,
    ShapError: grpc.StatusCode.INTERNAL,
}


def _message(exc: Exception) -> str:
    if isinstance(exc, FeatureValidationError):
        detail = f" ({', '.join(exc.details)})" if exc.details else ""
        return f"{exc.code}: {exc.message}{detail}"
    if isinstance(exc, InferenceError):
        return f"INFERENCE_ERROR: {exc}"
    if isinstance(exc, ShapError):
        return f"SHAP_ERROR: {exc}"
    return str(exc)


def abort_with(context: grpc.ServicerContext, exc: Exception) -> NoReturn:
    for exc_type, code in _STATUS.items():
        if isinstance(exc, exc_type):
            context.abort(code, _message(exc))
    context.abort(grpc.StatusCode.INTERNAL, f"PREDICTION_ERROR: {exc}")
