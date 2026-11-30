"""Prediction-policy strategies applied to model probabilities."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from putratrademl.domain.errors import InferenceError
from putratrademl.domain.models import ModelManifest


class PredictionPolicy(Protocol):
    def select(self, proba: np.ndarray, manifest: ModelManifest) -> int: ...


class ArgmaxPolicy:
    def select(self, proba: np.ndarray, manifest: ModelManifest) -> int:
        return int(np.argmax(proba))


class DirectionalConfidencePolicy:
    def select(self, proba: np.ndarray, manifest: ModelManifest) -> int:
        class_index = manifest.class_mapping
        threshold = manifest.confidence_threshold
        if threshold is None:
            raise InferenceError(
                "directional_confidence_threshold policy requires confidence_threshold"
            )
        p_up = float(proba[class_index["UP"]])
        p_down = float(proba[class_index["DOWN"]])
        if p_up >= threshold and p_up > p_down:
            return class_index["UP"]
        if p_down >= threshold and p_down > p_up:
            return class_index["DOWN"]
        return class_index["STILL"]


POLICIES: dict[str, PredictionPolicy] = {
    "argmax": ArgmaxPolicy(),
    "directional_confidence_threshold": DirectionalConfidencePolicy(),
}


def select_class(proba: np.ndarray, manifest: ModelManifest) -> int:
    policy_name = manifest.prediction_policy
    try:
        policy = POLICIES[policy_name]
    except KeyError:
        raise InferenceError(f"Unknown prediction policy: {policy_name!r}") from None
    return policy.select(proba, manifest)
