"""In-process LightGBM runtime and top-k positive feature contribution reason codes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from tollgate.features.specs import FEATURES_FULL, FEATURES_LITE
from tollgate.training.calibration import IsotonicCalibrator
from tollgate.training.registry import ModelRegistry


def _format_feature_value(val: float) -> str:
    if math.isnan(val):
        return "nan"
    if val.is_integer():
        return str(int(val))
    return f"{val:.2f}"


@dataclass(frozen=True)
class ModelBundle:
    """Loaded champion full + lite LightGBM boosters and JSON calibrators."""

    version: str
    full_booster: lgb.Booster
    full_calibrator: IsotonicCalibrator
    features_full: list[str]
    lite_booster: lgb.Booster
    lite_calibrator: IsotonicCalibrator
    features_lite: list[str]

    @classmethod
    def load_version(cls, registry: ModelRegistry, version: str) -> ModelBundle:
        """Load a specific registered bundle version from disk."""
        v_dir = registry.version_dir(version)
        metadata = registry.load_metadata(version)
        return cls(
            version=version,
            full_booster=lgb.Booster(model_file=str(v_dir / "model.txt")),
            full_calibrator=IsotonicCalibrator.load(v_dir / "calibrator.json"),
            features_full=list(metadata.get("features_full", FEATURES_FULL)),
            lite_booster=lgb.Booster(model_file=str(v_dir / "lite_model.txt")),
            lite_calibrator=IsotonicCalibrator.load(v_dir / "lite_calibrator.json"),
            features_lite=list(metadata.get("features_lite", FEATURES_LITE)),
        )

    @classmethod
    def load_champion(cls, model_dir: Path) -> ModelBundle | None:
        """Load the active champion bundle, or return None if none is registered."""
        registry = ModelRegistry(model_dir)
        version = registry.get_champion_version()
        if version is None:
            return None
        v_dir = registry.version_dir(version)
        if not (v_dir / "model.txt").exists():
            return None
        return cls.load_version(registry, version)

    def predict_full(self, features: Mapping[str, float]) -> tuple[float, list[str]]:
        """Score a single feature dict using the full champion booster + calibrator."""
        return _predict_with_reasons(
            self.full_booster,
            self.full_calibrator,
            self.features_full,
            features,
        )

    def predict_lite(self, features: Mapping[str, float]) -> tuple[float, list[str]]:
        """Score a single feature dict using the request-only lite booster + calibrator."""
        return _predict_with_reasons(
            self.lite_booster,
            self.lite_calibrator,
            self.features_lite,
            features,
        )


def _predict_with_reasons(
    booster: lgb.Booster,
    calibrator: IsotonicCalibrator,
    feature_names: list[str],
    features: Mapping[str, float],
    *,
    top_k: int = 3,
) -> tuple[float, list[str]]:
    row = np.array(
        [[float(features.get(name, math.nan)) for name in feature_names]],
        dtype=np.float64,
    )
    raw_prob = float(booster.predict(row)[0])
    cal_prob = calibrator.predict_one(raw_prob)

    contribs = np.asarray(booster.predict(row, pred_contrib=True)[0], dtype=np.float64)
    # Exclude final bias column from feature contributions
    feat_contribs = contribs[: len(feature_names)]
    pos_indices = [i for i in np.argsort(-feat_contribs) if feat_contribs[int(i)] > 0.0][:top_k]
    reasons = [
        f"{feature_names[int(i)]}={_format_feature_value(float(row[0, int(i)]))}"
        for i in pos_indices
    ]
    return cal_prob, reasons
