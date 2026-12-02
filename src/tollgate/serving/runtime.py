"""In-process LightGBM runtime and top-k positive feature contribution reason codes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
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


def _gain_order(booster: lgb.Booster, n_features: int) -> list[int]:
    try:
        imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        if len(imp) == n_features:
            return [int(i) for i in np.argsort(-imp)]
    except Exception:
        pass
    return list(range(n_features))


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
    full_gain_order: list[int] = field(default_factory=list)
    lite_gain_order: list[int] = field(default_factory=list)

    @classmethod
    def load_version(cls, registry: ModelRegistry, version: str) -> ModelBundle:
        """Load a specific registered bundle version from disk."""
        v_dir = registry.version_dir(version)
        metadata = registry.load_metadata(version)
        f_full = list(metadata.get("features_full", FEATURES_FULL))
        f_lite = list(metadata.get("features_lite", FEATURES_LITE))
        full_b = lgb.Booster(model_file=str(v_dir / "model.txt"))
        lite_b = lgb.Booster(model_file=str(v_dir / "lite_model.txt"))
        return cls(
            version=version,
            full_booster=full_b,
            full_calibrator=IsotonicCalibrator.load(v_dir / "calibrator.json"),
            features_full=f_full,
            lite_booster=lite_b,
            lite_calibrator=IsotonicCalibrator.load(v_dir / "lite_calibrator.json"),
            features_lite=f_lite,
            full_gain_order=_gain_order(full_b, len(f_full)),
            lite_gain_order=_gain_order(lite_b, len(f_lite)),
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
            gain_order=self.full_gain_order,
        )

    def predict_lite(self, features: Mapping[str, float]) -> tuple[float, list[str]]:
        """Score a single feature dict using the request-only lite booster + calibrator."""
        return _predict_with_reasons(
            self.lite_booster,
            self.lite_calibrator,
            self.features_lite,
            features,
            gain_order=self.lite_gain_order,
        )


def _predict_with_reasons(
    booster: lgb.Booster,
    calibrator: IsotonicCalibrator,
    feature_names: list[str],
    features: Mapping[str, float],
    *,
    gain_order: list[int] | None = None,
    shap_threshold: float = 0.15,
    top_k: int = 3,
) -> tuple[float, list[str]]:
    row = np.array(
        [[float(features.get(name, math.nan)) for name in feature_names]],
        dtype=np.float64,
    )
    raw_prob = float(booster.predict(row, num_threads=1)[0])
    cal_prob = calibrator.predict_one(raw_prob)

    if cal_prob >= shap_threshold:
        contribs = np.asarray(
            booster.predict(row, pred_contrib=True, num_threads=1)[0],
            dtype=np.float64,
        )
        # Exclude final bias column from feature contributions
        feat_contribs = contribs[: len(feature_names)]
        pos_indices = [i for i in np.argsort(-feat_contribs) if feat_contribs[int(i)] > 0.0][:top_k]
        if pos_indices:
            reasons = [
                f"{feature_names[int(i)]}={_format_feature_value(float(row[0, int(i)]))}"
                for i in pos_indices
            ]
            return cal_prob, reasons

    order = gain_order if gain_order else list(range(len(feature_names)))
    non_zero = [i for i in order if not math.isnan(float(row[0, i])) and float(row[0, i]) != 0.0][
        :top_k
    ]
    if not non_zero:
        non_zero = order[:top_k]
    reasons = [f"{feature_names[i]}={_format_feature_value(float(row[0, i]))}" for i in non_zero]
    return cal_prob, reasons
