"""Unit tests for quantile PSI computation and time-to-detect reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tollgate.monitoring.drift_report import compute_time_to_detect
from tollgate.monitoring.psi import compute_psi, compute_psi_splits


def test_psi_identity_is_zero_and_shift_triggers_high_psi() -> None:
    rng = np.random.default_rng(123)
    expected = rng.normal(loc=0.0, scale=1.0, size=5000)
    same = expected.copy()
    shifted = rng.normal(loc=2.0, scale=1.0, size=5000)

    assert compute_psi(expected, same) < 1e-6
    assert compute_psi(expected, shifted) > 0.25


def test_psi_handles_zero_inflated_discrete_features() -> None:
    rng = np.random.default_rng(7)
    # 92% zeros, 8% small bursts
    expected = np.where(rng.random(5000) < 0.92, 0.0, rng.integers(1, 5, size=5000)).astype(
        np.float64
    )
    # Burst attack pushes non-zero fraction to 40%
    actual = np.where(rng.random(2000) < 0.60, 0.0, rng.integers(1, 8, size=2000)).astype(
        np.float64
    )

    splits = compute_psi_splits(expected, n_bins=10)
    assert len(splits) >= 1
    assert compute_psi(expected, expected, splits=splits) < 1e-6
    assert compute_psi(expected, actual, splits=splits) > 0.25


def test_compute_time_to_detect_finds_earliest_trigger() -> None:
    daily_df = pd.DataFrame(
        {
            "day": [54, 55, 56, 57, 58, 70, 71],
            "score_psi": [0.02, 0.03, 0.05, 0.31, 0.40, 0.12, 0.14],
            "top_feature_max_psi": [0.03, 0.04, 0.18, 0.22, 0.35, 0.15, 0.19],
            "alert_rate": [0.02, 0.02, 0.025, 0.03, 0.05, 0.05, 0.06],
        }
    )
    detections = compute_time_to_detect(
        daily_df,
        [(56, "card_testing"), (70, "compromised_merchant")],
        baseline_alert_rate=0.02,
    )
    assert detections[0].scenario == "card_testing"
    assert detections[0].first_psi_alert_day == 57
    assert detections[0].first_alert_rate_2x_day == 58
    assert detections[0].time_to_detect_days == 1
    assert detections[0].time_to_detect_hours == 24.0
    assert detections[0].trigger_signal == "psi>0.25"

    assert detections[1].scenario == "compromised_merchant"
    assert detections[1].time_to_detect_days == 0
    assert detections[1].trigger_signal == "alert_rate>2x"
