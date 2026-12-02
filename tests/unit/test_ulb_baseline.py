"""Unit tests for ULB baseline dataset validation and benchmark pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tollgate.baseline.ulb_baseline import CostParams, run_ulb_benchmark, temporal_split
from tollgate.datasets.ulb import ULB_FEATURE_COLS, load, validate_ulb_dataframe


def _make_synthetic_ulb(n_rows: int = 400, n_frauds: int = 24, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        "Time": np.sort(rng.uniform(0, 172_800, size=n_rows)),
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=n_rows)
    data["Amount"] = rng.lognormal(mean=3.2, sigma=1.1, size=n_rows)
    labels = np.zeros(n_rows, dtype=np.int64)
    # Place fraud uniformly across timeline so both train and test receive fraud rows.
    fraud_idx = np.linspace(5, n_rows - 5, n_frauds, dtype=int)
    labels[fraud_idx] = 1
    data["V1"][fraud_idx] -= 2.5
    data["V2"][fraud_idx] += 2.2
    data["Class"] = labels
    return pd.DataFrame(data)


def test_validate_ulb_dataframe_rejects_missing_columns() -> None:
    df = pd.DataFrame({"Time": [0.0], "Amount": [10.0], "Class": [0]})
    with pytest.raises(ValueError, match="Missing required ULB columns"):
        validate_ulb_dataframe(df)


def test_validate_ulb_dataframe_rejects_wrong_row_count() -> None:
    df = _make_synthetic_ulb(n_rows=50, n_frauds=5)
    with pytest.raises(ValueError, match="Expected 284807 rows"):
        validate_ulb_dataframe(df)


def test_load_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "missing.csv", download_if_missing=False)


def test_temporal_split_preserves_order() -> None:
    df = _make_synthetic_ulb(n_rows=100, n_frauds=10)
    shuffled = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    train_df, test_df = temporal_split(shuffled, train_frac=0.7)
    assert len(train_df) == 70
    assert len(test_df) == 30
    assert train_df["Time"].max() <= test_df["Time"].min()


def test_cost_params_thresholds() -> None:
    params = CostParams(chargeback_fee=20.0, margin_rate=0.03, churn_cost=10.0)
    thresholds = params.threshold(np.array([10.0, 100.0, 1000.0]))
    assert np.isclose(thresholds[0], 0.2555, atol=0.01)
    assert np.isclose(thresholds[1], 0.0977, atol=0.01)
    assert np.isclose(thresholds[2], 0.0377, atol=0.01)


def test_run_ulb_benchmark_synthetic() -> None:
    df = _make_synthetic_ulb(n_rows=400, n_frauds=28)
    assert [c for c in ULB_FEATURE_COLS if c in df.columns] == ULB_FEATURE_COLS
    summary, results, info = run_ulb_benchmark(df, seed=42, rf_estimators=10, n_bins=5)
    assert len(summary) == 8
    assert len(results) == 8
    assert info["train_rows"] == 280.0
    assert info["test_rows"] == 120.0
    assert set(summary["resampling"]) == {"none", "class_weight", "random_undersampling", "smote"}
    assert set(summary["model"]) == {"logistic_regression", "random_forest"}
    assert (summary["pr_auc"] > 0.0).all()
