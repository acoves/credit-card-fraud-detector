"""Unit tests for dataset maturity filtering, isotonic calibration, registry, and training."""

from __future__ import annotations

from datetime import UTC, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from tollgate.features.offline import build_features_from_sim
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation
from tollgate.training.calibration import IsotonicCalibrator
from tollgate.training.dataset import load_matured_dataset
from tollgate.training.registry import ModelRegistry
from tollgate.training.train import run_training


def test_calibrator_json_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    raw = rng.uniform(0.0, 1.0, size=200)
    y = (rng.random(200) < (0.1 + 0.6 * raw)).astype(np.int64)
    cal = IsotonicCalibrator.fit(raw, y)

    out_path = tmp_path / "calibrator.json"
    cal.save(out_path)
    loaded = IsotonicCalibrator.load(out_path)

    preds = loaded.predict(raw[:10])
    assert preds.shape == (10,)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
    for p, vec_val in zip(raw[:10], preds, strict=True):
        assert loaded.predict_one(float(p)) == pytest.approx(float(vec_val), abs=1e-12)


def test_maturity_filtering_excludes_recent_legit(tmp_path: Path) -> None:
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_path / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)
    feat_path = build_features_from_sim(sim_dir, tmp_path / "features.parquet")

    tx_df = pq.read_table(sim_dir / "transactions.parquet").to_pandas()
    min_dt = tx_df["event_time"].min().to_pydatetime().astimezone(UTC)
    as_of = min_dt + timedelta(days=15)

    matured = load_matured_dataset(
        feat_path,
        sim_dir / "labels.parquet",
        as_of=as_of,
        dispute_window_days=7,
    )
    # Every legit row must satisfy event_time + 7 days <= as_of
    legit_rows = matured[matured["target"] == 0]
    assert (legit_rows["event_time"] <= as_of - timedelta(days=7)).all()


def test_end_to_end_training_ci_preset(tmp_path: Path) -> None:
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_path / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)
    feat_path = build_features_from_sim(sim_dir, tmp_path / "features.parquet")
    model_dir = tmp_path / "models"

    version, metadata = run_training(
        config_path=Path("configs/training_ci.yaml"),
        features_path=feat_path,
        sim_dir=sim_dir,
        model_dir=model_dir,
        rf_estimators=20,
        num_boost_round=50,
    )
    assert version.startswith("lgbm-")
    assert metadata["metrics"]["lgbm_full"]["pr_auc"] > 0.0

    reg = ModelRegistry(model_dir)
    assert reg.get_champion_version() == version
    v_dir = reg.version_dir(version)
    for fname in (
        "model.txt",
        "calibrator.json",
        "lite_model.txt",
        "lite_calibrator.json",
        "metadata.json",
        "eval_predictions.parquet",
    ):
        assert (v_dir / fname).exists()
