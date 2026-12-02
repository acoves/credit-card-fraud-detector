"""Unit tests for the v1 transaction simulator and chargeback delay model."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from tollgate.config import SimulatorConfig
from tollgate.schema import (
    ATTACKS_ARROW_SCHEMA,
    LABELS_ARROW_SCHEMA,
    TRANSACTIONS_ARROW_SCHEMA,
    TRUTH_ARROW_SCHEMA,
)
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation


def test_simulator_determinism_and_schemas(tmp_path: Path) -> None:
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    man_a = run_simulation(cfg, out_a, config_hash=cfg_hash)
    man_b = run_simulation(cfg, out_b, config_hash=cfg_hash)
    assert man_a == man_b
    assert man_a["n_transactions"] > 0
    assert 0.001 < man_a["fraud_rate"] < 0.10

    tx_a = pq.read_table(out_a / "transactions.parquet")
    tx_b = pq.read_table(out_b / "transactions.parquet")
    assert tx_a.schema.names == TRANSACTIONS_ARROW_SCHEMA.names
    assert tx_a.cast(TRANSACTIONS_ARROW_SCHEMA).schema.equals(TRANSACTIONS_ARROW_SCHEMA)
    assert tx_a.equals(tx_b)

    lbl_a = pq.read_table(out_a / "labels.parquet")
    truth_a = pq.read_table(out_a / "truth.parquet")
    atk_a = pq.read_table(out_a / "attacks.parquet")
    assert lbl_a.schema.names == LABELS_ARROW_SCHEMA.names
    assert lbl_a.cast(LABELS_ARROW_SCHEMA).schema.equals(LABELS_ARROW_SCHEMA)
    assert truth_a.schema.equals(TRUTH_ARROW_SCHEMA)
    assert atk_a.schema.names == ATTACKS_ARROW_SCHEMA.names


def test_chargeback_delay_bounds(tmp_path: Path) -> None:
    cfg = SimulatorConfig(seed=99, n_customers=150, n_merchants=50, n_days=25)
    out_dir = tmp_path / "sim"
    run_simulation(cfg, out_dir)

    tx_df = pq.read_table(out_dir / "transactions.parquet").to_pandas()
    lbl_df = pq.read_table(out_dir / "labels.parquet").to_pandas()
    truth_df = pq.read_table(out_dir / "truth.parquet").to_pandas()

    assert len(lbl_df) == int(truth_df["is_fraud"].sum())
    if len(lbl_df) > 0:
        merged = lbl_df.merge(tx_df[["transaction_id", "event_time"]], on="transaction_id")
        delays_sec = (merged["label_time"] - merged["event_time"]).dt.total_seconds()
        assert (delays_sec > 0).all()
        assert (delays_sec <= cfg.delay.dispute_window_days * 86400).all()
        assert (merged["label_source"] == "chargeback").all()
