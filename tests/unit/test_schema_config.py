"""Unit tests for canonical schemas and configuration loading."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pytest
from pydantic import ValidationError

from tollgate.config import (
    PolicyConfig,
    RulesConfig,
    Settings,
    SimulatorConfig,
    TrainingConfig,
    config_sha256,
    load_yaml_config,
)
from tollgate.schema import (
    LABELS_ARROW_SCHEMA,
    TRANSACTIONS_ARROW_SCHEMA,
    Label,
    Transaction,
    ensure_utc_seconds,
    to_epoch_seconds,
)


def test_ensure_utc_seconds_normalizes_timezone() -> None:
    cet = timezone(timedelta(hours=1))
    dt = datetime(2026, 3, 14, 21, 4, 11, 500000, tzinfo=cet)
    normalized = ensure_utc_seconds(dt)
    assert normalized.tzinfo == UTC
    assert normalized.hour == 20
    assert normalized.microsecond == 0
    assert to_epoch_seconds(dt) == int(normalized.timestamp())


def test_transaction_and_label_arrow_roundtrip() -> None:
    tx = Transaction(
        transaction_id="tx_000000001",
        event_time=datetime(2026, 1, 5, 12, 0, 0, tzinfo=UTC),
        card_id="card_00001",
        customer_id="cust_00001",
        merchant_id="m_0001",
        mcc="5411",
        amount=42.50,
        currency="EUR",
        channel="pos",
        lat=40.4168,
        lon=-3.7038,
        device_id=None,
        source_dataset="simulator",
    )
    lbl = Label(
        transaction_id="tx_000000001",
        is_fraud=True,
        label_time=datetime(2026, 1, 12, 12, 0, 0, tzinfo=UTC),
        label_source="chargeback",
    )
    tx_tbl = pa.Table.from_pylist([tx.__dict__], schema=TRANSACTIONS_ARROW_SCHEMA)
    lbl_tbl = pa.Table.from_pylist([lbl.__dict__], schema=LABELS_ARROW_SCHEMA)
    assert tx_tbl.num_rows == 1
    assert lbl_tbl.num_rows == 1


def test_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_TIMEOUT_MS", "25")
    monkeypatch.setenv("KAFKA_BOOTSTRAP", "redpanda:9092")
    settings = Settings()
    assert settings.redis_timeout_ms == 25
    assert settings.kafka_bootstrap == "redpanda:9092"
    assert settings.model_dir == Path("artifacts/models")


def test_load_yaml_config_and_validation(tmp_path: Path) -> None:
    sim_yaml = tmp_path / "sim.yaml"
    sim_yaml.write_text("seed: 123\nn_customers: 50\nn_days: 10\n", encoding="utf-8")
    cfg = load_yaml_config(sim_yaml, SimulatorConfig)
    assert cfg.seed == 123
    assert cfg.n_customers == 50
    assert len(config_sha256(sim_yaml)) == 12

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("n_customers: 0\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_yaml_config(bad_yaml, SimulatorConfig)


def test_other_config_defaults() -> None:
    assert PolicyConfig().chargeback_fee == 20.0
    assert RulesConfig().rules == []
    assert TrainingConfig().test_end_day == 120
