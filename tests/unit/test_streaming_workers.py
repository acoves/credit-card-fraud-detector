"""Unit tests for Kafka outbox fallback/replay, Parquet sink, and merchant worker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fakeredis.aioredis
import pyarrow.parquet as pq

from tollgate.features.specs import FEATURES_FULL
from tollgate.serving.metrics import LATE_EVENTS_TOTAL
from tollgate.serving.publisher import KafkaEventPublisher
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation
from tollgate.streaming.merchant_worker import MerchantAggregator
from tollgate.streaming.replayer import prepare_replay_payloads
from tollgate.streaming.sink import OfflineSink


class _FlakyProducer:
    def __init__(self, *, should_fail: bool = True) -> None:
        self.should_fail = should_fail
        self.sent: list[tuple[str, bytes, bytes | None]] = []

    async def send_and_wait(self, topic: str, value: bytes, key: bytes | None = None) -> None:
        if self.should_fail:
            raise ConnectionError("broker unavailable")
        self.sent.append((topic, value, key))


async def test_publisher_outbox_fallback_and_replay(tmp_path: Path) -> None:
    outbox_dir = tmp_path / "outbox"
    pub = KafkaEventPublisher("localhost:9092", outbox_dir=outbox_dir)
    flaky = _FlakyProducer(should_fail=True)
    pub._producer = flaky  # type: ignore[assignment]

    ev1 = {"transaction_id": "tx_1", "card_id": "card_1", "amount": 12.5}
    ev2 = {"transaction_id": "tx_2", "card_id": "card_2", "amount": 99.0}

    assert await pub._send_one(ev1) is False
    pub._append_outbox(ev1)
    pub._append_outbox(ev2)

    outbox_files = list(outbox_dir.glob("*.jsonl"))
    assert len(outbox_files) == 1

    # Broker recovers -> replay flushes both events and removes outbox file
    flaky.should_fail = False
    replayed = await pub.replay_outbox()
    assert replayed == 2
    assert len(flaky.sent) == 2
    assert list(outbox_dir.glob("*.jsonl")) == []


def test_offline_sink_writes_date_partitioned_parquet(tmp_path: Path) -> None:
    sink = OfflineSink(out_dir=tmp_path / "scored_events")
    base_feats: dict[str, Any] = {name: 1.0 for name in FEATURES_FULL}
    events = [
        {
            "transaction_id": "tx_1",
            "event_ts": 1_770_000_000,
            "card_id": "card_1",
            "merchant_id": "m_1",
            "amount": 15.0,
            "decision": "approve",
            "fraud_probability": 0.01,
            "expected_loss_eur": 0.35,
            "model_version": "lgbm-test",
            "degraded": False,
            "features": base_feats,
        },
        {
            "transaction_id": "tx_2",
            "event_ts": 1_770_086_400,  # next UTC day
            "card_id": "card_2",
            "merchant_id": "m_1",
            "amount": 25.0,
            "decision": "challenge",
            "fraud_probability": 0.12,
            "expected_loss_eur": 2.5,
            "model_version": "lgbm-test",
            "degraded": False,
            "features": base_feats,
        },
    ]
    files = sink.flush_batch(events)
    assert len(files) == 2
    for fpath in files:
        tbl = pq.read_table(fpath)
        assert tbl.num_rows == 1
        assert "card_count_60s" in tbl.column_names


async def test_merchant_worker_event_time_and_allowed_lateness() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    agg = MerchantAggregator(redis, window_s=600, allowed_lateness_s=120)
    base = 1_770_000_000

    assert await agg.process_event(
        {"transaction_id": "tx_1", "merchant_id": "m_1", "card_id": "c1", "event_ts": base}
    )
    assert await agg.process_event(
        {"transaction_id": "tx_2", "merchant_id": "m_1", "card_id": "c2", "event_ts": base + 300}
    )
    # Within allowed lateness (watermark = base + 300 - 120 = base + 180)
    assert await agg.process_event(
        {"transaction_id": "tx_3", "merchant_id": "m_1", "card_id": "c3", "event_ts": base + 200}
    )

    mvals = await redis.hgetall("mfeat:m_1")
    assert mvals[b"count"] == b"3"
    assert mvals[b"distinct"] == b"3"
    assert mvals[b"asof"] == str(base + 300).encode("utf-8")

    # Beyond allowed lateness (< base + 180) -> skipped & metric incremented
    before_late = LATE_EVENTS_TOTAL._value.get()
    accepted = await agg.process_event(
        {"transaction_id": "tx_late", "merchant_id": "m_1", "card_id": "c4", "event_ts": base + 50}
    )
    assert accepted is False
    assert LATE_EVENTS_TOTAL._value.get() == before_late + 1
    await redis.aclose()


def test_prepare_replay_payloads_duplicates_and_order(tmp_path: Path) -> None:
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_path / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)

    payloads = prepare_replay_payloads(
        sim_dir, limit=100, duplicates_rate=0.20, out_of_order_rate=0.05, seed=7
    )
    assert len(payloads) > 100
    assert {"transaction_id", "card_id", "merchant_id", "amount", "timestamp"} <= set(
        payloads[0].keys()
    )
