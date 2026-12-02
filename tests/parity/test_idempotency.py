"""Idempotency suite: sequential and concurrent retries never double-count."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import fakeredis.aioredis
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import redis.asyncio as aioredis

from tollgate.config import PolicyConfig, RulesConfig, Settings
from tollgate.features.online import OnlineFeatureStore
from tollgate.serving.runtime import ModelBundle
from tollgate.serving.schemas import ScoreRequest, ScoreResponse
from tollgate.serving.service import ScoringService
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation
from tollgate.training.train import run_training


async def _make_redis_client() -> Any:
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if redis_url:
        client = aioredis.from_url(redis_url, decode_responses=False)
        await client.flushdb()
        return client
    return fakeredis.aioredis.FakeRedis()


def _to_requests(tx_df: pd.DataFrame) -> list[ScoreRequest]:
    reqs: list[ScoreRequest] = []
    for row in tx_df.itertuples(index=False):
        reqs.append(
            ScoreRequest(
                transaction_id=str(row.transaction_id),
                card_id=str(row.card_id),
                merchant_id=str(row.merchant_id),
                amount=float(row.amount),
                currency=str(row.currency),
                timestamp=pd.Timestamp(row.event_time).to_pydatetime(),
                lat=None if pd.isna(row.lat) else float(row.lat),
                lon=None if pd.isna(row.lon) else float(row.lon),
                channel=None if pd.isna(row.channel) else str(row.channel),
                mcc=None if pd.isna(row.mcc) else str(row.mcc),
                device_id=None if pd.isna(row.device_id) else str(row.device_id),
            )
        )
    return reqs


async def _snapshot_buckets(redis_client: Any) -> dict[bytes, dict[bytes, bytes]]:
    snap: dict[bytes, dict[bytes, bytes]] = {}
    keys = await redis_client.keys("b:*")
    for k in sorted(keys):
        snap[k] = await redis_client.hgetall(k)
    return snap


@pytest.mark.parity
async def test_idempotency_sequential_and_concurrent_retries(tmp_path: Path) -> None:
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_path / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)

    tx_df = pq.read_table(sim_dir / "transactions.parquet").to_pandas()
    tx_df = tx_df.sort_values(["event_time", "transaction_id"], kind="mergesort").head(400)
    requests = _to_requests(tx_df)

    # Train a fast CI model bundle
    from tollgate.features.offline import build_features_from_sim

    feat_path = build_features_from_sim(sim_dir, tmp_path / "features.parquet")
    model_dir = tmp_path / "models"
    run_training(
        config_path=Path("configs/training_ci.yaml"),
        features_path=feat_path,
        sim_dir=sim_dir,
        model_dir=model_dir,
        rf_estimators=10,
        num_boost_round=25,
    )
    bundle = ModelBundle.load_champion(model_dir)
    assert bundle is not None

    settings = Settings(
        IDEM_TTL_S=600,
        INFLIGHT_WAIT_MS=50,
        REDIS_TIMEOUT_MS=200,
        MODEL_TIMEOUT_MS=200,
    )
    policy_cfg = PolicyConfig()
    rules_cfg = RulesConfig()

    # Run 1: Clean stream without any duplicates
    redis_clean = await _make_redis_client()
    clean_responses: dict[str, ScoreResponse] = {}
    try:
        svc_clean = ScoringService(
            settings=settings,
            policy_cfg=policy_cfg,
            rules_cfg=rules_cfg,
            store=OnlineFeatureStore(redis_clean, idem_ttl_s=600, inflight_wait_ms=50),
            bundle=bundle,
        )
        for req in requests:
            clean_responses[req.transaction_id] = await svc_clean.score(req)
        clean_buckets = await _snapshot_buckets(redis_clean)
    finally:
        await redis_clean.aclose()

    # Run 2: Replay with 10% duplicated requests (half sequential, half concurrent)
    rng = np.random.default_rng(42)
    dup_indices = set(rng.choice(len(requests), size=max(4, len(requests) // 10), replace=False))
    seq_indices = set(sorted(dup_indices)[: len(dup_indices) // 2])
    conc_indices = dup_indices - seq_indices

    redis_dup = await _make_redis_client()
    try:
        svc_dup = ScoringService(
            settings=settings,
            policy_cfg=policy_cfg,
            rules_cfg=rules_cfg,
            store=OnlineFeatureStore(redis_dup, idem_ttl_s=600, inflight_wait_ms=50),
            bundle=bundle,
        )
        for idx, req in enumerate(requests):
            baseline = clean_responses[req.transaction_id]
            if idx in conc_indices:
                r_a, r_b = await asyncio.gather(svc_dup.score(req), svc_dup.score(req))
                # One matches baseline; the other matches baseline or is duplicate_inflight
                valid_a = (
                    r_a.decision == baseline.decision
                    and r_a.fraud_probability == baseline.fraud_probability
                )
                valid_b = (
                    r_b.decision == baseline.decision
                    and r_b.fraud_probability == baseline.fraud_probability
                )
                assert valid_a or (r_a.degraded and "duplicate_inflight" in r_a.reasons)
                assert valid_b or (r_b.degraded and "duplicate_inflight" in r_b.reasons)
                assert valid_a or valid_b
            else:
                r1 = await svc_dup.score(req)
                assert r1.decision == baseline.decision
                assert r1.fraud_probability == baseline.fraud_probability
                assert r1.reasons == baseline.reasons
                if idx in seq_indices:
                    r2 = await svc_dup.score(req)
                    assert r2.decision == r1.decision
                    assert r2.fraud_probability == r1.fraud_probability
                    assert r2.expected_loss_eur == r1.expected_loss_eur
                    assert r2.reasons == r1.reasons

        dup_buckets = await _snapshot_buckets(redis_dup)
        assert set(dup_buckets.keys()) == set(clean_buckets.keys())
        for k in clean_buckets:
            assert dup_buckets[k][b"c"] == clean_buckets[k][b"c"]
            assert float(dup_buckets[k][b"s"]) == pytest.approx(
                float(clean_buckets[k][b"s"]), rel=1e-6, abs=1e-6
            )
            assert float(dup_buckets[k][b"m"]) == pytest.approx(
                float(clean_buckets[k][b"m"]), rel=1e-6, abs=1e-6
            )
    finally:
        await redis_dup.aclose()
