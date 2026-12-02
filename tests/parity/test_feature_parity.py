"""Online vs. offline feature parity suite (training-serving skew guard)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import fakeredis.aioredis
import pandas as pd
import pyarrow.parquet as pq
import pytest
import redis.asyncio as aioredis

from tollgate.features.offline import build_offline_features
from tollgate.features.online import OnlineFeatureStore
from tollgate.features.specs import FEATURES_FULL
from tollgate.schema import to_epoch_seconds
from tollgate.simulator.config import load_simulator_config
from tollgate.simulator.generator import run_simulation


async def _make_redis_client() -> Any:
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if redis_url:
        client = aioredis.from_url(redis_url, decode_responses=False)
        await client.flushdb()
        return client
    return fakeredis.aioredis.FakeRedis()


@pytest.mark.parity
async def test_online_offline_feature_parity_5k(tmp_path: Path) -> None:
    cfg, cfg_hash = load_simulator_config(Path("configs/simulator_ci.yaml"))
    sim_dir = tmp_path / "sim"
    run_simulation(cfg, sim_dir, config_hash=cfg_hash)

    tx_df = pq.read_table(sim_dir / "transactions.parquet").to_pandas()
    tx_df = tx_df.sort_values(["event_time", "transaction_id"], kind="mergesort").head(5000)

    offline_df = build_offline_features(tx_df).reset_index(drop=True)

    redis_client = await _make_redis_client()
    store = OnlineFeatureStore(redis_client, idem_ttl_s=300, inflight_wait_ms=20)
    try:
        online_rows: list[dict[str, float]] = []
        for row in tx_df.itertuples(index=False):
            event_ts = to_epoch_seconds(pd.Timestamp(row.event_time).to_pydatetime())
            lat = None if pd.isna(row.lat) else float(row.lat)
            lon = None if pd.isna(row.lon) else float(row.lon)
            channel = None if pd.isna(row.channel) else str(row.channel)
            mcc = None if pd.isna(row.mcc) else str(row.mcc)

            res = await store.fetch_and_update(
                transaction_id=str(row.transaction_id),
                event_ts=event_ts,
                card_id=str(row.card_id),
                merchant_id=str(row.merchant_id),
                amount=float(row.amount),
                mcc=mcc,
                channel=channel,
                lat=lat,
                lon=lon,
            )
            assert res.status == "new"
            online_rows.append(res.features)

        assert len(online_rows) == len(offline_df)
        for idx, on_feats in enumerate(online_rows):
            off_row = offline_df.iloc[idx]
            for col in FEATURES_FULL:
                off_val = float(off_row[col])
                on_val = float(on_feats[col])
                if math.isnan(off_val):
                    assert math.isnan(on_val), f"Row {idx} {col}: offline=NaN, online={on_val}"
                else:
                    assert on_val == pytest.approx(off_val, rel=1e-6, abs=1e-6), (
                        f"Row {idx} ({off_row['transaction_id']}) {col}: "
                        f"offline={off_val} != online={on_val}"
                    )
    finally:
        await redis_client.aclose()
