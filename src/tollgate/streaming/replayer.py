"""Async HTTP traffic replayer with configurable RPS, duplicates, and out-of-order jitter."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


@dataclass(frozen=True)
class ReplaySummary:
    """Summary statistics from a replay session."""

    total_sent: int
    ok_200: int
    errors: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    decisions: dict[str, int]


def prepare_replay_payloads(
    sim_dir: Path,
    *,
    limit: int = 2000,
    duplicates_rate: float = 0.05,
    out_of_order_rate: float = 0.01,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build ordered transaction JSON payloads with optional duplicate & out-of-order injection."""
    tx_df = pq.read_table(sim_dir / "transactions.parquet").to_pandas()
    if limit > 0:
        tx_df = tx_df.head(limit)

    payloads: list[dict[str, Any]] = []
    for row in tx_df.itertuples(index=False):
        ts_iso = pd.Timestamp(row.event_time).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        payloads.append(
            {
                "transaction_id": str(row.transaction_id),
                "card_id": str(row.card_id),
                "merchant_id": str(row.merchant_id),
                "amount": float(row.amount),
                "currency": str(row.currency),
                "timestamp": ts_iso,
                "lat": None if pd.isna(row.lat) else float(row.lat),
                "lon": None if pd.isna(row.lon) else float(row.lon),
                "channel": None if pd.isna(row.channel) else str(row.channel),
                "mcc": None if pd.isna(row.mcc) else str(row.mcc),
                "device_id": None if pd.isna(row.device_id) else str(row.device_id),
            }
        )

    rng = np.random.default_rng(seed)
    n = len(payloads)
    if n > 1 and out_of_order_rate > 0.0:
        swaps = int(n * out_of_order_rate)
        for _ in range(swaps):
            i = int(rng.integers(0, n - 1))
            j = min(n - 1, i + int(rng.integers(1, 5)))
            payloads[i], payloads[j] = payloads[j], payloads[i]

    if n > 0 and duplicates_rate > 0.0:
        out: list[dict[str, Any]] = []
        for item in payloads:
            out.append(item)
            if rng.random() < duplicates_rate:
                out.append(dict(item))
        return out

    return payloads


async def run_replay(
    *,
    sim_dir: Path = Path("data/sim"),
    url: str = "http://localhost:8000",
    rate: float = 200.0,
    duplicates: float = 0.05,
    out_of_order: float = 0.01,
    limit: int = 2000,
    seed: int = 42,
) -> ReplaySummary:
    """Stream simulated transactions into POST /v1/score at a target arrival rate."""
    payloads = prepare_replay_payloads(
        sim_dir,
        limit=limit,
        duplicates_rate=duplicates,
        out_of_order_rate=out_of_order,
        seed=seed,
    )
    endpoint = f"{url.rstrip('/')}/v1/score"
    interval_s = 1.0 / max(rate, 1.0)
    latencies_ms: list[float] = []
    decisions: dict[str, int] = {"approve": 0, "challenge": 0, "decline": 0}
    ok_200 = 0
    errors = 0

    semaphore = asyncio.Semaphore(64)

    async def _send(client: httpx.AsyncClient, payload: dict[str, Any]) -> None:
        nonlocal ok_200, errors
        async with semaphore:
            t0 = time.perf_counter()
            try:
                resp = await client.post(endpoint, json=payload)
                elapsed = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    ok_200 += 1
                    latencies_ms.append(elapsed)
                    dec = str(resp.json().get("decision", "approve"))
                    decisions[dec] = decisions.get(dec, 0) + 1
                else:
                    errors += 1
            except Exception:
                errors += 1

    async with httpx.AsyncClient(timeout=5.0) as client:
        tasks: list[asyncio.Task[None]] = []
        start_time = time.perf_counter()
        for idx, item in enumerate(payloads):
            target = start_time + idx * interval_s
            now = time.perf_counter()
            if target > now:
                await asyncio.sleep(target - now)
            tasks.append(asyncio.create_task(_send(client, item)))
        await asyncio.gather(*tasks)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50)) if len(arr) else 0.0
    p95 = float(np.percentile(arr, 95)) if len(arr) else 0.0
    p99 = float(np.percentile(arr, 99)) if len(arr) else 0.0

    return ReplaySummary(
        total_sent=len(payloads),
        ok_200=ok_200,
        errors=errors,
        p50_ms=round(p50, 2),
        p95_ms=round(p95, 2),
        p99_ms=round(p99, 2),
        decisions=decisions,
    )
