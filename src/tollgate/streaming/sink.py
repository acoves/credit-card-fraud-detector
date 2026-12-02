"""Offline Parquet sink consumer persisting scored_events partitioned by UTC date."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tollgate.features.specs import FEATURES_FULL
from tollgate.streaming.consumer import create_json_consumer, decode_event


class OfflineSink:
    """Batches scored_events into date-partitioned Parquet files."""

    def __init__(
        self,
        out_dir: Path = Path("data/offline/scored_events"),
        *,
        batch_size: int = 500,
    ) -> None:
        self.out_dir = out_dir
        self.batch_size = batch_size

    def flush_batch(self, events: list[dict[str, Any]]) -> list[Path]:
        """Write a batch of scored_events dicts to date=YYYY-MM-DD/part-*.parquet."""
        if not events:
            return []

        rows: list[dict[str, Any]] = []
        for ev in events:
            event_ts = int(ev["event_ts"])
            dt = datetime.fromtimestamp(event_ts, tz=UTC)
            feat_map = ev.get("features") or {}
            row: dict[str, Any] = {
                "transaction_id": str(ev["transaction_id"]),
                "event_time": dt,
                "date_str": dt.strftime("%Y-%m-%d"),
                "card_id": ev.get("card_id"),
                "merchant_id": ev.get("merchant_id"),
                "amount": float(ev["amount"]),
                "decision": str(ev["decision"]),
                "fraud_probability": float(ev["fraud_probability"]),
                "expected_loss_eur": float(ev["expected_loss_eur"]),
                "model_version": str(ev["model_version"]),
                "degraded": bool(ev.get("degraded", False)),
            }
            for fname in FEATURES_FULL:
                val = feat_map.get(fname)
                row[fname] = float(val) if val is not None else float("nan")
            rows.append(row)

        df = pd.DataFrame(rows)
        written: list[Path] = []
        for date_val, part_df in df.groupby("date_str"):
            part_dir = self.out_dir / f"date={date_val}"
            part_dir.mkdir(parents=True, exist_ok=True)
            out_file = part_dir / f"part-{uuid.uuid4().hex[:12]}.parquet"
            clean_df = part_df.drop(columns=["date_str"])
            pq.write_table(pa.Table.from_pandas(clean_df, preserve_index=False), out_file)
            written.append(out_file)
        return written


async def run_sink_worker(
    *,
    bootstrap_servers: str,
    topic: str = "scored_events",
    out_dir: Path = Path("data/offline/scored_events"),
    group_id: str = "tollgate-sink",
    batch_size: int = 500,
    flush_interval_s: float = 2.0,
) -> None:
    """Consume scored_events continuously and flush Parquet batches."""
    sink = OfflineSink(out_dir=out_dir, batch_size=batch_size)
    consumer = create_json_consumer(
        topic=topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
    )
    await consumer.start()
    buffer: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    last_flush = loop.time()

    try:
        while True:
            records = await consumer.getmany(timeout_ms=500, max_records=batch_size)
            for msg_list in records.values():
                for msg in msg_list:
                    buffer.append(decode_event(msg.value))

            now = loop.time()
            if len(buffer) >= batch_size or (buffer and (now - last_flush) >= flush_interval_s):
                sink.flush_batch(buffer)
                buffer.clear()
                last_flush = now
    finally:
        if buffer:
            sink.flush_batch(buffer)
        await consumer.stop()
