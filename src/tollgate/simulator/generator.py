"""Deterministic synthetic transaction and delayed-label generator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from tollgate.config import SimulatorConfig
from tollgate.schema import (
    ATTACKS_ARROW_SCHEMA,
    TRANSACTIONS_ARROW_SCHEMA,
    TRUTH_ARROW_SCHEMA,
    AttackWindow,
)
from tollgate.simulator.entities import Entities, generate_entities
from tollgate.simulator.labels import generate_chargeback_labels
from tollgate.simulator.scenarios import (
    apply_v1_tx_scenarios,
    build_v1_compromised_windows,
    generate_card_testing_bursts,
    utc_day_start,
)

# Diurnal weights across 24 UTC hours (low overnight, peaking 11:00-21:00)
_HOUR_WEIGHTS = np.array(
    [
        0.012,
        0.008,
        0.006,
        0.005,
        0.006,
        0.010,
        0.020,
        0.035,
        0.050,
        0.062,
        0.068,
        0.072,
        0.074,
        0.072,
        0.068,
        0.065,
        0.062,
        0.064,
        0.068,
        0.070,
        0.062,
        0.048,
        0.032,
        0.021,
    ],
    dtype=np.float64,
)
_HOUR_PROBS = _HOUR_WEIGHTS / _HOUR_WEIGHTS.sum()


def _config_hash(cfg: SimulatorConfig, override_hash: str) -> str:
    if override_hash:
        return override_hash
    payload = json.dumps(cfg.model_dump(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _generate_legit_events(
    cfg: SimulatorConfig,
    entities: Entities,
    start_ts: int,
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    """Generate baseline transactions across all customers and days."""
    # Draw tx counts per (customer, day): shape (n_days, n_customers)
    lam = np.broadcast_to(entities.cust_tx_per_day[None, :], (cfg.n_days, entities.n_customers))
    counts = rng.poisson(lam)
    total_tx = int(counts.sum())

    day_grid, cust_grid = np.nonzero(counts)
    repeats = counts[day_grid, cust_grid]
    days = np.repeat(day_grid, repeats).astype(np.int64)
    cust_idx = np.repeat(cust_grid, repeats).astype(np.int64)

    hours = rng.choice(24, size=total_tx, p=_HOUR_PROBS)
    sec_in_hour = rng.integers(0, 3600, size=total_tx, dtype=np.int64)
    event_ts = start_ts + days * 86400 + hours * 3600 + sec_in_hour

    # Choose ecommerce vs local POS per transaction
    use_ecom = rng.random(size=total_tx) < 0.30
    merch_idx = np.empty(total_tx, dtype=np.int64)
    n_ecom = int(use_ecom.sum())
    if n_ecom > 0:
        merch_idx[use_ecom] = rng.choice(entities.ecom_merchant_indices, size=n_ecom)

    pos_positions = np.flatnonzero(~use_ecom)
    # Sample local POS merchant index per customer efficiently
    pos_custs = cust_idx[pos_positions]
    local_u = rng.random(size=len(pos_positions))
    for i, c_id in enumerate(pos_custs):
        pool = entities.cust_local_merchants[int(c_id)]
        merch_idx[pos_positions[i]] = pool[int(local_u[i] * len(pool))]

    means = entities.cust_mean_amount[cust_idx]
    raw_amounts = rng.normal(loc=means, scale=means * 0.5)
    amounts = np.round(np.clip(raw_amounts, 0.5, None), 2).astype(np.float64)

    is_ecom = entities.merch_channel[merch_idx] == "ecommerce"
    return days, event_ts, cust_idx, merch_idx, amounts, is_ecom


def run_simulation(
    cfg: SimulatorConfig,
    out_dir: Path,
    *,
    config_hash: str = "",
) -> dict[str, Any]:
    """Run deterministic transaction + delayed-label simulation and write Parquet artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    start_dt = utc_day_start(cfg.start_date)
    start_ts = int(start_dt.timestamp())

    entities = generate_entities(cfg.n_customers, cfg.n_merchants, rng)
    days, event_ts, cust_idx, merch_idx, amounts, _ = _generate_legit_events(
        cfg, entities, start_ts, rng
    )

    merchant_windows, card_windows, attacks = build_v1_compromised_windows(
        cfg, entities, start_dt, rng
    )
    is_fraud, scenario = apply_v1_tx_scenarios(
        days, cust_idx, merch_idx, amounts, merchant_windows, card_windows, rng
    )

    bursts = generate_card_testing_bursts(cfg, entities, start_dt, rng)
    if len(bursts.event_ts) > 0:
        event_ts = np.concatenate([event_ts, bursts.event_ts])
        cust_idx = np.concatenate([cust_idx, bursts.cust_idx])
        merch_idx = np.concatenate([merch_idx, bursts.merch_idx])
        amounts = np.concatenate([amounts, bursts.amounts])
        is_fraud = np.concatenate([is_fraud, bursts.is_fraud])
        scenario = np.concatenate([scenario, bursts.scenario])
        attacks.extend(bursts.attacks)

    # Chronological deterministic ordering before assigning transaction IDs
    order = np.lexsort((np.arange(len(event_ts)), amounts, cust_idx, merch_idx, event_ts))
    event_ts = event_ts[order]
    cust_idx = cust_idx[order]
    merch_idx = merch_idx[order]
    amounts = amounts[order]
    is_fraud = is_fraud[order]
    scenario = scenario[order]

    n_tx = len(event_ts)
    tx_ids = np.array([f"tx_{i + 1:09d}" for i in range(n_tx)], dtype=str)
    channels = entities.merch_channel[merch_idx]
    device_ids: list[str | None] = [
        str(entities.cust_device_ids[c_id]) if ch == "ecommerce" else None
        for c_id, ch in zip(cust_idx, channels, strict=True)
    ]

    tx_table = pa.table(
        {
            "transaction_id": pa.array(tx_ids.tolist(), type=pa.string()),
            "event_time": pa.array(event_ts, type=pa.timestamp("s", tz="UTC")),
            "card_id": pa.array(entities.card_ids[cust_idx].tolist(), type=pa.string()),
            "customer_id": pa.array(entities.customer_ids[cust_idx].tolist(), type=pa.string()),
            "merchant_id": pa.array(entities.merchant_ids[merch_idx].tolist(), type=pa.string()),
            "mcc": pa.array(entities.merch_mcc[merch_idx].tolist(), type=pa.string()),
            "amount": pa.array(amounts, type=pa.float64()),
            "currency": pa.array(["EUR"] * n_tx, type=pa.string()),
            "channel": pa.array(channels.tolist(), type=pa.string()),
            "lat": pa.array(entities.merch_lat[merch_idx], type=pa.float64()),
            "lon": pa.array(entities.merch_lon[merch_idx], type=pa.float64()),
            "device_id": pa.array(device_ids, type=pa.string()),
            "source_dataset": pa.array(["simulator"] * n_tx, type=pa.string()),
        },
        schema=TRANSACTIONS_ARROW_SCHEMA,
    )

    truth_table = pa.table(
        {
            "transaction_id": pa.array(tx_ids.tolist(), type=pa.string()),
            "is_fraud": pa.array(is_fraud.tolist(), type=pa.bool_()),
            "scenario": pa.array(scenario.tolist(), type=pa.string()),
        },
        schema=TRUTH_ARROW_SCHEMA,
    )

    labels_table = generate_chargeback_labels(tx_ids, event_ts, is_fraud, cfg.delay, rng)

    sorted_attacks: list[AttackWindow] = sorted(
        attacks, key=lambda a: (a.start_time, a.scenario, a.entity_id)
    )
    attacks_table = (
        pa.Table.from_pylist(
            [
                {
                    "scenario": a.scenario,
                    "entity_id": a.entity_id,
                    "start_time": a.start_time,
                    "end_time": a.end_time,
                    "rate": a.rate,
                }
                for a in sorted_attacks
            ],
            schema=ATTACKS_ARROW_SCHEMA,
        )
        if sorted_attacks
        else pa.Table.from_pylist([], schema=ATTACKS_ARROW_SCHEMA)
    )

    pq.write_table(tx_table, out_dir / "transactions.parquet")
    pq.write_table(truth_table, out_dir / "truth.parquet")
    pq.write_table(labels_table, out_dir / "labels.parquet")
    pq.write_table(attacks_table, out_dir / "attacks.parquet")

    n_frauds = int(is_fraud.sum())
    manifest: dict[str, Any] = {
        "seed": cfg.seed,
        "config_hash": _config_hash(cfg, config_hash),
        "start_date": cfg.start_date,
        "n_days": cfg.n_days,
        "n_customers": cfg.n_customers,
        "n_merchants": cfg.n_merchants,
        "n_transactions": n_tx,
        "n_frauds": n_frauds,
        "fraud_rate": round(n_frauds / n_tx, 6) if n_tx > 0 else 0.0,
        "n_labels": int(labels_table.num_rows),
        "n_attacks": int(attacks_table.num_rows),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
