"""Fraud scenario scheduling and attack injectors (v1 + v2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from tollgate.config import DriftScheduleEntry, SimulatorConfig
from tollgate.schema import AttackWindow
from tollgate.simulator.entities import Entities


@dataclass(frozen=True)
class InjectedEvents:
    """Additional synthetic fraud burst events injected into the transaction stream."""

    event_ts: NDArray[np.int64]
    cust_idx: NDArray[np.int64]
    merch_idx: NDArray[np.int64]
    amounts: NDArray[np.float64]
    is_fraud: NDArray[np.bool_]
    scenario: NDArray[np.str_]
    attacks: list[AttackWindow]


def schedule_rate_for_day(schedule: list[DriftScheduleEntry], day: int) -> float:
    """Return the active scenario rate on simulation day `day`."""
    for entry in schedule:
        if entry.start_day <= day < entry.end_day:
            return entry.rate
    return 0.0


def build_v1_compromised_windows(
    cfg: SimulatorConfig,
    entities: Entities,
    start_dt: datetime,
    rng: np.random.Generator,
) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[tuple[int, int]]], list[AttackWindow]]:
    """Pre-sample compromised merchant (28d) and compromised card (14d) intervals.

    Returns:
        merchant_windows: merchant_idx -> list of (start_day, end_day_exclusive)
        card_windows: customer_idx -> list of (start_day, end_day_exclusive)
        attacks: realized AttackWindow records for attacks.parquet
    """
    merchant_windows: dict[int, list[tuple[int, int]]] = {}
    card_windows: dict[int, list[tuple[int, int]]] = {}
    attacks: list[AttackWindow] = []

    merch_scale = max(entities.n_merchants / 800.0, 0.15)
    card_scale = max(entities.n_customers / 5000.0, 0.15)

    for day in range(cfg.n_days):
        m_rate = schedule_rate_for_day(cfg.compromised_merchant, day)
        if m_rate > 0.0:
            k_merch = int(rng.poisson(m_rate * 0.4 * merch_scale))
            if k_merch > 0:
                chosen = rng.choice(
                    entities.n_merchants,
                    size=min(k_merch, entities.n_merchants),
                    replace=False,
                )
                end_day = min(day + 28, cfg.n_days)
                for m_idx_raw in chosen:
                    m_idx = int(m_idx_raw)
                    merchant_windows.setdefault(m_idx, []).append((day, end_day))
                    attacks.append(
                        AttackWindow(
                            scenario="compromised_merchant",
                            entity_id=str(entities.merchant_ids[m_idx]),
                            start_time=start_dt + timedelta(days=day),
                            end_time=start_dt + timedelta(days=end_day),
                            rate=m_rate,
                        )
                    )

        c_rate = schedule_rate_for_day(cfg.compromised_card, day)
        if c_rate > 0.0:
            k_cards = int(rng.poisson(c_rate * 0.75 * card_scale))
            if k_cards > 0:
                chosen_c = rng.choice(
                    entities.n_customers,
                    size=min(k_cards, entities.n_customers),
                    replace=False,
                )
                end_day = min(day + 14, cfg.n_days)
                for c_idx_raw in chosen_c:
                    c_idx = int(c_idx_raw)
                    card_windows.setdefault(c_idx, []).append((day, end_day))
                    attacks.append(
                        AttackWindow(
                            scenario="compromised_card",
                            entity_id=str(entities.card_ids[c_idx]),
                            start_time=start_dt + timedelta(days=day),
                            end_time=start_dt + timedelta(days=end_day),
                            rate=c_rate,
                        )
                    )

    return merchant_windows, card_windows, attacks


def apply_v1_tx_scenarios(
    days: NDArray[np.int64],
    cust_indices: NDArray[np.int64],
    merch_indices: NDArray[np.int64],
    amounts: NDArray[np.float64],
    merchant_windows: dict[int, list[tuple[int, int]]],
    card_windows: dict[int, list[tuple[int, int]]],
    rng: np.random.Generator,
) -> tuple[NDArray[np.bool_], NDArray[np.str_]]:
    """Tag baseline transactions affected by compromised merchants or compromised cards."""
    n = len(days)
    is_fraud = np.zeros(n, dtype=bool)
    scenario = np.full(n, "legit", dtype=object)

    # Active lookup masks by (entity, day) for O(N) tagging
    max_day = int(days.max()) + 1 if n > 0 else 1
    if merchant_windows:
        for m_idx, intervals in merchant_windows.items():
            active_days = np.zeros(max_day, dtype=bool)
            for s_d, e_d in intervals:
                active_days[s_d : min(e_d, max_day)] = True
            hit = (merch_indices == m_idx) & active_days[days]
            is_fraud |= hit
            scenario[hit] = "compromised_merchant"

    if card_windows:
        for c_idx, intervals in card_windows.items():
            active_days = np.zeros(max_day, dtype=bool)
            for s_d, e_d in intervals:
                active_days[s_d : min(e_d, max_day)] = True
            cand = (cust_indices == c_idx) & active_days[days] & (~is_fraud)
            if np.any(cand):
                coin = rng.random(size=int(np.sum(cand))) < (1.0 / 3.0)
                cand_idx = np.flatnonzero(cand)[coin]
                is_fraud[cand_idx] = True
                amounts[cand_idx] = np.round(amounts[cand_idx] * 5.0, 2)
                scenario[cand_idx] = "compromised_card"

    return is_fraud, scenario.astype(str)


def generate_card_testing_bursts(
    cfg: SimulatorConfig,
    entities: Entities,
    start_dt: datetime,
    rng: np.random.Generator,
) -> InjectedEvents:
    """Generate v2 card-testing bursts driven by cfg.card_testing drift schedule.

    Each burst compromises one card: 5-20 small ecommerce probes (EUR 0.50-5.00)
    within ~120s at a single testing merchant, followed by 1-3 high-value ecommerce
    purchases (EUR 200-1,500) at other ecommerce merchants within 2 hours.
    """
    start_ts = int(start_dt.timestamp())
    max_ts = start_ts + cfg.n_days * 86400 - 1
    card_scale = max(entities.n_customers / 5000.0, 0.15)
    ecom_pool = entities.ecom_merchant_indices

    ts_list: list[int] = []
    cust_list: list[int] = []
    merch_list: list[int] = []
    amt_list: list[float] = []
    attacks: list[AttackWindow] = []

    for day in range(cfg.n_days):
        rate = schedule_rate_for_day(cfg.card_testing, day)
        if rate <= 0.0:
            continue
        k_bursts = int(rng.poisson(rate * 3.0 * card_scale))
        if k_bursts <= 0:
            continue

        day_start_ts = start_ts + day * 86400
        for _ in range(k_bursts):
            c_idx = int(rng.integers(0, entities.n_customers))
            test_m_pos = int(rng.integers(0, len(ecom_pool)))
            test_m_idx = int(ecom_pool[test_m_pos])

            other_ecom = np.delete(ecom_pool, test_m_pos) if len(ecom_pool) > 1 else ecom_pool

            # Leave room within simulation horizon for probes + cashout
            max_offset = max(1, min(72000, max_ts - day_start_ts - 7200))
            t0 = min(day_start_ts + int(rng.integers(0, max_offset)), max_ts - 300)
            t0 = max(t0, start_ts)

            n_probes = int(rng.integers(5, 21))
            probe_offsets = np.sort(rng.integers(0, 121, size=n_probes, dtype=np.int64))
            probe_ts = np.clip(t0 + probe_offsets, start_ts, max_ts)
            probe_amts = np.round(rng.uniform(0.5, 5.0, size=n_probes), 2)

            for p_ts, p_amt in zip(probe_ts, probe_amts, strict=True):
                ts_list.append(int(p_ts))
                cust_list.append(c_idx)
                merch_list.append(test_m_idx)
                amt_list.append(float(p_amt))

            n_cashout = int(rng.integers(1, 4))
            cash_offsets = np.sort(rng.integers(121, 7201, size=n_cashout, dtype=np.int64))
            cash_ts = np.clip(t0 + cash_offsets, start_ts, max_ts)
            cash_amts = np.round(rng.uniform(200.0, 1500.0, size=n_cashout), 2)
            cash_merchs = rng.choice(other_ecom, size=n_cashout)

            for c_ts, c_amt, c_m in zip(cash_ts, cash_amts, cash_merchs, strict=True):
                ts_list.append(int(c_ts))
                cust_list.append(c_idx)
                merch_list.append(int(c_m))
                amt_list.append(float(c_amt))

            burst_end_ts = int(max(probe_ts.max(), cash_ts.max()))
            attacks.append(
                AttackWindow(
                    scenario="card_testing",
                    entity_id=str(entities.card_ids[c_idx]),
                    start_time=datetime.fromtimestamp(int(probe_ts.min()), tz=UTC),
                    end_time=datetime.fromtimestamp(burst_end_ts, tz=UTC),
                    rate=rate,
                )
            )

    n = len(ts_list)
    if n == 0:
        return InjectedEvents(
            event_ts=np.empty(0, dtype=np.int64),
            cust_idx=np.empty(0, dtype=np.int64),
            merch_idx=np.empty(0, dtype=np.int64),
            amounts=np.empty(0, dtype=np.float64),
            is_fraud=np.empty(0, dtype=bool),
            scenario=np.empty(0, dtype=np.str_),
            attacks=[],
        )

    return InjectedEvents(
        event_ts=np.asarray(ts_list, dtype=np.int64),
        cust_idx=np.asarray(cust_list, dtype=np.int64),
        merch_idx=np.asarray(merch_list, dtype=np.int64),
        amounts=np.asarray(amt_list, dtype=np.float64),
        is_fraud=np.ones(n, dtype=bool),
        scenario=np.full(n, "card_testing", dtype="<U32"),
        attacks=attacks,
    )


def utc_day_start(start_date: str) -> datetime:
    """Parse YYYY-MM-DD start_date into midnight UTC datetime."""
    dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=UTC)
    return dt
