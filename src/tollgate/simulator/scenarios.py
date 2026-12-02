"""Fraud scenario scheduling and v1 attack injectors."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from tollgate.config import DriftScheduleEntry, SimulatorConfig
from tollgate.schema import AttackWindow
from tollgate.simulator.entities import Entities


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


def utc_day_start(start_date: str) -> datetime:
    """Parse YYYY-MM-DD start_date into midnight UTC datetime."""
    dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=UTC)
    return dt
