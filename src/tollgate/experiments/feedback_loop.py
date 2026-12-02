"""Delayed-feedback and human-review weekly retraining experiment (Dal Pozzolo et al.)."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tollgate.config import PolicyConfig, TrainingConfig, config_sha256, load_yaml_config
from tollgate.decision.policy import decide_batch, realized_cost_batch
from tollgate.experiments.review import select_daily_review_queue
from tollgate.features.specs import FEATURES_FULL
from tollgate.training.calibration import IsotonicCalibrator
from tollgate.training.train import _train_lgbm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STRATEGIES: tuple[str, ...] = (
    "static",
    "matured_only",
    "matured_plus_review",
    "dal_pozzolo",
)


@dataclass(frozen=True)
class StrategyModel:
    """Calibrated LightGBM model pair supporting delayed and feedback blending."""

    delayed_booster: lgb.Booster
    delayed_cal: IsotonicCalibrator
    feedback_booster: lgb.Booster | None = None
    feedback_cal: IsotonicCalibrator | None = None
    feedback_base_rate: float = 0.02
    pop_base_rate: float = 0.02
    feedback_weight: float = 0.5


@dataclass(frozen=True)
class WeeklyRecord:
    """Weekly realized evaluation metrics for one strategy."""

    strategy: str
    week: int
    start_day: int
    end_day: int
    tx_count: int
    fraud_count: int
    decline_count: int
    challenge_count: int
    net_savings_eur: float
    cumulative_net_savings_eur: float
    visible_train_rows: int


@dataclass(frozen=True)
class FeedbackLoopResult:
    """Aggregated weekly metrics and cumulative savings per strategy."""

    weekly: pd.DataFrame
    totals: pd.DataFrame
    attack_onset_days: list[tuple[int, str]]
    report_path: Path | None = None
    plot_path: Path | None = None


def visible_matured_and_review_mask(
    *,
    as_of_day: float,
    tx_day: NDArray[np.float64],
    observed_mask: NDArray[np.bool_],
    dispute_window_days: int,
    review_mask: NDArray[np.bool_] | None = None,
    review_label_day: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return boolean masks of strictly visible matured and reviewed rows at ``as_of_day``.

    Selection bias rule: declined unreviewed transactions have ``observed_mask == False``
    so they never produce matured labels. Matured rows require
    ``tx_day + dispute_window_days <= as_of_day``.
    Review rows require ``review_mask`` and ``review_label_day <= as_of_day``.
    """
    matured = observed_mask & ((tx_day + float(dispute_window_days)) <= float(as_of_day))
    if review_mask is not None and review_label_day is not None:
        reviewed = review_mask & (review_label_day <= float(as_of_day))
    else:
        reviewed = np.zeros(len(tx_day), dtype=bool)
    return matured, reviewed


def _fit_calibrated_booster(
    x: NDArray[np.float64],
    y: NDArray[np.int64],
    feature_names: list[str],
    *,
    seed: int,
    num_boost_round: int,
    cal_fraction: float = 0.15,
) -> tuple[lgb.Booster, IsotonicCalibrator]:
    n = len(y)
    split = max(10, int(n * (1.0 - cal_fraction)))
    split = min(split, max(1, n - 5))
    x_tr, y_tr = x[:split], y[:split]
    x_ca, y_ca = x[split:], y[split:]

    booster = _train_lgbm(x_tr, y_tr, feature_names, seed=seed, num_boost_round=num_boost_round)
    if len(y_ca) >= 10 and len(np.unique(y_ca)) == 2:
        raw_ca = np.asarray(booster.predict(x_ca), dtype=np.float64)
        cal = IsotonicCalibrator.fit(raw_ca, y_ca)
    else:
        raw_tr = np.asarray(booster.predict(x_tr), dtype=np.float64)
        cal = IsotonicCalibrator.fit(raw_tr, y_tr)
    return booster, cal


def _prior_correct_probs(
    probs: NDArray[np.float64],
    *,
    sample_rate: float,
    pop_rate: float,
) -> NDArray[np.float64]:
    """Shift classifier probabilities from ``sample_rate`` to population prior ``pop_rate``."""
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    s = min(max(float(sample_rate), 1e-5), 1.0 - 1e-5)
    pi = min(max(float(pop_rate), 1e-5), 1.0 - 1e-5)
    logit_p = np.log(p / (1.0 - p))
    shift = np.log(pi / (1.0 - pi)) - np.log(s / (1.0 - s))
    shifted = np.clip(logit_p + shift, -30.0, 30.0)
    return np.asarray(1.0 / (1.0 + np.exp(-shifted)), dtype=np.float64)


def _predict_strategy_probs(model: StrategyModel, x: NDArray[np.float64]) -> NDArray[np.float64]:
    raw_d = np.asarray(model.delayed_booster.predict(x), dtype=np.float64)
    p_d = model.delayed_cal.predict(raw_d)
    if model.feedback_booster is None or model.feedback_cal is None:
        return p_d
    raw_f = np.asarray(model.feedback_booster.predict(x), dtype=np.float64)
    p_f_rev = model.feedback_cal.predict(raw_f)
    p_f = _prior_correct_probs(
        p_f_rev,
        sample_rate=model.feedback_base_rate,
        pop_rate=model.pop_base_rate,
    )
    w = min(max(model.feedback_weight, 0.0), 1.0)
    return np.clip((1.0 - w) * p_d + w * p_f, 0.0, 1.0)


def _load_aligned_arrays(
    features_path: Path,
    sim_dir: Path,
) -> dict[str, Any]:
    truth_path = sim_dir / "truth.parquet"
    labels_path = sim_dir / "labels.parquet"
    attacks_path = sim_dir / "attacks.parquet"

    feature_cols = ", ".join(f"f.{col}" for col in FEATURES_FULL)
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            WITH cb AS (
                SELECT
                    transaction_id,
                    MIN(label_time) AS chargeback_time
                FROM read_parquet('{labels_path.as_posix()}')
                WHERE is_fraud = TRUE
                GROUP BY transaction_id
            )
            SELECT
                f.event_time,
                CAST(t.is_fraud AS INTEGER) AS y_true,
                cb.chargeback_time,
                {feature_cols}
            FROM read_parquet('{features_path.as_posix()}') f
            JOIN read_parquet('{truth_path.as_posix()}') t
                ON f.transaction_id = t.transaction_id
            LEFT JOIN cb
                ON f.transaction_id = cb.transaction_id
            ORDER BY f.event_time, f.transaction_id
            """
        ).df()
        attacks_df = (
            con.execute(
                f"""
                SELECT scenario, MIN(start_time) AS first_start
                FROM read_parquet('{attacks_path.as_posix()}')
                GROUP BY scenario
                ORDER BY first_start
                """
            ).df()
            if attacks_path.exists()
            else pd.DataFrame(columns=["scenario", "first_start"])
        )
    finally:
        con.close()

    if df.empty:
        msg = f"No rows found joining {features_path} and {truth_path}."
        raise ValueError(msg)

    event_ts = pd.to_datetime(df["event_time"], utc=True)
    start_dt = event_ts.iloc[0].normalize()
    tx_day = (event_ts - start_dt).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    tx_day_int = np.floor(tx_day).astype(np.int64)

    cb_ts = pd.to_datetime(df["chargeback_time"], utc=True)
    cb_day = np.where(
        cb_ts.notna().to_numpy(),
        (cb_ts - start_dt).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0,
        np.inf,
    )

    attack_onsets: list[tuple[int, str]] = []
    if not attacks_df.empty:
        for _, row in attacks_df.iterrows():
            onset_dt = pd.Timestamp(row["first_start"])
            if onset_dt.tzinfo is None:
                onset_dt = onset_dt.tz_localize("UTC")
            else:
                onset_dt = onset_dt.tz_convert("UTC")
            onset_day = int(np.floor((onset_dt - start_dt).total_seconds() / 86400.0))
            attack_onsets.append((onset_day, str(row["scenario"])))

    x = df[FEATURES_FULL].to_numpy(dtype=np.float64, copy=True)
    amounts = df["amount"].to_numpy(dtype=np.float64, copy=True)
    y_true = df["y_true"].to_numpy(dtype=np.int64, copy=True)
    return {
        "x": x,
        "amounts": amounts,
        "y_true": y_true,
        "tx_day": tx_day,
        "tx_day_int": tx_day_int,
        "chargeback_day": cb_day,
        "start_dt": start_dt,
        "attack_onsets": attack_onsets,
    }


def run_feedback_loop_arrays(
    *,
    x: NDArray[np.float64],
    amounts: NDArray[np.float64],
    y_true: NDArray[np.int64],
    tx_day: NDArray[np.float64],
    tx_day_int: NDArray[np.int64],
    policy_cfg: PolicyConfig,
    dispute_window_days: int = 30,
    review_capacity_per_day: int = 50,
    review_delay_days: int = 1,
    bootstrap_end_day: int = 28,
    retrain_interval_days: int = 7,
    feedback_window_days: int = 21,
    max_train_rows: int = 250_000,
    num_boost_round: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the 4-strategy weekly delayed-label and review feedback simulation."""
    n = len(y_true)
    max_day = int(tx_day_int.max()) + 1
    always_approve_dec = np.full(n, "approve", dtype="<U16")
    baseline_cost = realized_cost_batch(y_true, always_approve_dec, amounts, policy_cfg)

    day_slices: dict[int, NDArray[np.int64]] = {
        d: np.flatnonzero(tx_day_int == d).astype(np.int64, copy=False)
        for d in range(bootstrap_end_day, max_day)
    }

    # Bootstrap historical model M0 on pre-launch days [0, bootstrap_end_day)
    boot_idx = np.flatnonzero(tx_day_int < bootstrap_end_day)
    boot_split = max(10, int(len(boot_idx) * 0.75))
    boot_b, boot_c = _fit_calibrated_booster(
        x[boot_idx],
        y_true[boot_idx],
        FEATURES_FULL,
        seed=seed,
        num_boost_round=num_boost_round,
        cal_fraction=max(0.10, 1.0 - boot_split / max(len(boot_idx), 1)),
    )
    base_rate = float(np.mean(y_true[boot_idx])) if len(boot_idx) > 0 else 0.02
    initial_model = StrategyModel(
        delayed_booster=boot_b,
        delayed_cal=boot_c,
        pop_base_rate=base_rate,
    )

    rng = np.random.default_rng(seed)
    records: list[WeeklyRecord] = []

    for strategy in STRATEGIES:
        model = initial_model
        observed_mask = tx_day_int < bootstrap_end_day
        review_mask = np.zeros(n, dtype=bool)
        review_label_day = np.full(n, np.inf, dtype=np.float64)
        cumulative_savings = 0.0
        last_train_rows = len(boot_idx)

        for week_start in range(bootstrap_end_day, max_day, retrain_interval_days):
            week_end = min(week_start + retrain_interval_days, max_day)

            # Weekly retraining before scoring week [week_start, week_end)
            if strategy != "static" and week_start > bootstrap_end_day:
                matured, reviewed = visible_matured_and_review_mask(
                    as_of_day=float(week_start),
                    tx_day=tx_day,
                    observed_mask=observed_mask,
                    dispute_window_days=dispute_window_days,
                    review_mask=review_mask if strategy != "matured_only" else None,
                    review_label_day=review_label_day if strategy != "matured_only" else None,
                )
                if strategy == "matured_only":
                    train_idx = np.flatnonzero(matured)
                    if len(train_idx) > max_train_rows:
                        keep = rng.choice(train_idx, size=max_train_rows, replace=False)
                        train_idx = np.sort(keep)
                    if len(train_idx) >= 50 and len(np.unique(y_true[train_idx])) == 2:
                        last_train_rows = len(train_idx)
                        b_d, c_d = _fit_calibrated_booster(
                            x[train_idx],
                            y_true[train_idx],
                            FEATURES_FULL,
                            seed=seed + week_start,
                            num_boost_round=num_boost_round,
                        )
                        model = StrategyModel(
                            delayed_booster=b_d,
                            delayed_cal=c_d,
                            pop_base_rate=float(np.mean(y_true[train_idx])),
                        )
                elif strategy == "matured_plus_review":
                    combined_idx = np.flatnonzero(matured | reviewed)
                    if len(combined_idx) > max_train_rows:
                        # Preserve all review labels and sample matured rows up to cap
                        rev_idx = np.flatnonzero(reviewed)
                        mat_only_idx = np.flatnonzero(matured & ~reviewed)
                        mat_cap = max(100, max_train_rows - len(rev_idx))
                        if len(mat_only_idx) > mat_cap:
                            mat_only_idx = rng.choice(mat_only_idx, size=mat_cap, replace=False)
                        combined_idx = np.sort(np.concatenate([mat_only_idx, rev_idx]))
                    if len(combined_idx) >= 50 and len(np.unique(y_true[combined_idx])) == 2:
                        last_train_rows = len(combined_idx)
                        b_j, c_j = _fit_calibrated_booster(
                            x[combined_idx],
                            y_true[combined_idx],
                            FEATURES_FULL,
                            seed=seed + week_start,
                            num_boost_round=num_boost_round,
                        )
                        model = StrategyModel(
                            delayed_booster=b_j,
                            delayed_cal=c_j,
                            pop_base_rate=float(np.mean(y_true[combined_idx])),
                        )
                elif strategy == "dal_pozzolo":
                    mat_idx = np.flatnonzero(matured)
                    if len(mat_idx) > max_train_rows:
                        mat_idx = np.sort(rng.choice(mat_idx, size=max_train_rows, replace=False))
                    b_d, c_d = model.delayed_booster, model.delayed_cal
                    pop_rate = model.pop_base_rate
                    if len(mat_idx) >= 50 and len(np.unique(y_true[mat_idx])) == 2:
                        b_d, c_d = _fit_calibrated_booster(
                            x[mat_idx],
                            y_true[mat_idx],
                            FEATURES_FULL,
                            seed=seed + week_start,
                            num_boost_round=num_boost_round,
                        )
                        pop_rate = float(np.mean(y_true[mat_idx]))

                    recent_rev = reviewed & (tx_day >= float(week_start - feedback_window_days))
                    rev_idx = np.flatnonzero(recent_rev)
                    if len(rev_idx) < 80:
                        rev_idx = np.flatnonzero(reviewed)
                    b_f: lgb.Booster | None = model.feedback_booster
                    c_f: IsotonicCalibrator | None = model.feedback_cal
                    f_rate = model.feedback_base_rate
                    if len(rev_idx) >= 50 and len(np.unique(y_true[rev_idx])) == 2:
                        b_f, c_f = _fit_calibrated_booster(
                            x[rev_idx],
                            y_true[rev_idx],
                            FEATURES_FULL,
                            seed=seed + 1000 + week_start,
                            num_boost_round=max(60, num_boost_round // 2),
                        )
                        f_rate = float(np.mean(y_true[rev_idx]))
                    last_train_rows = int(len(mat_idx) + len(rev_idx))
                    model = StrategyModel(
                        delayed_booster=b_d,
                        delayed_cal=c_d,
                        feedback_booster=b_f,
                        feedback_cal=c_f,
                        feedback_base_rate=f_rate,
                        pop_base_rate=pop_rate,
                        feedback_weight=0.5,
                    )

            week_tx = 0
            week_fraud = 0
            week_declines = 0
            week_challenges = 0
            week_savings = 0.0

            for day in range(week_start, week_end):
                idx = day_slices.get(day)
                if idx is None or len(idx) == 0:
                    continue
                probs = _predict_strategy_probs(model, x[idx])
                decs, _ = decide_batch(probs, amounts[idx], policy_cfg)
                day_cost = realized_cost_batch(y_true[idx], decs, amounts[idx], policy_cfg)
                week_savings += float(baseline_cost[idx].sum() - day_cost.sum())
                week_tx += len(idx)
                week_fraud += int(y_true[idx].sum())
                week_declines += int(np.sum(decs == "decline"))
                week_challenges += int(np.sum(decs == "challenge"))

                # Selection bias: unreviewed declined tx never produce matured labels
                observed_mask[idx] = decs != "decline"

                if strategy in ("matured_plus_review", "dal_pozzolo"):
                    selection = select_daily_review_queue(
                        probs,
                        amounts[idx],
                        decs,
                        policy_cfg,
                        k=review_capacity_per_day,
                    )
                    if len(selection.indices) > 0:
                        chosen_global = idx[selection.indices]
                        review_mask[chosen_global] = True
                        review_label_day[chosen_global] = float(day + review_delay_days)

            cumulative_savings += week_savings
            records.append(
                WeeklyRecord(
                    strategy=strategy,
                    week=week_start // 7,
                    start_day=week_start,
                    end_day=week_end - 1,
                    tx_count=week_tx,
                    fraud_count=week_fraud,
                    decline_count=week_declines,
                    challenge_count=week_challenges,
                    net_savings_eur=week_savings,
                    cumulative_net_savings_eur=cumulative_savings,
                    visible_train_rows=last_train_rows,
                )
            )

    weekly_df = pd.DataFrame([r.__dict__ for r in records])
    totals_df = (
        weekly_df.groupby("strategy", as_index=False, sort=False)
        .agg(
            total_tx=("tx_count", "sum"),
            total_fraud=("fraud_count", "sum"),
            total_declines=("decline_count", "sum"),
            total_challenges=("challenge_count", "sum"),
            total_net_savings_eur=("net_savings_eur", "sum"),
        )
        .sort_values("total_net_savings_eur", ascending=False)
        .reset_index(drop=True)
    )
    return weekly_df, totals_df


def _save_feedback_plot(
    weekly_df: pd.DataFrame,
    attack_onsets: list[tuple[int, str]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels_map = {
        "static": "Static (day-28 frozen)",
        "matured_only": "Matured-only (30d lag, non-declined)",
        "matured_plus_review": "Matured + Review (K=50/day)",
        "dal_pozzolo": "Dal Pozzolo (Delayed + Feedback ensemble)",
    }

    for strat in STRATEGIES:
        sub = weekly_df[weekly_df["strategy"] == strat]
        axes[0].plot(
            sub["start_day"],
            sub["net_savings_eur"],
            marker="o",
            linewidth=1.8,
            label=labels_map.get(strat, strat),
        )
        axes[1].plot(
            sub["start_day"],
            sub["cumulative_net_savings_eur"],
            marker="o",
            linewidth=1.8,
            label=labels_map.get(strat, strat),
        )

    for ax in axes:
        for onset_day, scenario in attack_onsets:
            if onset_day >= 28:
                ax.axvline(
                    onset_day,
                    color="#c0392b",
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.8,
                )
                ax.text(
                    onset_day + 0.8,
                    ax.get_ylim()[1] * 0.92,
                    scenario,
                    rotation=90,
                    fontsize=7.5,
                    color="#c0392b",
                    va="top",
                )
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set_xlabel("Simulation Day")
        ax.grid(alpha=0.3)

    axes[0].set_title("Weekly Net Savings vs Always-Approve (EUR)")
    axes[0].set_ylabel("Weekly Net Savings (EUR)")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Cumulative Net Savings (Days 28-119)")
    axes[1].set_ylabel("Cumulative Net Savings (EUR)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_feedback_loop_experiment(
    *,
    features_path: Path = Path("data/features/features.parquet"),
    sim_dir: Path = Path("data/sim"),
    policy_path: Path = Path("configs/policy.yaml"),
    training_path: Path = Path("configs/training.yaml"),
    out_path: Path = Path("reports/feedback_loop.md"),
    review_capacity_per_day: int = 50,
    review_delay_days: int = 1,
    command_str: str = "uv run tollgate experiment feedback-loop",
) -> FeedbackLoopResult:
    """Execute the full feedback-loop experiment and write markdown report and PNG plot."""
    policy_cfg = load_yaml_config(policy_path, PolicyConfig)
    train_cfg = load_yaml_config(training_path, TrainingConfig)
    data = _load_aligned_arrays(features_path, sim_dir)

    weekly_df, totals_df = run_feedback_loop_arrays(
        x=data["x"],
        amounts=data["amounts"],
        y_true=data["y_true"],
        tx_day=data["tx_day"],
        tx_day_int=data["tx_day_int"],
        policy_cfg=policy_cfg,
        dispute_window_days=train_cfg.dispute_window_days,
        review_capacity_per_day=review_capacity_per_day,
        review_delay_days=review_delay_days,
        seed=train_cfg.seed,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = out_path.parent / "feedback_loop_savings.png"
    _save_feedback_plot(weekly_df, data["attack_onsets"], plot_path)

    cfg_hash = (
        f"policy:{config_sha256(policy_path)[:12]},training:{config_sha256(training_path)[:12]}"
    )
    hw = f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs"

    onset_lines = [f"- Day {d}: `{scen}`" for d, scen in data["attack_onsets"]]
    lines = [
        "# Feedback-Loop & Delayed Labels Experiment",
        "",
        f"- **Date (UTC):** {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Seed:** {train_cfg.seed}",
        f"- **Config Hash:** `{cfg_hash}`",
        f"- **Dispute Window:** {train_cfg.dispute_window_days} days",
        f"- **Review Capacity:** K={review_capacity_per_day}/day ({review_delay_days}-day delay)",
        f"- **Hardware:** {hw}",
        f"- **Command:** `{command_str}`",
        "",
        "## Attack Schedule",
        "",
        *(onset_lines or ["- None recorded"]),
        "",
        "## Cumulative Summary (Days 28-119)",
        "",
        "| Strategy | Total Tx | Declines | Challenges | Cumulative Net Savings (EUR) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in totals_df.iterrows():
        lines.append(
            f"| `{row['strategy']}` | {int(row['total_tx']):,} | "
            f"{int(row['total_declines']):,} | {int(row['total_challenges']):,} | "
            f"EUR {row['total_net_savings_eur']:,.2f} |"
        )

    pivot = weekly_df.pivot(index="start_day", columns="strategy", values="net_savings_eur")
    header = (
        "| Week Start Day | `static` | `matured_only` | `matured_plus_review` | `dal_pozzolo` |"
    )
    lines.extend(
        [
            "",
            "## Weekly Net Savings Breakdown (EUR)",
            "",
            header,
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for start_day, prow in pivot.iterrows():
        lines.append(
            f"| {int(str(start_day))} | {prow['static']:,.2f} | {prow['matured_only']:,.2f} | "
            f"{prow['matured_plus_review']:,.2f} | {prow['dal_pozzolo']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## Weekly Savings Timeline",
            "",
            f"![Feedback-Loop Weekly Net Savings]({plot_path.name})",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return FeedbackLoopResult(
        weekly=weekly_df,
        totals=totals_df,
        attack_onset_days=data["attack_onsets"],
        report_path=out_path,
        plot_path=plot_path,
    )
