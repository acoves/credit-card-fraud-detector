"""Daily feature/score PSI, lagged calibration, alert rate, and time-to-detect reporting."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from tollgate.config import (
    PolicyConfig,
    RulesConfig,
    TrainingConfig,
    config_sha256,
    load_yaml_config,
)
from tollgate.decision.policy import decide_batch
from tollgate.decision.rules import evaluate_rules_batch
from tollgate.features.specs import FEATURES_FULL
from tollgate.monitoring.psi import compute_psi, compute_psi_splits
from tollgate.serving.runtime import ModelBundle
from tollgate.training.registry import ModelRegistry

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class AttackDetectionSummary:
    """Objective time-to-detect metrics relative to ground-truth attack schedule."""

    scenario: str
    onset_day: int
    first_psi_alert_day: int | None
    first_alert_rate_2x_day: int | None
    time_to_detect_days: int | None
    time_to_detect_hours: float | None
    trigger_signal: str


@dataclass(frozen=True)
class DriftReportResult:
    """Daily drift timeline and time-to-detect evaluation summary."""

    daily_metrics: pd.DataFrame
    top_features: list[str]
    baseline_alert_rate: float
    detections: list[AttackDetectionSummary]
    report_path: Path | None = None
    plot_path: Path | None = None


def compute_time_to_detect(
    daily_df: pd.DataFrame,
    attack_onsets: list[tuple[int, str]],
    *,
    baseline_alert_rate: float,
    psi_threshold: float = 0.25,
    alert_multiplier: float = 2.0,
) -> list[AttackDetectionSummary]:
    """Measure days/hours from attack onset to first PSI > threshold or alert > 2x baseline."""
    results: list[AttackDetectionSummary] = []
    rate_limit = max(baseline_alert_rate * alert_multiplier, 1e-6)

    for onset_day, scenario in attack_onsets:
        after = daily_df[daily_df["day"] >= onset_day].sort_values("day")
        psi_hits = after[
            (after["score_psi"] > psi_threshold) | (after["top_feature_max_psi"] > psi_threshold)
        ]
        rate_hits = after[after["alert_rate"] > rate_limit]

        first_psi = int(psi_hits.iloc[0]["day"]) if not psi_hits.empty else None
        first_rate = int(rate_hits.iloc[0]["day"]) if not rate_hits.empty else None

        candidates: list[tuple[int, str]] = []
        if first_psi is not None:
            candidates.append((first_psi, "psi>0.25"))
        if first_rate is not None:
            candidates.append((first_rate, "alert_rate>2x"))

        if candidates:
            det_day, trigger = min(candidates, key=lambda item: item[0])
            ttd_days = det_day - onset_day
            ttd_hours: float | None = float(ttd_days * 24.0)
        else:
            ttd_days = None
            ttd_hours = None
            trigger = "not_detected"

        results.append(
            AttackDetectionSummary(
                scenario=scenario,
                onset_day=onset_day,
                first_psi_alert_day=first_psi,
                first_alert_rate_2x_day=first_rate,
                time_to_detect_days=ttd_days,
                time_to_detect_hours=ttd_hours,
                trigger_signal=trigger,
            )
        )
    return results


def _save_drift_plot(
    daily_df: pd.DataFrame,
    attack_onsets: list[tuple[int, str]],
    baseline_alert_rate: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)

    # Panel 1: Score PSI & Top-10 Max Feature PSI
    axes[0].plot(daily_df["day"], daily_df["score_psi"], label="Score PSI", linewidth=1.7)
    axes[0].plot(
        daily_df["day"],
        daily_df["top_feature_max_psi"],
        label="Max Top-10 Feature PSI",
        linewidth=1.5,
        alpha=0.85,
    )
    axes[0].axhline(
        0.25, color="#c0392b", linestyle=":", linewidth=1.2, label="PSI = 0.25 threshold"
    )
    axes[0].axhline(
        0.10, color="#d35400", linestyle=":", linewidth=0.9, label="PSI = 0.10 moderate"
    )
    axes[0].set_ylabel("PSI")
    axes[0].set_title("Daily Prediction Score & Top Feature PSI")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(alpha=0.3)

    # Panel 2: Daily Alert Rate vs 2x baseline
    axes[1].plot(
        daily_df["day"],
        daily_df["alert_rate"] * 100.0,
        label="Daily Alert Rate (%)",
        color="#2980b9",
        linewidth=1.7,
    )
    axes[1].axhline(
        baseline_alert_rate * 200.0,
        color="#c0392b",
        linestyle=":",
        linewidth=1.2,
        label=f"2x Reference Alert Rate ({baseline_alert_rate * 200.0:.2f}%)",
    )
    axes[1].set_ylabel("Decline / Alert Rate (%)")
    axes[1].set_title("Daily Hard-Alert Rate (Declines vs 2x Reference)")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(alpha=0.3)

    # Panel 3: Lagged Brier Score (on 30d matured days)
    matured_df = daily_df.dropna(subset=["lagged_brier_30d"])
    axes[2].plot(
        matured_df["day"],
        matured_df["lagged_brier_30d"],
        label="30d Matured Daily Brier Score",
        color="#27ae60",
        linewidth=1.6,
    )
    axes[2].set_ylabel("Brier Score")
    axes[2].set_xlabel("Simulation Day")
    axes[2].set_title("Lagged Calibration Quality (30-Day Matured Labels)")
    axes[2].legend(fontsize=8, loc="upper left")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        for onset_day, scenario in attack_onsets:
            ax.axvline(onset_day, color="#7f8c8d", linestyle="--", linewidth=1.1, alpha=0.8)
            if ax is axes[0]:
                ax.text(
                    onset_day + 0.5,
                    ax.get_ylim()[1] * 0.85,
                    scenario,
                    rotation=90,
                    fontsize=7.5,
                    color="#2c3e50",
                    va="top",
                )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_drift_monitoring(
    *,
    features_path: Path = Path("data/features/features.parquet"),
    sim_dir: Path = Path("data/sim"),
    policy_path: Path = Path("configs/policy.yaml"),
    rules_path: Path = Path("configs/rules.yaml"),
    training_path: Path = Path("configs/training.yaml"),
    model_dir: Path = Path("artifacts/models"),
    out_path: Path = Path("reports/drift.md"),
    ref_start_day: int = 14,
    ref_end_day: int = 50,
    version: str | None = None,
    command_str: str = "uv run tollgate monitor drift",
) -> DriftReportResult:
    """Compute daily PSI, alert rate, lagged Brier, and time-to-detect against attacks.parquet."""
    policy_cfg = load_yaml_config(policy_path, PolicyConfig)
    rules_cfg = load_yaml_config(rules_path, RulesConfig)
    train_cfg = load_yaml_config(training_path, TrainingConfig)

    registry = ModelRegistry(model_dir)
    resolved_version = version or registry.get_champion_version()
    if resolved_version is None:
        msg = f"No champion model found in {model_dir}."
        raise RuntimeError(msg)
    bundle = ModelBundle.load_version(registry, resolved_version)

    # Top 10 features by LightGBM gain importance
    gain_imp = bundle.full_booster.feature_importance(importance_type="gain")
    top_order = np.argsort(-gain_imp)[:10]
    top_features = [bundle.features_full[int(i)] for i in top_order]

    tx_path = sim_dir / "transactions.parquet"
    truth_path = sim_dir / "truth.parquet"
    attacks_path = sim_dir / "attacks.parquet"
    f_cols = ", ".join(f"f.{c}" for c in FEATURES_FULL)

    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            SELECT
                f.event_time,
                tx.mcc,
                tx.channel,
                CAST(tr.is_fraud AS INTEGER) AS y_true,
                {f_cols}
            FROM read_parquet('{features_path.as_posix()}') f
            JOIN read_parquet('{tx_path.as_posix()}') tx
                ON f.transaction_id = tx.transaction_id
            JOIN read_parquet('{truth_path.as_posix()}') tr
                ON f.transaction_id = tr.transaction_id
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

    event_ts = pd.to_datetime(df["event_time"], utc=True)
    start_dt = event_ts.iloc[0].normalize()
    day_arr = np.floor((event_ts - start_dt).dt.total_seconds().to_numpy() / 86400.0).astype(
        np.int64
    )
    max_day = int(day_arr.max()) + 1

    x_full = df[bundle.features_full].to_numpy(dtype=np.float64)
    amounts = df["amount"].to_numpy(dtype=np.float64)
    y_true = df["y_true"].to_numpy(dtype=np.int64)
    probs = bundle.full_calibrator.predict(
        np.asarray(bundle.full_booster.predict(x_full), dtype=np.float64)
    )
    rule_actions, _ = evaluate_rules_batch(rules_cfg, df)
    ml_dec, _ = decide_batch(probs, amounts, policy_cfg)
    decisions = np.where(rule_actions != "", rule_actions, ml_dec)
    alert_mask = decisions == "decline"

    ref_mask = (day_arr >= ref_start_day) & (day_arr < ref_end_day)
    if not np.any(ref_mask):
        ref_mask = day_arr < max(1, max_day // 3)
    ref_probs = probs[ref_mask]
    score_splits = compute_psi_splits(ref_probs, n_bins=10)
    feat_ref_vals: dict[str, np.ndarray] = {}
    feat_splits: dict[str, np.ndarray] = {}
    for feat in top_features:
        vals = df[feat].to_numpy(dtype=np.float64)
        feat_ref_vals[feat] = vals[ref_mask]
        feat_splits[feat] = compute_psi_splits(vals[ref_mask], n_bins=10)

    baseline_alert_rate = float(np.mean(alert_mask[ref_mask]))
    matured_horizon = max_day - train_cfg.dispute_window_days

    daily_rows: list[dict[str, float | int | str | None]] = []
    for day in range(ref_start_day, max_day):
        d_mask = day_arr == day
        if not np.any(d_mask):
            continue
        score_psi = compute_psi(ref_probs, probs[d_mask], splits=score_splits)
        feat_psis: dict[str, float] = {}
        for feat in top_features:
            f_vals = df[feat].to_numpy(dtype=np.float64)[d_mask]
            feat_psis[feat] = compute_psi(feat_ref_vals[feat], f_vals, splits=feat_splits[feat])

        max_feat_name = max(feat_psis, key=lambda k: feat_psis[k])
        top_max_psi = feat_psis[max_feat_name]
        top_mean_psi = float(np.mean(list(feat_psis.values())))
        d_alert_rate = float(np.mean(alert_mask[d_mask]))
        lagged_brier = (
            float(brier_score_loss(y_true[d_mask], probs[d_mask]))
            if day < matured_horizon
            else None
        )

        row: dict[str, float | int | str | None] = {
            "day": int(day),
            "tx_count": int(np.sum(d_mask)),
            "fraud_rate": float(np.mean(y_true[d_mask])),
            "score_psi": score_psi,
            "top_feature_max_psi": top_max_psi,
            "top_feature_mean_psi": top_mean_psi,
            "top_drifted_feature": max_feat_name,
            "alert_rate": d_alert_rate,
            "lagged_brier_30d": lagged_brier,
        }
        for feat in top_features:
            row[f"psi_{feat}"] = feat_psis[feat]
        daily_rows.append(row)

    daily_df = pd.DataFrame(daily_rows)

    # Extract post-warmup attack events (both scenario starts and regime jumps if post-reference)
    attack_onsets: list[tuple[int, str]] = []
    if not attacks_df.empty:
        for _, arow in attacks_df.iterrows():
            onset_dt = pd.Timestamp(arow["first_start"])
            if onset_dt.tzinfo is None:
                onset_dt = onset_dt.tz_localize("UTC")
            else:
                onset_dt = onset_dt.tz_convert("UTC")
            onset_day = int(np.floor((onset_dt - start_dt).total_seconds() / 86400.0))
            if onset_day >= ref_start_day:
                attack_onsets.append((onset_day, str(arow["scenario"])))

    detections = compute_time_to_detect(
        daily_df,
        attack_onsets,
        baseline_alert_rate=baseline_alert_rate,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = out_path.parent / "drift_timeline.png"
    _save_drift_plot(daily_df, attack_onsets, baseline_alert_rate, plot_path)

    cfg_hash = (
        f"policy:{config_sha256(policy_path)[:12]},"
        f"rules:{config_sha256(rules_path)[:12]},"
        f"training:{config_sha256(training_path)[:12]}"
    )
    hw = f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs"

    lines = [
        "# Drift Monitoring & Time-to-Detect Report",
        "",
        f"- **Date (UTC):** {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Model Version:** `{resolved_version}`",
        f"- **Reference Window:** Days {ref_start_day}-{ref_end_day - 1}",
        f"- **Baseline Alert Rate:** {baseline_alert_rate * 100:.2f}% "
        f"(2x threshold: {baseline_alert_rate * 200:.2f}%)",
        f"- **Config Hash:** `{cfg_hash}`",
        f"- **Hardware:** {hw}",
        f"- **Command:** `{command_str}`",
        "",
        "## Time-to-Detect vs Attack Schedule (`attacks.parquet`)",
        "",
        "| Scenario | Onset Day | First PSI > 0.25 Day | First Alert > 2x Day | "
        "Time-to-Detect (Days) | Time-to-Detect (Hours) | Trigger |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for det in detections:
        psi_d = str(det.first_psi_alert_day) if det.first_psi_alert_day is not None else "—"
        rate_d = (
            str(det.first_alert_rate_2x_day) if det.first_alert_rate_2x_day is not None else "—"
        )
        ttd_d = str(det.time_to_detect_days) if det.time_to_detect_days is not None else "—"
        ttd_h = f"{det.time_to_detect_hours:.1f}" if det.time_to_detect_hours is not None else "—"
        lines.append(
            f"| `{det.scenario}` | {det.onset_day} | {psi_d} | {rate_d} | "
            f"{ttd_d} | {ttd_h} | `{det.trigger_signal}` |"
        )
    if not detections:
        lines.append("| — | — | — | — | — | — | `no_post_reference_attacks` |")

    lines.extend(
        [
            "",
            "## Top-10 Model Features Peak Daily PSI (Days 50-119)",
            "",
            "| Feature (Gain Rank) | Mean PSI (Post-Ref) | Max PSI (Post-Ref) | Peak Day |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    post_ref = daily_df[daily_df["day"] >= ref_end_day]
    if post_ref.empty:
        post_ref = daily_df
    for feat in top_features:
        col = f"psi_{feat}"
        peak_day = int(post_ref.sort_values(col, ascending=False).iloc[0]["day"])
        lines.append(
            f"| `{feat}` | {float(post_ref[col].mean()):.4f} | "
            f"{float(post_ref[col].max()):.4f} | {peak_day} |"
        )

    matured_days = daily_df.dropna(subset=["lagged_brier_30d"])
    pre_matured = matured_days[matured_days["day"] < ref_end_day]
    pre_brier = float(pre_matured["lagged_brier_30d"].mean()) if not pre_matured.empty else 0.0
    post_matured = matured_days[matured_days["day"] >= ref_end_day]
    post_brier_str = (
        f"{float(post_matured['lagged_brier_30d'].mean()):.5f}" if not post_matured.empty else "—"
    )

    peak_score_day = int(daily_df.sort_values("score_psi", ascending=False).iloc[0]["day"])
    peak_alert_day = int(daily_df.sort_values("alert_rate", ascending=False).iloc[0]["day"])
    lines.extend(
        [
            "",
            "## Calibration & Alert Drift Summary",
            "",
            f"- **Pre-drift mean 30d matured Brier (Days {ref_start_day}-{ref_end_day - 1}):** "
            f"{pre_brier:.5f}",
            f"- **Post-reference mean 30d matured Brier (Days {ref_end_day}-"
            f"{matured_horizon - 1}):** {post_brier_str}",
            f"- **Peak Score PSI:** {float(daily_df['score_psi'].max()):.4f} "
            f"(Day {peak_score_day})",
            f"- **Peak Alert Rate:** {float(daily_df['alert_rate'].max()) * 100:.2f}% "
            f"(Day {peak_alert_day})",
            "",
            "## Drift Timeline",
            "",
            f"![Drift Monitoring Timeline]({plot_path.name})",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return DriftReportResult(
        daily_metrics=daily_df,
        top_features=top_features,
        baseline_alert_rate=baseline_alert_rate,
        detections=detections,
        report_path=out_path,
        plot_path=plot_path,
    )
