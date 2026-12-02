"""End-to-end drift recovery demo: gate rejection, safe promotion, and rollback."""

from __future__ import annotations

import os
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from tollgate.config import (
    PolicyConfig,
    RulesConfig,
    TrainingConfig,
    config_sha256,
    load_yaml_config,
)
from tollgate.features.specs import FEATURES_FULL, FEATURES_LITE
from tollgate.serving.runtime import ModelBundle
from tollgate.training.calibration import IsotonicCalibrator
from tollgate.training.promotion import PromotionReport, evaluate_promotion_gates
from tollgate.training.registry import ModelRegistry


def _train_unweighted_lgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    *,
    seed: int,
    num_boost_round: int = 200,
) -> lgb.Booster:
    params: dict[str, Any] = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.85,
        "seed": seed,
        "verbose": -1,
        "num_threads": 4,
    }
    dtrain = lgb.Dataset(x_train, label=y_train, feature_name=feature_names, free_raw_data=False)
    booster: lgb.Booster = lgb.train(params, dtrain, num_boost_round=num_boost_round)
    return booster


def _fit_cold_bundle(
    df_train: pd.DataFrame,
    df_cal: pd.DataFrame,
    *,
    version: str,
    seed: int,
    registry: ModelRegistry,
    set_as_challenger: bool,
) -> ModelBundle:
    x_tr_f = df_train[FEATURES_FULL].to_numpy(dtype=np.float64)
    x_tr_l = df_train[FEATURES_LITE].to_numpy(dtype=np.float64)
    y_tr = df_train["y_true"].to_numpy(dtype=np.int64)

    x_ca_f = df_cal[FEATURES_FULL].to_numpy(dtype=np.float64)
    x_ca_l = df_cal[FEATURES_LITE].to_numpy(dtype=np.float64)
    y_ca = df_cal["y_true"].to_numpy(dtype=np.int64)

    full_b = _train_unweighted_lgbm(x_tr_f, y_tr, FEATURES_FULL, seed=seed, num_boost_round=200)
    full_c = IsotonicCalibrator.fit(
        np.asarray(full_b.predict(x_ca_f), dtype=np.float64),
        y_ca,
    )
    lite_b = _train_unweighted_lgbm(x_tr_l, y_tr, FEATURES_LITE, seed=seed, num_boost_round=120)
    lite_c = IsotonicCalibrator.fit(
        np.asarray(lite_b.predict(x_ca_l), dtype=np.float64),
        y_ca,
    )
    registry.register_bundle(
        version=version,
        full_booster=full_b,
        full_calibrator=full_c,
        lite_booster=lite_b,
        lite_calibrator=lite_c,
        metadata={
            "version": version,
            "seed": seed,
            "features_full": FEATURES_FULL,
            "features_lite": FEATURES_LITE,
            "metrics": {},
        },
        set_as_challenger=set_as_challenger,
    )
    return ModelBundle.load_version(registry, version)


def _fit_warmstart_bundle(
    champion: ModelBundle,
    df_post_train: pd.DataFrame,
    *,
    version: str,
    seed: int,
    registry: ModelRegistry,
    num_boost_round: int = 5,
    learning_rate: float = 0.01,
) -> ModelBundle:
    """Continue champion trees on post-drift data with low learning rate to bound alert shift."""
    x_post = df_post_train[FEATURES_FULL].to_numpy(dtype=np.float64)
    y_post = df_post_train["y_true"].to_numpy(dtype=np.int64)
    dtrain = lgb.Dataset(x_post, label=y_post, feature_name=FEATURES_FULL, free_raw_data=False)
    warm_full: lgb.Booster = lgb.train(
        {
            "objective": "binary",
            "learning_rate": learning_rate,
            "num_leaves": 31,
            "min_data_in_leaf": 30,
            "feature_fraction": 0.85,
            "seed": seed,
            "verbose": -1,
            "num_threads": 4,
        },
        dtrain,
        num_boost_round=num_boost_round,
        init_model=champion.full_booster,
    )

    registry.register_bundle(
        version=version,
        full_booster=warm_full,
        full_calibrator=champion.full_calibrator,
        lite_booster=champion.lite_booster,
        lite_calibrator=champion.lite_calibrator,
        metadata={
            "version": version,
            "seed": seed,
            "features_full": FEATURES_FULL,
            "features_lite": FEATURES_LITE,
            "metrics": {},
        },
        set_as_challenger=True,
    )
    return ModelBundle.load_version(registry, version)


def _format_gate_rows(report: PromotionReport) -> list[str]:
    rows = [
        "| Gate | Status | Measured | Threshold | Detail |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for g in report.gates:
        status = "PASS" if g.passed else "FAIL"
        rows.append(
            f"| `{g.name}` | **{status}** | {g.value:.4f} | {g.threshold:.4f} | {g.detail} |"
        )
    return rows


def run_drift_recovery_demo(
    *,
    features_path: Path = Path("data/features/features.parquet"),
    sim_dir: Path = Path("data/sim"),
    policy_path: Path = Path("configs/policy.yaml"),
    rules_path: Path = Path("configs/rules.yaml"),
    training_path: Path = Path("configs/training.yaml"),
    out_path: Path = Path("reports/drift_recovery.md"),
) -> tuple[PromotionReport, PromotionReport]:
    """Demonstrate blocked cold retrain, safe warm-start promotion, and rollback."""
    policy_cfg = load_yaml_config(policy_path, PolicyConfig)
    rules_cfg = load_yaml_config(rules_path, RulesConfig)
    train_cfg = load_yaml_config(training_path, TrainingConfig)

    tx_path = sim_dir / "transactions.parquet"
    truth_path = sim_dir / "truth.parquet"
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
    finally:
        con.close()

    event_ts = pd.to_datetime(df["event_time"], utc=True)
    start_dt = event_ts.iloc[0].normalize()
    day_arr = np.floor((event_ts - start_dt).dt.total_seconds().to_numpy() / 86400.0).astype(
        np.int64
    )

    eval_df = df[day_arr >= 91].reset_index(drop=True)
    y_eval = eval_df["y_true"].to_numpy(dtype=np.int64)

    with tempfile.TemporaryDirectory(prefix="tollgate_recovery_") as tmpdir:
        registry = ModelRegistry(Path(tmpdir))

        # Pre-drift champion strictly before day-56 card_testing onset
        champ = _fit_cold_bundle(
            df[day_arr < 42],
            df[(day_arr >= 42) & (day_arr < 56)],
            version="pre-drift-v1",
            seed=train_cfg.seed,
            registry=registry,
            set_as_challenger=False,
        )

        # Stage 1: Cold-start post-drift retrain (triggers alert & disagreement guardrails)
        cold_chall = _fit_cold_bundle(
            df[day_arr < 77],
            df[(day_arr >= 77) & (day_arr < 91)],
            version="post-drift-cold-v2",
            seed=train_cfg.seed,
            registry=registry,
            set_as_challenger=True,
        )
        cold_report = evaluate_promotion_gates(
            champion=champ,
            challenger=cold_chall,
            eval_df=eval_df,
            y_true=y_eval,
            policy_cfg=policy_cfg,
            rules_cfg=rules_cfg,
            promotion_cfg=train_cfg.promotion,
            latency_trials=300,
        )

        # Stage 2: Native LightGBM warm-start continuation (10 trees, lr=0.01) on Days 0-90
        warm_chall = _fit_warmstart_bundle(
            champ,
            df[day_arr < 91],
            version="post-drift-warm-v2",
            seed=train_cfg.seed,
            registry=registry,
            num_boost_round=10,
            learning_rate=0.01,
        )
        warm_report = evaluate_promotion_gates(
            champion=champ,
            challenger=warm_chall,
            eval_df=eval_df,
            y_true=y_eval,
            policy_cfg=policy_cfg,
            rules_cfg=rules_cfg,
            promotion_cfg=train_cfg.promotion,
            latency_trials=300,
        )

        if warm_report.passed:
            promoted = registry.promote_challenger()
            champ_after_promote = registry.get_champion_version()
            rolled_back = registry.rollback()
            champ_after_rollback = registry.get_champion_version()
        else:
            promoted = "BLOCKED"
            champ_after_promote = registry.get_champion_version()
            rolled_back = "N/A"
            champ_after_rollback = registry.get_champion_version()

    cfg_hash = (
        f"policy:{config_sha256(policy_path)[:12]},"
        f"rules:{config_sha256(rules_path)[:12]},"
        f"training:{config_sha256(training_path)[:12]}"
    )
    hw = f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs"
    warm_delta = warm_report.challenger_net_savings_eur - warm_report.champion_net_savings_eur
    warm_lift_pct = 100.0 * warm_delta / max(abs(warm_report.champion_net_savings_eur), 1.0)

    lines = [
        "# Drift Recovery & Challenger Promotion Report",
        "",
        f"- **Date (UTC):** {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Seed:** {train_cfg.seed}",
        f"- **Config Hash:** `{cfg_hash}`",
        f"- **Hardware:** {hw}",
        "- **Command:** `uv run python scripts/drift_recovery.py`",
        "",
        "## Experiment Setup",
        "",
        f"- **Pre-drift Champion (`{champ.version}`):** Trained Days 0-41, calibrated Days 42-55",
        f"- **Stage 1 Cold-Start Challenger (`{cold_chall.version}`):** "
        "Trained Days 0-76, calibrated Days 77-90",
        f"- **Stage 2 Warm-Start Challenger (`{warm_chall.version}`):** "
        "10 incremental LightGBM trees (`lr=0.01`) on Days 0-90 preserving champion calibration",
        f"- **Post-drift Holdout (Days 91-119):** {len(eval_df):,} transactions",
        "",
        f"## Stage 1: Cold-Start Retrain Gate Evaluation (`{cold_chall.version}`)",
        "",
        f"- **Verdict:** `{'PASSED' if cold_report.passed else 'BLOCKED'}`",
        "",
        *_format_gate_rows(cold_report),
        "",
        f"## Stage 2: Bounded Warm-Start Gate Evaluation (`{warm_chall.version}`)",
        "",
        f"- **Verdict:** `{'PASSED' if warm_report.passed else 'BLOCKED'}`",
        "",
        *_format_gate_rows(warm_report),
        "",
        "## Recovery Summary & Rollback Verification",
        "",
        f"- **Pre-drift Champion Net Savings (Days 91-119):** "
        f"EUR {warm_report.champion_net_savings_eur:,.2f}",
        f"- **Promoted Challenger Net Savings (Days 91-119):** "
        f"EUR {warm_report.challenger_net_savings_eur:,.2f} "
        f"({warm_delta:+,.2f} EUR, {warm_lift_pct:+.2f}%)",
        f"- **Registry Promotion:** `{promoted}` (champion -> `{champ_after_promote}`)",
        f"- **Registry Rollback:** `{rolled_back}` (champion -> `{champ_after_rollback}`)",
        "",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return cold_report, warm_report


if __name__ == "__main__":
    cold_rep, warm_rep = run_drift_recovery_demo()
    print("=== Stage 1 (Cold-Start Blocked Check) ===")
    for gate in cold_rep.gates:
        print(f"[{'PASS' if gate.passed else 'FAIL'}] {gate.name}: {gate.detail}")
    print(f"Stage 1 passed={cold_rep.passed}")
    print("=== Stage 2 (Bounded Warm-Start Check) ===")
    for gate in warm_rep.gates:
        print(f"[{'PASS' if gate.passed else 'FAIL'}] {gate.name}: {gate.detail}")
    print(f"Stage 2 passed={warm_rep.passed}; report written to reports/drift_recovery.md")
