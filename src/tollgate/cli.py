"""Command-line interface for Tollgate."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from tollgate import __version__

app = typer.Typer(
    name="tollgate",
    help="Tollgate real-time transaction risk engine CLI.",
    no_args_is_help=True,
)
baseline_app = typer.Typer(help="Baseline modeling experiments.", no_args_is_help=True)
worker_app = typer.Typer(help="Streaming background workers.", no_args_is_help=True)
experiment_app = typer.Typer(
    help="Delayed-feedback and counterfactual experiments.", no_args_is_help=True
)
monitor_app = typer.Typer(help="Drift and calibration monitoring.", no_args_is_help=True)
app.add_typer(baseline_app, name="baseline")
app.add_typer(worker_app, name="worker")
app.add_typer(experiment_app, name="experiment")
app.add_typer(monitor_app, name="monitor")


@app.callback()
def main() -> None:
    """Tollgate real-time transaction risk engine CLI."""


@app.command()
def version() -> None:
    """Print the installed Tollgate version."""
    typer.echo(f"tollgate {__version__}")


@app.command()
def simulate(
    config: Annotated[
        Path,
        typer.Option("--config", help="Path to simulator YAML config."),
    ] = Path("configs/simulator.yaml"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for Parquet files and manifest."),
    ] = Path("data/sim"),
) -> None:
    """Run the deterministic transaction and delayed-label simulator."""
    import json

    from tollgate.simulator.config import load_simulator_config
    from tollgate.simulator.generator import run_simulation

    cfg, cfg_hash = load_simulator_config(config)
    manifest = run_simulation(cfg, out, config_hash=cfg_hash)
    typer.echo(json.dumps(manifest, indent=2))


@app.command("build-features")
def build_features(
    sim: Annotated[
        Path,
        typer.Option("--sim", help="Directory containing simulator Parquet files."),
    ] = Path("data/sim"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output Parquet file for computed offline features."),
    ] = Path("data/features/features.parquet"),
) -> None:
    """Build point-in-time offline features from simulated transactions."""
    from tollgate.features.offline import build_features_from_sim

    result = build_features_from_sim(sim, out)
    typer.echo(f"Wrote offline features to {result}")


@app.command()
def train(
    config: Annotated[
        Path,
        typer.Option("--config", help="Path to training YAML config."),
    ] = Path("configs/training.yaml"),
    features: Annotated[
        Path,
        typer.Option("--features", help="Path to offline features.parquet."),
    ] = Path("data/features/features.parquet"),
    sim: Annotated[
        Path,
        typer.Option("--sim", help="Directory containing simulator Parquet files."),
    ] = Path("data/sim"),
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Model registry output directory."),
    ] = Path("artifacts/models"),
) -> None:
    """Train baselines and LightGBM models, calibrate, and register bundle."""
    import json

    from tollgate.training.train import run_training

    version, metadata = run_training(
        config_path=config,
        features_path=features,
        sim_dir=sim,
        model_dir=model_dir,
    )
    typer.echo(f"Registered model {version}")
    typer.echo(json.dumps(metadata["metrics"], indent=2))


@app.command()
def evaluate(
    policy: Annotated[
        Path,
        typer.Option("--policy", help="Path to policy YAML config."),
    ] = Path("configs/policy.yaml"),
    rules: Annotated[
        Path,
        typer.Option("--rules", help="Path to rules YAML config."),
    ] = Path("configs/rules.yaml"),
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Model registry directory."),
    ] = Path("artifacts/models"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output markdown report path."),
    ] = Path("reports/evaluation.md"),
    version: Annotated[
        str | None,
        typer.Option("--version", help="Model version to evaluate (defaults to champion)."),
    ] = None,
) -> None:
    """Evaluate trained models and cost-policy sensitivity on temporal holdout."""
    from tollgate.evaluation.report import run_evaluation

    cmd = (
        f"uv run tollgate evaluate --policy {policy} --rules {rules} "
        f"--model-dir {model_dir} --out {out}"
    )
    report_path = run_evaluation(
        policy_path=policy,
        rules_path=rules,
        model_dir=model_dir,
        out_path=out,
        version=version,
        command_str=cmd,
    )
    typer.echo(f"Wrote evaluation report to {report_path}")


@worker_app.command("sink")
def worker_sink(
    bootstrap: Annotated[
        str | None,
        typer.Option("--bootstrap", help="Kafka/Redpanda bootstrap servers."),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Offline Parquet output directory."),
    ] = Path("data/offline/scored_events"),
) -> None:
    """Run the scored_events -> Parquet offline sink consumer."""
    import asyncio

    from tollgate.config import Settings
    from tollgate.streaming.sink import run_sink_worker

    cfg_bootstrap = bootstrap or Settings().kafka_bootstrap or "localhost:9092"
    asyncio.run(run_sink_worker(bootstrap_servers=cfg_bootstrap, out_dir=out))


@worker_app.command("merchant")
def worker_merchant(
    bootstrap: Annotated[
        str | None,
        typer.Option("--bootstrap", help="Kafka/Redpanda bootstrap servers."),
    ] = None,
    redis_url: Annotated[
        str | None,
        typer.Option("--redis-url", help="Redis URL."),
    ] = None,
) -> None:
    """Run the event-time merchant feature worker."""
    import asyncio

    from tollgate.config import Settings
    from tollgate.streaming.merchant_worker import run_merchant_worker

    settings = Settings()
    cfg_bootstrap = bootstrap or settings.kafka_bootstrap or "localhost:9092"
    cfg_redis = redis_url or settings.redis_url
    asyncio.run(run_merchant_worker(bootstrap_servers=cfg_bootstrap, redis_url=cfg_redis))


@app.command()
def replay(
    sim: Annotated[
        Path,
        typer.Option("--sim", help="Directory containing simulator transactions.parquet."),
    ] = Path("data/sim"),
    url: Annotated[
        str,
        typer.Option("--url", help="Scoring API base URL."),
    ] = "http://localhost:8000",
    rate: Annotated[
        float,
        typer.Option("--rate", help="Target request arrival rate (RPS)."),
    ] = 200.0,
    duplicates: Annotated[
        float,
        typer.Option("--duplicates", help="Fraction of duplicate retries injected."),
    ] = 0.05,
    out_of_order: Annotated[
        float,
        typer.Option("--out-of-order", help="Fraction of out-of-order swaps injected."),
    ] = 0.01,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Maximum number of base transactions to replay (0 = all)."),
    ] = 2000,
) -> None:
    """Replay simulated transactions into the live Scoring API."""
    import asyncio
    import json
    from dataclasses import asdict

    from tollgate.streaming.replayer import run_replay

    summary = asyncio.run(
        run_replay(
            sim_dir=sim,
            url=url,
            rate=rate,
            duplicates=duplicates,
            out_of_order=out_of_order,
            limit=limit,
        )
    )
    typer.echo(json.dumps(asdict(summary), indent=2))


@worker_app.command("shadow")
def worker_shadow(
    bootstrap: Annotated[
        str | None,
        typer.Option("--bootstrap", help="Kafka/Redpanda bootstrap servers."),
    ] = None,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Model registry directory."),
    ] = Path("artifacts/models"),
    policy: Annotated[
        Path,
        typer.Option("--policy", help="Path to policy YAML config."),
    ] = Path("configs/policy.yaml"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Shadow scored Parquet output directory."),
    ] = Path("data/shadow"),
    metrics_port: Annotated[
        int,
        typer.Option("--metrics-port", help="Prometheus HTTP exporter port."),
    ] = 9102,
) -> None:
    """Run the out-of-process challenger shadow scorer worker."""
    import asyncio

    from tollgate.config import Settings
    from tollgate.streaming.shadow import run_shadow_worker

    settings = Settings()
    cfg_bootstrap = bootstrap or settings.kafka_bootstrap or "localhost:9092"
    asyncio.run(
        run_shadow_worker(
            bootstrap_servers=cfg_bootstrap,
            model_dir=model_dir,
            policy_path=policy,
            out_dir=out,
            metrics_port=metrics_port,
        )
    )


@app.command()
def promote(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Model registry directory."),
    ] = Path("artifacts/models"),
    features: Annotated[
        Path,
        typer.Option("--features", help="Path to offline features.parquet."),
    ] = Path("data/features/features.parquet"),
    sim: Annotated[
        Path,
        typer.Option("--sim", help="Directory containing simulator Parquet files."),
    ] = Path("data/sim"),
    policy: Annotated[
        Path,
        typer.Option("--policy", help="Path to policy YAML config."),
    ] = Path("configs/policy.yaml"),
    rules: Annotated[
        Path,
        typer.Option("--rules", help="Path to rules YAML config."),
    ] = Path("configs/rules.yaml"),
    training: Annotated[
        Path,
        typer.Option("--training", help="Path to training YAML config."),
    ] = Path("configs/training.yaml"),
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Evaluate gates without mutating registry.json."),
    ] = False,
) -> None:
    """Evaluate all 5 promotion gates and promote challenger to champion."""
    from tollgate.training.promotion import PromotionGateError, promote_with_gates

    try:
        report = promote_with_gates(
            model_dir=model_dir,
            features_path=features,
            sim_dir=sim,
            policy_path=policy,
            rules_path=rules,
            training_path=training,
            dry_run=dry_run,
        )
    except PromotionGateError as exc:
        for gate in exc.report.gates:
            status = "PASS" if gate.passed else "FAIL"
            typer.echo(f"[{status}] {gate.name}: {gate.detail} (threshold={gate.threshold})")
        raise typer.Exit(code=1) from exc

    for gate in report.gates:
        typer.echo(f"[PASS] {gate.name}: {gate.detail} (threshold={gate.threshold})")
    if dry_run:
        typer.echo(
            f"Dry run complete: {report.challenger_version} passed all gates "
            f"(champion remains {report.champion_version})."
        )
    else:
        typer.echo(f"Promoted {report.challenger_version} to champion.")


@app.command()
def rollback(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Model registry directory."),
    ] = Path("artifacts/models"),
) -> None:
    """Roll back the active champion to the previous champion version."""
    from tollgate.training.registry import ModelRegistry

    registry = ModelRegistry(model_dir)
    restored = registry.rollback()
    typer.echo(f"Rolled back champion to {restored}")


@baseline_app.command("ulb")
def baseline_ulb(
    data_path: Annotated[
        Path | None,
        typer.Option("--data", help="Path to creditcard.csv (defaults to data/raw/ulb/)."),
    ] = None,
    download_missing: Annotated[
        bool,
        typer.Option("--download/--no-download", help="Download ULB dataset if missing."),
    ] = True,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 42,
    rf_estimators: Annotated[
        int, typer.Option("--rf-estimators", help="Number of trees for Random Forest.")
    ] = 100,
) -> None:
    """Run the ULB Credit Card Fraud baseline comparison."""
    from tollgate.baseline.ulb_baseline import run_ulb_benchmark
    from tollgate.datasets.ulb import load

    df = load(data_path, download_if_missing=download_missing)
    summary, _, info = run_ulb_benchmark(df, seed=seed, rf_estimators=rf_estimators)
    typer.echo(
        f"Temporal split -> train: {int(info['train_rows'])} ({int(info['train_frauds'])} fraud), "
        f"test: {int(info['test_rows'])} ({int(info['test_frauds'])} fraud)"
    )
    typer.echo(
        f"Always-approve -> accuracy: {info['always_approve_accuracy']:.5f}, "
        f"cost: €{info['always_approve_cost_eur']:.2f}"
    )
    typer.echo(summary.to_string(index=False))


@experiment_app.command("feedback-loop")
def experiment_feedback_loop(
    features: Annotated[
        Path,
        typer.Option("--features", help="Path to offline features.parquet."),
    ] = Path("data/features/features.parquet"),
    sim: Annotated[
        Path,
        typer.Option("--sim", help="Directory containing simulator Parquet files."),
    ] = Path("data/sim"),
    policy: Annotated[
        Path,
        typer.Option("--policy", help="Path to policy YAML config."),
    ] = Path("configs/policy.yaml"),
    training: Annotated[
        Path,
        typer.Option("--training", help="Path to training YAML config."),
    ] = Path("configs/training.yaml"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output markdown report path."),
    ] = Path("reports/feedback_loop.md"),
    k: Annotated[
        int,
        typer.Option("--k", help="Daily human analyst review capacity."),
    ] = 50,
) -> None:
    """Run the 4-strategy delayed-feedback and human-review weekly retraining experiment."""
    from tollgate.experiments.feedback_loop import run_feedback_loop_experiment

    cmd = (
        f"uv run tollgate experiment feedback-loop --features {features} "
        f"--sim {sim} --policy {policy} --training {training} --out {out} --k {k}"
    )
    res = run_feedback_loop_experiment(
        features_path=features,
        sim_dir=sim,
        policy_path=policy,
        training_path=training,
        out_path=out,
        review_capacity_per_day=k,
        command_str=cmd,
    )
    typer.echo(f"Wrote feedback-loop report to {res.report_path}")
    typer.echo(res.totals.to_string(index=False))


@experiment_app.command("exploration")
def experiment_exploration(
    features: Annotated[
        Path,
        typer.Option("--features", help="Path to offline features.parquet."),
    ] = Path("data/features/features.parquet"),
    sim: Annotated[
        Path,
        typer.Option("--sim", help="Directory containing simulator Parquet files."),
    ] = Path("data/sim"),
    policy: Annotated[
        Path,
        typer.Option("--policy", help="Path to policy YAML config."),
    ] = Path("configs/policy.yaml"),
    rules: Annotated[
        Path,
        typer.Option("--rules", help="Path to rules YAML config."),
    ] = Path("configs/rules.yaml"),
    training: Annotated[
        Path,
        typer.Option("--training", help="Path to training YAML config."),
    ] = Path("configs/training.yaml"),
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Model registry directory."),
    ] = Path("artifacts/models"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output markdown report path."),
    ] = Path("reports/exploration_ips.md"),
    epsilon: Annotated[
        float,
        typer.Option("--epsilon", help="Exploration probability for declines < max_amount."),
    ] = 0.01,
    max_amount: Annotated[
        float,
        typer.Option("--max-amount", help="Maximum EUR amount eligible for exploration."),
    ] = 50.0,
) -> None:
    """Evaluate 1% capped exploration and IPS counterfactual savings estimates."""
    from tollgate.experiments.exploration import run_exploration_experiment

    cmd = (
        f"uv run tollgate experiment exploration --epsilon {epsilon} "
        f"--max-amount {max_amount} --out {out}"
    )
    res = run_exploration_experiment(
        features_path=features,
        sim_dir=sim,
        policy_path=policy,
        rules_path=rules,
        training_path=training,
        model_dir=model_dir,
        out_path=out,
        epsilon=epsilon,
        max_amount=max_amount,
        command_str=cmd,
    )
    typer.echo(
        f"Explored {res.explored_count}/{res.eligible_count} declines (< EUR {max_amount:.2f}), "
        f"direct cost EUR {res.direct_exploration_cost_eur:.2f}; wrote {res.report_path}"
    )


@monitor_app.command("drift")
def monitor_drift(
    features: Annotated[
        Path,
        typer.Option("--features", help="Path to offline features.parquet."),
    ] = Path("data/features/features.parquet"),
    sim: Annotated[
        Path,
        typer.Option("--sim", help="Directory containing simulator Parquet files."),
    ] = Path("data/sim"),
    policy: Annotated[
        Path,
        typer.Option("--policy", help="Path to policy YAML config."),
    ] = Path("configs/policy.yaml"),
    rules: Annotated[
        Path,
        typer.Option("--rules", help="Path to rules YAML config."),
    ] = Path("configs/rules.yaml"),
    training: Annotated[
        Path,
        typer.Option("--training", help="Path to training YAML config."),
    ] = Path("configs/training.yaml"),
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Model registry directory."),
    ] = Path("artifacts/models"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output markdown report path."),
    ] = Path("reports/drift.md"),
) -> None:
    """Compute feature/score PSI, alert drift, lagged Brier, and time-to-detect."""
    from tollgate.monitoring.drift_report import run_drift_monitoring

    cmd = (
        f"uv run tollgate monitor drift --features {features} --sim {sim} "
        f"--model-dir {model_dir} --out {out}"
    )
    res = run_drift_monitoring(
        features_path=features,
        sim_dir=sim,
        policy_path=policy,
        rules_path=rules,
        training_path=training,
        model_dir=model_dir,
        out_path=out,
        command_str=cmd,
    )
    typer.echo(f"Wrote drift report to {res.report_path}")
    for det in res.detections:
        typer.echo(
            f"  {det.scenario} (onset day {det.onset_day}): "
            f"TTD={det.time_to_detect_days}d via {det.trigger_signal}"
        )


if __name__ == "__main__":
    app()
