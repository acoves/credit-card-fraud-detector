"""Simulator configuration helpers."""

from __future__ import annotations

from pathlib import Path

from tollgate.config import SimulatorConfig, config_sha256, load_yaml_config


def load_simulator_config(path: Path) -> tuple[SimulatorConfig, str]:
    """Load simulator YAML config and return (config, sha256_prefix)."""
    return load_yaml_config(path, SimulatorConfig), config_sha256(path)
