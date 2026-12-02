"""Filesystem model registry with champion/challenger pointers and optional MLflow sync."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb

from tollgate.training.calibration import IsotonicCalibrator


class ModelRegistry:
    """Filesystem-backed model registry under `artifacts/models/`."""

    def __init__(self, base_dir: Path = Path("artifacts/models")) -> None:
        self.base_dir = base_dir
        self.registry_path = self.base_dir / "registry.json"

    def _read_index(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"champion": None, "challenger": None, "history": []}
        data: dict[str, Any] = json.loads(self.registry_path.read_text(encoding="utf-8"))
        return data

    def _write_index(self, payload: dict[str, Any]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_state(self) -> dict[str, Any]:
        """Return current champion, challenger, and promotion history."""
        return self._read_index()

    def get_champion_version(self) -> str | None:
        """Return active champion version string, or None."""
        val = self._read_index().get("champion")
        return str(val) if val is not None else None

    def get_challenger_version(self) -> str | None:
        """Return active challenger version string, or None."""
        val = self._read_index().get("challenger")
        return str(val) if val is not None else None

    def version_dir(self, version: str) -> Path:
        """Return directory containing artifacts for `version`."""
        return self.base_dir / version

    def register_bundle(
        self,
        *,
        version: str,
        full_booster: lgb.Booster,
        full_calibrator: IsotonicCalibrator,
        lite_booster: lgb.Booster,
        lite_calibrator: IsotonicCalibrator,
        metadata: dict[str, Any],
        set_as_challenger: bool = True,
    ) -> Path:
        """Save native LightGBM models, JSON calibrators, and metadata; update registry.json."""
        v_dir = self.version_dir(version)
        v_dir.mkdir(parents=True, exist_ok=True)

        full_booster.save_model(str(v_dir / "model.txt"))
        full_calibrator.save(v_dir / "calibrator.json")
        lite_booster.save_model(str(v_dir / "lite_model.txt"))
        lite_calibrator.save(v_dir / "lite_calibrator.json")
        (v_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        index = self._read_index()
        now_iso = datetime.now(tz=UTC).isoformat()
        if index.get("champion") is None:
            index["champion"] = version
            index["history"].append(
                {"action": "register_champion", "version": version, "at": now_iso}
            )
        elif set_as_challenger:
            index["challenger"] = version
            index["history"].append(
                {"action": "register_challenger", "version": version, "at": now_iso}
            )
        else:
            index["history"].append({"action": "register", "version": version, "at": now_iso})
        self._write_index(index)

        self._maybe_log_mlflow(version=version, v_dir=v_dir, metadata=metadata)
        return v_dir

    def promote_challenger(self) -> str:
        """Promote current challenger to champion and record previous champion in history."""
        index = self._read_index()
        challenger = index.get("challenger")
        if challenger is None:
            msg = "No challenger registered to promote."
            raise ValueError(msg)
        prev = index.get("champion")
        index["champion"] = challenger
        index["challenger"] = None
        index["history"].append(
            {
                "action": "promote",
                "version": challenger,
                "previous_champion": prev,
                "at": datetime.now(tz=UTC).isoformat(),
            }
        )
        self._write_index(index)
        return str(challenger)

    def rollback(self) -> str:
        """Restore the previous champion from promotion history."""
        index = self._read_index()
        current = index.get("champion")
        previous: str | None = None
        for event in reversed(index.get("history", [])):
            if event.get("action") == "promote" and event.get("version") == current:
                prev_val = event.get("previous_champion")
                if prev_val:
                    previous = str(prev_val)
                    break
        if previous is None:
            msg = "No previous champion found in promotion history to roll back to."
            raise ValueError(msg)
        index["champion"] = previous
        index["history"].append(
            {
                "action": "rollback",
                "from_version": current,
                "to_version": previous,
                "at": datetime.now(tz=UTC).isoformat(),
            }
        )
        self._write_index(index)
        return previous

    def load_metadata(self, version: str) -> dict[str, Any]:
        """Load metadata JSON for a registered model version."""
        path = self.version_dir(version) / "metadata.json"
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data

    def _maybe_log_mlflow(
        self,
        *,
        version: str,
        v_dir: Path,
        metadata: dict[str, Any],
    ) -> None:
        uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
        if not uri:
            return
        try:
            import mlflow  # type: ignore[import-not-found]
        except ImportError:
            return

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("tollgate")
        with mlflow.start_run(run_name=version):
            mlflow.log_params(
                {
                    "version": version,
                    "seed": metadata.get("seed"),
                    "n_features_full": len(metadata.get("features_full", [])),
                }
            )
            for model_name, m_dict in metadata.get("metrics", {}).items():
                for metric_k, metric_v in m_dict.items():
                    if isinstance(metric_v, (int, float)):
                        mlflow.log_metric(f"{model_name}_{metric_k}", float(metric_v))
            mlflow.log_artifacts(str(v_dir))
