"""Local MLflow experiment tracking wrapper (file:///D:/neuromorphic-representation-learning/mlruns)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict):
            out.update(_flatten_dict(val, prefix=full_key))
        elif isinstance(val, (list, tuple)):
            out[full_key] = json.dumps(val)
        else:
            out[full_key] = val
    return out


class MLflowTracker:
    """Offline-safe local MLflow tracker logging params, metrics, and artifacts."""

    def __init__(
        self,
        tracking_uri: str = "file:///D:/neuromorphic-representation-learning/mlruns",
        experiment_name: str = "neuromorphic-representation-learning",
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        if tracking_uri.startswith("file:"):
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self._active_run: Any = None

    def start_run(self, run_name: str, tags: dict[str, Any] | None = None) -> str:
        self._active_run = mlflow.start_run(run_name=run_name)
        if tags:
            mlflow.set_tags({str(k): str(v) for k, v in tags.items()})
        return str(self._active_run.info.run_id)

    def log_params(self, params: dict[str, Any]) -> None:
        flat = _flatten_dict(params)
        # MLflow param values max 500 chars; truncate safely with marker
        clean: dict[str, str] = {}
        for k, v in flat.items():
            s = str(v)
            clean[k[:250]] = s if len(s) <= 500 else s[:497] + "..."
        if clean:
            mlflow.log_params(clean)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        numeric: dict[str, float] = {}
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                numeric[k] = float(v)
        if numeric:
            mlflow.log_metrics(numeric, step=step)

    def log_artifact(self, path: str | Path) -> None:
        p = Path(path)
        if p.exists():
            mlflow.log_artifact(str(p))

    def end_run(self, status: str = "FINISHED") -> None:
        if self._active_run is not None:
            mlflow.end_run(status=status)
            self._active_run = None
