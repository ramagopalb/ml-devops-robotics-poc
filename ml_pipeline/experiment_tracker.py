"""Experiment tracking for robotics ML model training pipelines.

Tracks metrics, parameters, and artifacts across training runs to ensure
reproducibility and enable comparison of model variants for robotic
perception, navigation, and control tasks.
"""

import json
import hashlib
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class ExperimentRun:
    """Represents a single training run with all tracked metadata."""

    run_id: str
    experiment_name: str
    parameters: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)
    status: str = "created"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ended_at: str | None = None

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Log a metric value, optionally at a specific training step."""
        if key not in self.metrics:
            self.metrics[key] = []
        entry = {"value": value, "timestamp": datetime.now(timezone.utc).isoformat()}
        if step is not None:
            entry["step"] = step
        self.metrics[key].append(entry)

    def log_parameter(self, key: str, value: Any) -> None:
        """Log a hyperparameter or configuration value."""
        self.parameters[key] = value

    def log_artifact(self, artifact_path: str, artifact_type: str = "model") -> None:
        """Register an artifact produced by this run."""
        self.artifacts.append(
            {
                "path": artifact_path,
                "type": artifact_type,
                "logged_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    def get_latest_metric(self, key: str) -> float | None:
        """Return the most recently logged value for a metric."""
        if key in self.metrics and self.metrics[key]:
            return self.metrics[key][-1]["value"]
        return None

    def finish(self, status: str = "completed") -> None:
        """Mark the run as finished."""
        self.status = status
        self.ended_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return asdict(self)


class ExperimentTracker:
    """Manages multiple experiment runs with search and comparison capabilities.

    Designed for robotics ML workflows where models are trained for tasks like
    object detection, SLAM, path planning, and sensor fusion.
    """

    def __init__(self):
        self._runs: dict[str, ExperimentRun] = {}
        self._active_run: ExperimentRun | None = None

    def _generate_run_id(self, experiment_name: str) -> str:
        """Generate a deterministic-ish run ID from name + timestamp."""
        seed = f"{experiment_name}:{datetime.now(timezone.utc).isoformat()}"
        return hashlib.sha256(seed.encode()).hexdigest()[:12]

    def create_run(
        self, experiment_name: str, parameters: dict | None = None, tags: dict | None = None
    ) -> ExperimentRun:
        """Create and register a new experiment run."""
        run_id = self._generate_run_id(experiment_name)
        run = ExperimentRun(
            run_id=run_id,
            experiment_name=experiment_name,
            parameters=parameters or {},
            tags=tags or {},
        )
        self._runs[run_id] = run
        self._active_run = run
        run.status = "running"
        return run

    def get_run(self, run_id: str) -> ExperimentRun | None:
        return self._runs.get(run_id)

    @property
    def active_run(self) -> ExperimentRun | None:
        return self._active_run

    def end_run(self, status: str = "completed") -> None:
        """End the currently active run."""
        if self._active_run:
            self._active_run.finish(status)
            self._active_run = None

    def list_runs(self, experiment_name: str | None = None) -> list[ExperimentRun]:
        """List runs, optionally filtered by experiment name."""
        runs = list(self._runs.values())
        if experiment_name:
            runs = [r for r in runs if r.experiment_name == experiment_name]
        return runs

    def compare_runs(self, run_ids: list[str], metric_key: str) -> list[dict]:
        """Compare the latest value of a metric across multiple runs."""
        results = []
        for rid in run_ids:
            run = self._runs.get(rid)
            if run:
                results.append(
                    {
                        "run_id": rid,
                        "experiment": run.experiment_name,
                        "value": run.get_latest_metric(metric_key),
                        "parameters": run.parameters,
                    }
                )
        return results

    def best_run(self, experiment_name: str, metric_key: str, higher_is_better: bool = True) -> ExperimentRun | None:
        """Find the run with the best value for a given metric."""
        runs = self.list_runs(experiment_name)
        best = None
        best_val = None
        for run in runs:
            val = run.get_latest_metric(metric_key)
            if val is None:
                continue
            if best_val is None or (higher_is_better and val > best_val) or (not higher_is_better and val < best_val):
                best = run
                best_val = val
        return best

    def export_runs(self, experiment_name: str | None = None) -> str:
        """Export runs to JSON string."""
        runs = self.list_runs(experiment_name)
        return json.dumps([r.to_dict() for r in runs], indent=2)
