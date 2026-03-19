"""Model registry for versioned storage and lifecycle management.

Manages model versions through stages (staging, production, archived)
with metadata tracking for robotics deployment scenarios where model
provenance and rollback capability are critical.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ModelStage(Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelVersion:
    """A specific version of a registered model."""

    version: int
    model_path: str
    stage: ModelStage = ModelStage.DEVELOPMENT
    metrics: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    description: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    promoted_at: str | None = None

    def promote(self, new_stage: ModelStage) -> None:
        """Promote this version to a new lifecycle stage."""
        allowed = {
            ModelStage.DEVELOPMENT: [ModelStage.STAGING, ModelStage.ARCHIVED],
            ModelStage.STAGING: [ModelStage.PRODUCTION, ModelStage.ARCHIVED],
            ModelStage.PRODUCTION: [ModelStage.ARCHIVED],
            ModelStage.ARCHIVED: [],
        }
        if new_stage not in allowed.get(self.stage, []):
            raise ValueError(
                f"Cannot promote from {self.stage.value} to {new_stage.value}"
            )
        self.stage = new_stage
        self.promoted_at = datetime.now(timezone.utc).isoformat()

    def meets_threshold(self, metric_name: str, threshold: float) -> bool:
        """Check if this version meets a minimum metric threshold."""
        return self.metrics.get(metric_name, 0.0) >= threshold


class ModelRegistry:
    """Central registry for managing ML model versions.

    Supports robotics use cases with multiple model types:
    - Perception models (object detection, depth estimation)
    - Navigation models (path planning, obstacle avoidance)
    - Control models (motor control, grasping)
    """

    def __init__(self):
        self._models: dict[str, list[ModelVersion]] = {}

    def register_model(
        self,
        model_name: str,
        model_path: str,
        metrics: dict | None = None,
        parameters: dict | None = None,
        description: str = "",
    ) -> ModelVersion:
        """Register a new model version."""
        if model_name not in self._models:
            self._models[model_name] = []

        version_num = len(self._models[model_name]) + 1
        mv = ModelVersion(
            version=version_num,
            model_path=model_path,
            metrics=metrics or {},
            parameters=parameters or {},
            description=description,
        )
        self._models[model_name].append(mv)
        return mv

    def get_model(self, model_name: str, version: int | None = None) -> ModelVersion | None:
        """Get a specific version, or the latest if version is None."""
        versions = self._models.get(model_name, [])
        if not versions:
            return None
        if version is None:
            return versions[-1]
        for v in versions:
            if v.version == version:
                return v
        return None

    def get_production_model(self, model_name: str) -> ModelVersion | None:
        """Get the current production version of a model."""
        versions = self._models.get(model_name, [])
        for v in reversed(versions):
            if v.stage == ModelStage.PRODUCTION:
                return v
        return None

    def promote_model(self, model_name: str, version: int, new_stage: ModelStage) -> ModelVersion:
        """Promote a model version to a new stage."""
        mv = self.get_model(model_name, version)
        if mv is None:
            raise ValueError(f"Model {model_name} version {version} not found")

        # If promoting to production, archive the current production model
        if new_stage == ModelStage.PRODUCTION:
            current_prod = self.get_production_model(model_name)
            if current_prod and current_prod.version != version:
                current_prod.promote(ModelStage.ARCHIVED)

        mv.promote(new_stage)
        return mv

    def list_models(self) -> list[str]:
        """List all registered model names."""
        return list(self._models.keys())

    def list_versions(
        self, model_name: str, stage: ModelStage | None = None
    ) -> list[ModelVersion]:
        """List versions of a model, optionally filtered by stage."""
        versions = self._models.get(model_name, [])
        if stage:
            versions = [v for v in versions if v.stage == stage]
        return versions

    def auto_promote(
        self, model_name: str, version: int, metric_thresholds: dict[str, float]
    ) -> bool:
        """Automatically promote a model if it meets all metric thresholds.

        Used in CI/CD pipelines to gate deployment based on performance criteria
        like minimum accuracy, maximum latency, etc.
        """
        mv = self.get_model(model_name, version)
        if mv is None:
            return False

        for metric_name, threshold in metric_thresholds.items():
            if not mv.meets_threshold(metric_name, threshold):
                return False

        # Promote through stages
        if mv.stage == ModelStage.DEVELOPMENT:
            mv.promote(ModelStage.STAGING)
        if mv.stage == ModelStage.STAGING:
            current_prod = self.get_production_model(model_name)
            if current_prod:
                current_prod.promote(ModelStage.ARCHIVED)
            mv.promote(ModelStage.PRODUCTION)
        return True
