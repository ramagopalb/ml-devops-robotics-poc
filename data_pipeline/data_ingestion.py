"""Data ingestion and preprocessing for robotics sensor data.

Handles ingestion of multi-modal sensor data (LiDAR, camera, IMU),
applies configurable preprocessing transforms, and manages a
feature store for downstream ML training and inference.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable


class DataFormat(Enum):
    JSON = "json"
    CSV = "csv"
    PARQUET = "parquet"
    NUMPY = "numpy"
    IMAGE = "image"


class SensorType(Enum):
    LIDAR = "lidar"
    CAMERA = "camera"
    IMU = "imu"
    GPS = "gps"
    DEPTH = "depth"
    FORCE_TORQUE = "force_torque"


@dataclass
class DataRecord:
    """A single data record from a sensor source."""

    record_id: str
    sensor_type: SensorType
    data: dict
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Generate a content-based fingerprint for deduplication."""
        content = json.dumps(self.data, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class DataValidator:
    """Validates incoming data records against expected schemas and constraints."""

    def __init__(self):
        self._schemas: dict[str, dict] = {}

    def register_schema(
        self, sensor_type: SensorType, schema: dict
    ) -> None:
        """Register an expected schema for a sensor type.

        Schema format: {"field_name": {"type": "float", "required": True, "min": 0, "max": 100}}
        """
        self._schemas[sensor_type.value] = schema

    def validate(self, record: DataRecord) -> list[str]:
        """Validate a record against its sensor schema. Returns error list."""
        schema = self._schemas.get(record.sensor_type.value)
        if not schema:
            return []  # No schema = no validation

        errors = []
        for field_name, spec in schema.items():
            if spec.get("required", False) and field_name not in record.data:
                errors.append(f"Missing required field: {field_name}")
                continue
            if field_name in record.data:
                value = record.data[field_name]
                if "min" in spec and isinstance(value, (int, float)):
                    if value < spec["min"]:
                        errors.append(
                            f"{field_name}: value {value} below min {spec['min']}"
                        )
                if "max" in spec and isinstance(value, (int, float)):
                    if value > spec["max"]:
                        errors.append(
                            f"{field_name}: value {value} above max {spec['max']}"
                        )
        return errors


class PreprocessingPipeline:
    """Configurable pipeline of data transforms applied to sensor data.

    Transforms are applied in sequence, each receiving the output of
    the previous step. Supports common robotics preprocessing steps
    like normalisation, outlier removal, and coordinate transforms.
    """

    def __init__(self):
        self._steps: list[tuple[str, Callable]] = []

    def add_step(self, name: str, transform_fn: Callable[[dict], dict]) -> None:
        """Add a named preprocessing step."""
        self._steps.append((name, transform_fn))

    def process(self, data: dict) -> dict:
        """Apply all preprocessing steps in sequence."""
        result = dict(data)
        for name, fn in self._steps:
            result = fn(result)
        return result

    @property
    def steps(self) -> list[str]:
        return [name for name, _ in self._steps]

    def remove_step(self, name: str) -> bool:
        """Remove a preprocessing step by name."""
        original_len = len(self._steps)
        self._steps = [(n, fn) for n, fn in self._steps if n != name]
        return len(self._steps) < original_len


class FeatureStore:
    """In-memory feature store for serving precomputed features.

    Organises features by entity (e.g., robot_id) and feature group
    (e.g., sensor_aggregates, navigation_features). Supports point-in-time
    lookups for training data generation.
    """

    def __init__(self):
        self._features: dict[str, dict[str, dict]] = {}  # entity -> group -> features
        self._metadata: dict[str, dict] = {}

    def register_feature_group(
        self, group_name: str, feature_names: list[str], description: str = ""
    ) -> None:
        """Register a feature group with its expected features."""
        self._metadata[group_name] = {
            "feature_names": feature_names,
            "description": description,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def ingest(
        self, entity_id: str, group_name: str, features: dict
    ) -> None:
        """Ingest features for an entity into a feature group."""
        if entity_id not in self._features:
            self._features[entity_id] = {}
        if group_name not in self._features[entity_id]:
            self._features[entity_id][group_name] = {}
        self._features[entity_id][group_name].update(features)

    def get_features(
        self, entity_id: str, group_name: str
    ) -> dict | None:
        """Retrieve features for an entity from a feature group."""
        return self._features.get(entity_id, {}).get(group_name)

    def get_all_features(self, entity_id: str) -> dict:
        """Retrieve all feature groups for an entity."""
        return self._features.get(entity_id, {})

    def list_entities(self, group_name: str | None = None) -> list[str]:
        """List all entity IDs, optionally filtered by feature group."""
        if group_name:
            return [
                eid
                for eid, groups in self._features.items()
                if group_name in groups
            ]
        return list(self._features.keys())

    def list_feature_groups(self) -> list[str]:
        """List all registered feature group names."""
        return list(self._metadata.keys())

    def feature_group_info(self, group_name: str) -> dict | None:
        """Get metadata about a feature group."""
        return self._metadata.get(group_name)
