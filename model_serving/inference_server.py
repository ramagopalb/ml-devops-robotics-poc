"""API-driven model serving for robotics inference workloads.

Provides a Flask-based inference server with health checks, model
versioning, request validation, and A/B testing support for deploying
ML models to robotic fleets.
"""

import time
import json
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field


@dataclass
class ModelEndpoint:
    """Configuration for a served model endpoint."""

    model_name: str
    model_version: str
    model_fn: object  # Callable that performs prediction
    input_schema: dict = field(default_factory=dict)
    traffic_weight: float = 1.0
    is_active: bool = True


@dataclass
class PredictionRequest:
    """Validated prediction request."""

    request_id: str
    model_name: str
    input_data: dict
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class PredictionResponse:
    """Prediction response with metadata."""

    request_id: str
    model_name: str
    model_version: str
    prediction: object
    latency_ms: float
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RequestValidator:
    """Validates incoming prediction requests against model schemas."""

    @staticmethod
    def validate(input_data: dict, schema: dict) -> list[str]:
        """Validate input data against the expected schema.

        Returns a list of error messages (empty if valid).
        Schema format: {"field_name": {"type": "float", "required": True}}
        """
        errors = []
        for field_name, spec in schema.items():
            if spec.get("required", False) and field_name not in input_data:
                errors.append(f"Missing required field: {field_name}")
                continue
            if field_name in input_data:
                expected_type = spec.get("type")
                value = input_data[field_name]
                type_map = {
                    "float": (int, float),
                    "int": (int,),
                    "str": (str,),
                    "list": (list,),
                    "dict": (dict,),
                    "bool": (bool,),
                }
                if expected_type in type_map and not isinstance(
                    value, type_map[expected_type]
                ):
                    errors.append(
                        f"Field '{field_name}' expected type {expected_type}, "
                        f"got {type(value).__name__}"
                    )
                # Range validation
                if "min" in spec and isinstance(value, (int, float)):
                    if value < spec["min"]:
                        errors.append(
                            f"Field '{field_name}' value {value} below minimum {spec['min']}"
                        )
                if "max" in spec and isinstance(value, (int, float)):
                    if value > spec["max"]:
                        errors.append(
                            f"Field '{field_name}' value {value} above maximum {spec['max']}"
                        )
        return errors


class InferenceServer:
    """Manages model endpoints and routes prediction requests.

    Supports A/B testing via traffic-weighted routing between model
    versions, enabling safe rollout of updated perception or navigation
    models across a robotic fleet.
    """

    def __init__(self):
        self._endpoints: dict[str, list[ModelEndpoint]] = {}
        self._request_log: list[dict] = []
        self._health_status = {"status": "healthy", "models_loaded": 0}

    def register_endpoint(self, endpoint: ModelEndpoint) -> None:
        """Register a model endpoint for serving."""
        if endpoint.model_name not in self._endpoints:
            self._endpoints[endpoint.model_name] = []
        self._endpoints[endpoint.model_name].append(endpoint)
        self._health_status["models_loaded"] = sum(
            len(eps) for eps in self._endpoints.values()
        )

    def predict(self, model_name: str, input_data: dict) -> PredictionResponse:
        """Run prediction using the selected model endpoint.

        If multiple versions are registered with traffic weights, selects
        one according to the weight distribution (A/B testing).
        """
        endpoints = self._endpoints.get(model_name, [])
        active = [e for e in endpoints if e.is_active]
        if not active:
            raise ValueError(f"No active endpoints for model: {model_name}")

        endpoint = self._select_endpoint(active)

        # Validate input
        if endpoint.input_schema:
            errors = RequestValidator.validate(input_data, endpoint.input_schema)
            if errors:
                raise ValueError(f"Validation errors: {'; '.join(errors)}")

        request_id = str(uuid.uuid4())[:8]
        start = time.monotonic()
        prediction = endpoint.model_fn(input_data)
        latency_ms = (time.monotonic() - start) * 1000

        response = PredictionResponse(
            request_id=request_id,
            model_name=model_name,
            model_version=endpoint.model_version,
            prediction=prediction,
            latency_ms=latency_ms,
        )

        self._request_log.append(
            {
                "request_id": request_id,
                "model_name": model_name,
                "model_version": endpoint.model_version,
                "latency_ms": latency_ms,
                "timestamp": response.timestamp,
            }
        )

        return response

    def _select_endpoint(self, endpoints: list[ModelEndpoint]) -> ModelEndpoint:
        """Select an endpoint based on traffic weights."""
        if len(endpoints) == 1:
            return endpoints[0]

        import random

        total = sum(e.traffic_weight for e in endpoints)
        r = random.uniform(0, total)
        cumulative = 0.0
        for ep in endpoints:
            cumulative += ep.traffic_weight
            if r <= cumulative:
                return ep
        return endpoints[-1]

    def health_check(self) -> dict:
        """Return server health status."""
        return {
            **self._health_status,
            "endpoints": {
                name: len(eps) for name, eps in self._endpoints.items()
            },
        }

    def get_metrics(self) -> dict:
        """Return serving metrics summary."""
        if not self._request_log:
            return {"total_requests": 0}

        latencies = [r["latency_ms"] for r in self._request_log]
        return {
            "total_requests": len(self._request_log),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "max_latency_ms": max(latencies),
            "min_latency_ms": min(latencies),
            "models_served": list(
                set(r["model_name"] for r in self._request_log)
            ),
        }

    def deactivate_endpoint(self, model_name: str, model_version: str) -> bool:
        """Deactivate a specific model version endpoint."""
        endpoints = self._endpoints.get(model_name, [])
        for ep in endpoints:
            if ep.model_version == model_version:
                ep.is_active = False
                return True
        return False
