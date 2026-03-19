"""Tests for model_serving.inference_server module."""

import pytest
from model_serving.inference_server import (
    InferenceServer, ModelEndpoint, RequestValidator, PredictionResponse,
)


class TestRequestValidator:
    def test_valid_input(self):
        schema = {"x": {"type": "float", "required": True}}
        errors = RequestValidator.validate({"x": 1.5}, schema)
        assert errors == []

    def test_missing_required_field(self):
        schema = {"x": {"type": "float", "required": True}}
        errors = RequestValidator.validate({}, schema)
        assert len(errors) == 1
        assert "Missing required" in errors[0]

    def test_wrong_type(self):
        schema = {"x": {"type": "float", "required": True}}
        errors = RequestValidator.validate({"x": "not_a_float"}, schema)
        assert len(errors) == 1
        assert "expected type" in errors[0]

    def test_range_validation(self):
        schema = {"x": {"type": "float", "required": True, "min": 0, "max": 1}}
        errors = RequestValidator.validate({"x": 5.0}, schema)
        assert any("above maximum" in e for e in errors)
        errors = RequestValidator.validate({"x": -1.0}, schema)
        assert any("below minimum" in e for e in errors)


class TestInferenceServer:
    def _dummy_model(self, input_data):
        return {"class": "obstacle", "confidence": 0.95}

    def test_register_and_predict(self):
        server = InferenceServer()
        ep = ModelEndpoint(
            model_name="detector", model_version="v1",
            model_fn=self._dummy_model,
        )
        server.register_endpoint(ep)
        response = server.predict("detector", {"image": [0.1, 0.2]})
        assert isinstance(response, PredictionResponse)
        assert response.prediction["class"] == "obstacle"
        assert response.latency_ms >= 0

    def test_predict_no_endpoint(self):
        server = InferenceServer()
        with pytest.raises(ValueError, match="No active endpoints"):
            server.predict("nonexistent", {})

    def test_health_check(self):
        server = InferenceServer()
        health = server.health_check()
        assert health["status"] == "healthy"
        assert health["models_loaded"] == 0

        ep = ModelEndpoint(
            model_name="det", model_version="v1", model_fn=self._dummy_model
        )
        server.register_endpoint(ep)
        health = server.health_check()
        assert health["models_loaded"] == 1

    def test_get_metrics_empty(self):
        server = InferenceServer()
        metrics = server.get_metrics()
        assert metrics["total_requests"] == 0

    def test_get_metrics_after_predictions(self):
        server = InferenceServer()
        ep = ModelEndpoint(
            model_name="det", model_version="v1", model_fn=self._dummy_model
        )
        server.register_endpoint(ep)
        server.predict("det", {"x": 1})
        server.predict("det", {"x": 2})
        metrics = server.get_metrics()
        assert metrics["total_requests"] == 2
        assert "avg_latency_ms" in metrics

    def test_deactivate_endpoint(self):
        server = InferenceServer()
        ep = ModelEndpoint(
            model_name="det", model_version="v1", model_fn=self._dummy_model
        )
        server.register_endpoint(ep)
        assert server.deactivate_endpoint("det", "v1") is True
        with pytest.raises(ValueError, match="No active endpoints"):
            server.predict("det", {})

    def test_validation_errors_on_predict(self):
        server = InferenceServer()
        ep = ModelEndpoint(
            model_name="det", model_version="v1", model_fn=self._dummy_model,
            input_schema={"x": {"type": "float", "required": True}},
        )
        server.register_endpoint(ep)
        with pytest.raises(ValueError, match="Validation errors"):
            server.predict("det", {"x": "not_float"})
