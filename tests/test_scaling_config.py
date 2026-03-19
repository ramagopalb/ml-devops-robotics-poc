"""Tests for model_serving.scaling_config module."""

import pytest
from model_serving.scaling_config import AutoScaler, ScalingPolicy, ScalingMetric


class TestScalingPolicy:
    def test_valid_policy(self):
        policy = ScalingPolicy(
            metric=ScalingMetric.CPU_UTILISATION,
            target_value=70,
            scale_up_threshold=80,
            scale_down_threshold=30,
        )
        assert policy.min_replicas == 1
        assert policy.max_replicas == 10

    def test_invalid_min_replicas(self):
        with pytest.raises(ValueError, match="min_replicas"):
            ScalingPolicy(
                metric=ScalingMetric.CPU_UTILISATION,
                target_value=70, scale_up_threshold=80,
                scale_down_threshold=30, min_replicas=0,
            )

    def test_invalid_max_less_than_min(self):
        with pytest.raises(ValueError, match="max_replicas"):
            ScalingPolicy(
                metric=ScalingMetric.CPU_UTILISATION,
                target_value=70, scale_up_threshold=80,
                scale_down_threshold=30, min_replicas=5, max_replicas=3,
            )

    def test_invalid_threshold_order(self):
        with pytest.raises(ValueError, match="scale_down_threshold"):
            ScalingPolicy(
                metric=ScalingMetric.CPU_UTILISATION,
                target_value=70, scale_up_threshold=50,
                scale_down_threshold=80,
            )


class TestAutoScaler:
    def _make_policy(self, **kwargs):
        defaults = {
            "metric": ScalingMetric.CPU_UTILISATION,
            "target_value": 70,
            "scale_up_threshold": 80,
            "scale_down_threshold": 30,
            "min_replicas": 1,
            "max_replicas": 10,
        }
        defaults.update(kwargs)
        return ScalingPolicy(**defaults)

    def test_scale_up(self):
        scaler = AutoScaler([self._make_policy()])
        scaler.set_replicas("model-server", 3)
        desired = scaler.evaluate("model-server", {"cpu_utilisation": 90})
        assert desired == 4

    def test_scale_down(self):
        scaler = AutoScaler([self._make_policy()])
        scaler.set_replicas("model-server", 5)
        desired = scaler.evaluate("model-server", {"cpu_utilisation": 20})
        assert desired == 4

    def test_respects_max_replicas(self):
        scaler = AutoScaler([self._make_policy(max_replicas=3)])
        scaler.set_replicas("model-server", 3)
        desired = scaler.evaluate("model-server", {"cpu_utilisation": 95})
        assert desired == 3

    def test_respects_min_replicas(self):
        scaler = AutoScaler([self._make_policy(min_replicas=2)])
        scaler.set_replicas("model-server", 2)
        desired = scaler.evaluate("model-server", {"cpu_utilisation": 10})
        assert desired == 2

    def test_generate_hpa_config(self):
        scaler = AutoScaler([self._make_policy()])
        config = scaler.generate_hpa_config("inference-server")
        assert config["kind"] == "HorizontalPodAutoscaler"
        assert config["spec"]["scaleTargetRef"]["name"] == "inference-server"
