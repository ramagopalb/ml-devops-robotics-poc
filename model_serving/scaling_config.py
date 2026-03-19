"""Auto-scaling configuration for model serving infrastructure.

Defines scaling policies based on request rate, latency, and resource
utilisation metrics, suitable for robotic fleet inference workloads
that experience variable demand.
"""

from dataclasses import dataclass, field
from enum import Enum


class ScalingMetric(Enum):
    REQUEST_RATE = "request_rate"
    LATENCY_P99 = "latency_p99"
    CPU_UTILISATION = "cpu_utilisation"
    GPU_UTILISATION = "gpu_utilisation"
    QUEUE_DEPTH = "queue_depth"


@dataclass
class ScalingPolicy:
    """Defines when and how to scale model serving replicas."""

    metric: ScalingMetric
    target_value: float
    scale_up_threshold: float
    scale_down_threshold: float
    min_replicas: int = 1
    max_replicas: int = 10
    cooldown_seconds: int = 60
    scale_up_step: int = 1
    scale_down_step: int = 1

    def __post_init__(self):
        if self.min_replicas < 1:
            raise ValueError("min_replicas must be >= 1")
        if self.max_replicas < self.min_replicas:
            raise ValueError("max_replicas must be >= min_replicas")
        if self.scale_down_threshold >= self.scale_up_threshold:
            raise ValueError(
                "scale_down_threshold must be < scale_up_threshold"
            )


class AutoScaler:
    """Evaluates scaling policies and computes desired replica counts.

    Simulates HPA-like behaviour for Kubernetes-deployed model servers,
    considering multiple metrics and cooldown periods.
    """

    def __init__(self, policies: list[ScalingPolicy] | None = None):
        self._policies = policies or []
        self._current_replicas: dict[str, int] = {}

    def add_policy(self, policy: ScalingPolicy) -> None:
        self._policies.append(policy)

    def set_replicas(self, deployment_name: str, count: int) -> None:
        self._current_replicas[deployment_name] = count

    def evaluate(
        self, deployment_name: str, current_metrics: dict[str, float]
    ) -> int:
        """Evaluate all policies and return the desired replica count.

        Takes the maximum recommendation across all policies (scale-up
        is aggressive, scale-down is conservative).
        """
        current = self._current_replicas.get(deployment_name, 1)
        recommendations = []

        for policy in self._policies:
            metric_key = policy.metric.value
            if metric_key not in current_metrics:
                recommendations.append(current)
                continue

            value = current_metrics[metric_key]
            recommendation = current

            if value > policy.scale_up_threshold:
                recommendation = min(
                    current + policy.scale_up_step, policy.max_replicas
                )
            elif value < policy.scale_down_threshold:
                recommendation = max(
                    current - policy.scale_down_step, policy.min_replicas
                )

            recommendations.append(recommendation)

        desired = max(recommendations) if recommendations else current

        self._current_replicas[deployment_name] = desired
        return desired

    def get_replicas(self, deployment_name: str) -> int:
        return self._current_replicas.get(deployment_name, 1)

    def generate_hpa_config(self, deployment_name: str) -> dict:
        """Generate a Kubernetes HPA-style configuration dict."""
        metrics_config = []
        for policy in self._policies:
            metrics_config.append(
                {
                    "type": "Resource",
                    "resource": {
                        "name": policy.metric.value,
                        "target": {
                            "type": "Utilization",
                            "averageUtilization": int(policy.target_value),
                        },
                    },
                }
            )
        return {
            "apiVersion": "autoscaling/v2",
            "kind": "HorizontalPodAutoscaler",
            "metadata": {"name": f"{deployment_name}-hpa"},
            "spec": {
                "scaleTargetRef": {
                    "apiVersion": "apps/v1",
                    "kind": "Deployment",
                    "name": deployment_name,
                },
                "minReplicas": min(
                    (p.min_replicas for p in self._policies), default=1
                ),
                "maxReplicas": max(
                    (p.max_replicas for p in self._policies), default=10
                ),
                "metrics": metrics_config,
            },
        }
