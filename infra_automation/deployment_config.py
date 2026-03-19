"""Infrastructure deployment configuration generators.

Generates Kubernetes manifests, Terraform variable files, and CI/CD
pipeline definitions for deploying ML services to cloud and on-prem
environments used in robotics fleet management.
"""

import json
import yaml
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ContainerSpec:
    """Specification for a container in a deployment."""

    image: str
    name: str
    port: int = 8080
    cpu_request: str = "500m"
    cpu_limit: str = "2000m"
    memory_request: str = "512Mi"
    memory_limit: str = "2Gi"
    gpu_count: int = 0
    env_vars: dict = field(default_factory=dict)
    health_check_path: str = "/health"
    readiness_path: str = "/ready"


class KubernetesManifestGenerator:
    """Generates Kubernetes deployment, service, and HPA manifests.

    Supports GPU-accelerated deployments for ML inference workloads
    and includes configurations for model serving sidecars.
    """

    @staticmethod
    def deployment(
        name: str,
        namespace: str,
        container: ContainerSpec,
        replicas: int = 2,
        labels: dict | None = None,
    ) -> dict:
        """Generate a Kubernetes Deployment manifest."""
        labels = labels or {"app": name}

        container_spec = {
            "name": container.name,
            "image": container.image,
            "ports": [{"containerPort": container.port}],
            "resources": {
                "requests": {
                    "cpu": container.cpu_request,
                    "memory": container.memory_request,
                },
                "limits": {
                    "cpu": container.cpu_limit,
                    "memory": container.memory_limit,
                },
            },
            "livenessProbe": {
                "httpGet": {
                    "path": container.health_check_path,
                    "port": container.port,
                },
                "initialDelaySeconds": 30,
                "periodSeconds": 10,
            },
            "readinessProbe": {
                "httpGet": {
                    "path": container.readiness_path,
                    "port": container.port,
                },
                "initialDelaySeconds": 10,
                "periodSeconds": 5,
            },
        }

        if container.env_vars:
            container_spec["env"] = [
                {"name": k, "value": str(v)}
                for k, v in container.env_vars.items()
            ]

        if container.gpu_count > 0:
            container_spec["resources"]["limits"]["nvidia.com/gpu"] = str(
                container.gpu_count
            )

        return {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": name, "namespace": namespace},
            "spec": {
                "replicas": replicas,
                "selector": {"matchLabels": labels},
                "template": {
                    "metadata": {"labels": labels},
                    "spec": {"containers": [container_spec]},
                },
            },
        }

    @staticmethod
    def service(
        name: str,
        namespace: str,
        port: int = 80,
        target_port: int = 8080,
        service_type: str = "ClusterIP",
        labels: dict | None = None,
    ) -> dict:
        """Generate a Kubernetes Service manifest."""
        labels = labels or {"app": name}
        return {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": f"{name}-svc", "namespace": namespace},
            "spec": {
                "type": service_type,
                "selector": labels,
                "ports": [
                    {
                        "port": port,
                        "targetPort": target_port,
                        "protocol": "TCP",
                    }
                ],
            },
        }


class CICDPipelineGenerator:
    """Generates CI/CD pipeline definitions for ML model deployment.

    Supports GitHub Actions and GitLab CI formats with stages for
    testing, building, model validation, and deployment.
    """

    @staticmethod
    def github_actions_workflow(
        model_name: str,
        python_version: str = "3.11",
        docker_registry: str = "ghcr.io",
        run_tests: bool = True,
        run_model_validation: bool = True,
        deploy_to: list[str] | None = None,
    ) -> dict:
        """Generate a GitHub Actions workflow for ML model CI/CD."""
        deploy_to = deploy_to or ["staging"]

        steps = [
            {"name": "Checkout code", "uses": "actions/checkout@v4"},
            {
                "name": "Set up Python",
                "uses": "actions/setup-python@v5",
                "with": {"python-version": python_version},
            },
            {
                "name": "Install dependencies",
                "run": "pip install -r requirements.txt",
            },
        ]

        if run_tests:
            steps.append(
                {"name": "Run tests", "run": "pytest tests/ -v --tb=short"}
            )

        if run_model_validation:
            steps.append(
                {
                    "name": "Validate model performance",
                    "run": f"python -m ml_pipeline.validate_model --model {model_name}",
                }
            )

        steps.extend(
            [
                {
                    "name": "Build Docker image",
                    "run": (
                        f"docker build -t {docker_registry}/{model_name}:"
                        "${{ github.sha }} ."
                    ),
                },
                {
                    "name": "Push Docker image",
                    "run": (
                        f"docker push {docker_registry}/{model_name}:"
                        "${{ github.sha }}"
                    ),
                },
            ]
        )

        for env in deploy_to:
            steps.append(
                {
                    "name": f"Deploy to {env}",
                    "run": (
                        f"kubectl set image deployment/{model_name} "
                        f"{model_name}={docker_registry}/{model_name}:"
                        f"${{{{ github.sha }}}} --namespace={env}"
                    ),
                }
            )

        return {
            "name": f"ML Pipeline - {model_name}",
            "on": {
                "push": {"branches": ["main"]},
                "pull_request": {"branches": ["main"]},
            },
            "jobs": {
                "build-test-deploy": {
                    "runs-on": "ubuntu-latest",
                    "steps": steps,
                }
            },
        }

    @staticmethod
    def gitlab_ci_pipeline(
        model_name: str,
        stages: list[str] | None = None,
    ) -> dict:
        """Generate a GitLab CI pipeline configuration."""
        stages = stages or ["test", "build", "validate", "deploy"]
        return {
            "stages": stages,
            "variables": {
                "MODEL_NAME": model_name,
                "DOCKER_REGISTRY": "${CI_REGISTRY}",
            },
            "test": {
                "stage": "test",
                "image": "python:3.11",
                "script": [
                    "pip install -r requirements.txt",
                    "pytest tests/ -v",
                ],
            },
            "build": {
                "stage": "build",
                "image": "docker:latest",
                "services": ["docker:dind"],
                "script": [
                    "docker build -t $DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA .",
                    "docker push $DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA",
                ],
            },
            "deploy_staging": {
                "stage": "deploy",
                "script": [
                    f"kubectl set image deployment/{model_name} "
                    f"{model_name}=$DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA "
                    "--namespace=staging",
                ],
                "environment": {"name": "staging"},
                "only": ["main"],
            },
        }


def generate_terraform_variables(
    project_name: str,
    cloud_provider: str = "aws",
    region: str = "eu-west-2",
    instance_type: str = "g4dn.xlarge",
    cluster_size: int = 3,
) -> dict:
    """Generate Terraform variable definitions for ML infrastructure."""
    return {
        "variable": {
            "project_name": {
                "description": "Name of the ML project",
                "type": "string",
                "default": project_name,
            },
            "cloud_provider": {
                "description": "Cloud provider",
                "type": "string",
                "default": cloud_provider,
            },
            "region": {
                "description": "Deployment region",
                "type": "string",
                "default": region,
            },
            "instance_type": {
                "description": "Instance type for ML workers",
                "type": "string",
                "default": instance_type,
            },
            "cluster_size": {
                "description": "Number of nodes in the ML cluster",
                "type": "number",
                "default": cluster_size,
            },
            "enable_gpu": {
                "description": "Enable GPU nodes",
                "type": "bool",
                "default": True,
            },
        }
    }
