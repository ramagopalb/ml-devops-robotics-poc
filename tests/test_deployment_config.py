"""Tests for infra_automation.deployment_config module."""

import pytest
from infra_automation.deployment_config import (
    ContainerSpec, KubernetesManifestGenerator, CICDPipelineGenerator,
    generate_terraform_variables,
)


class TestKubernetesManifestGenerator:
    def test_deployment_manifest(self):
        container = ContainerSpec(
            image="registry.io/detector:v1",
            name="detector",
            port=8080,
        )
        manifest = KubernetesManifestGenerator.deployment(
            name="detector", namespace="ml-prod", container=container, replicas=3,
        )
        assert manifest["kind"] == "Deployment"
        assert manifest["spec"]["replicas"] == 3
        assert manifest["metadata"]["namespace"] == "ml-prod"

    def test_deployment_with_gpu(self):
        container = ContainerSpec(
            image="registry.io/detector:v1",
            name="detector",
            gpu_count=2,
        )
        manifest = KubernetesManifestGenerator.deployment(
            name="detector", namespace="ml-prod", container=container,
        )
        resources = manifest["spec"]["template"]["spec"]["containers"][0]["resources"]
        assert "nvidia.com/gpu" in resources["limits"]

    def test_deployment_with_env_vars(self):
        container = ContainerSpec(
            image="registry.io/det:v1", name="det",
            env_vars={"MODEL_PATH": "/models/v1", "LOG_LEVEL": "INFO"},
        )
        manifest = KubernetesManifestGenerator.deployment(
            name="det", namespace="default", container=container,
        )
        env = manifest["spec"]["template"]["spec"]["containers"][0]["env"]
        assert len(env) == 2
        names = {e["name"] for e in env}
        assert "MODEL_PATH" in names

    def test_service_manifest(self):
        manifest = KubernetesManifestGenerator.service(
            name="detector", namespace="ml-prod", port=80, target_port=8080,
        )
        assert manifest["kind"] == "Service"
        assert manifest["metadata"]["name"] == "detector-svc"
        assert manifest["spec"]["ports"][0]["targetPort"] == 8080


class TestCICDPipelineGenerator:
    def test_github_actions_workflow(self):
        workflow = CICDPipelineGenerator.github_actions_workflow(
            model_name="object-detector",
            deploy_to=["staging", "production"],
        )
        assert "ML Pipeline" in workflow["name"]
        steps = workflow["jobs"]["build-test-deploy"]["steps"]
        step_names = [s["name"] for s in steps]
        assert "Run tests" in step_names
        assert "Deploy to staging" in step_names
        assert "Deploy to production" in step_names

    def test_gitlab_ci_pipeline(self):
        pipeline = CICDPipelineGenerator.gitlab_ci_pipeline(
            model_name="nav-model",
        )
        assert "test" in pipeline["stages"]
        assert pipeline["variables"]["MODEL_NAME"] == "nav-model"


class TestTerraformVariables:
    def test_generate_defaults(self):
        tf = generate_terraform_variables("robotics-ml")
        assert tf["variable"]["project_name"]["default"] == "robotics-ml"
        assert tf["variable"]["region"]["default"] == "eu-west-2"
        assert tf["variable"]["enable_gpu"]["default"] is True

    def test_custom_params(self):
        tf = generate_terraform_variables(
            "test", cloud_provider="gcp", region="us-east1",
            instance_type="n1-standard-8", cluster_size=5,
        )
        assert tf["variable"]["cloud_provider"]["default"] == "gcp"
        assert tf["variable"]["cluster_size"]["default"] == 5
