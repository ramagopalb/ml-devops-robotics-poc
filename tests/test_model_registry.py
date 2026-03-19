"""Tests for ml_pipeline.model_registry module."""

import pytest
from ml_pipeline.model_registry import ModelRegistry, ModelStage, ModelVersion


class TestModelVersion:
    def test_create_version(self):
        mv = ModelVersion(version=1, model_path="/models/v1.onnx")
        assert mv.stage == ModelStage.DEVELOPMENT
        assert mv.version == 1

    def test_promote_valid(self):
        mv = ModelVersion(version=1, model_path="/m/v1")
        mv.promote(ModelStage.STAGING)
        assert mv.stage == ModelStage.STAGING
        assert mv.promoted_at is not None

    def test_promote_invalid(self):
        mv = ModelVersion(version=1, model_path="/m/v1")
        mv.stage = ModelStage.ARCHIVED
        with pytest.raises(ValueError, match="Cannot promote"):
            mv.promote(ModelStage.PRODUCTION)

    def test_meets_threshold(self):
        mv = ModelVersion(version=1, model_path="/m/v1", metrics={"accuracy": 0.95})
        assert mv.meets_threshold("accuracy", 0.9) is True
        assert mv.meets_threshold("accuracy", 0.99) is False
        assert mv.meets_threshold("missing", 0.5) is False


class TestModelRegistry:
    def test_register_model(self):
        reg = ModelRegistry()
        mv = reg.register_model("detector", "/m/v1", metrics={"acc": 0.9})
        assert mv.version == 1
        assert mv.metrics["acc"] == 0.9

    def test_register_multiple_versions(self):
        reg = ModelRegistry()
        reg.register_model("detector", "/m/v1")
        reg.register_model("detector", "/m/v2")
        assert len(reg.list_versions("detector")) == 2

    def test_get_latest_model(self):
        reg = ModelRegistry()
        reg.register_model("detector", "/m/v1")
        reg.register_model("detector", "/m/v2")
        latest = reg.get_model("detector")
        assert latest.version == 2

    def test_get_specific_version(self):
        reg = ModelRegistry()
        reg.register_model("detector", "/m/v1")
        reg.register_model("detector", "/m/v2")
        v1 = reg.get_model("detector", version=1)
        assert v1.model_path == "/m/v1"

    def test_promote_to_production(self):
        reg = ModelRegistry()
        reg.register_model("detector", "/m/v1")
        reg.promote_model("detector", 1, ModelStage.STAGING)
        reg.promote_model("detector", 1, ModelStage.PRODUCTION)
        prod = reg.get_production_model("detector")
        assert prod.version == 1

    def test_promote_archives_old_production(self):
        reg = ModelRegistry()
        reg.register_model("detector", "/m/v1")
        reg.promote_model("detector", 1, ModelStage.STAGING)
        reg.promote_model("detector", 1, ModelStage.PRODUCTION)

        mv2 = reg.register_model("detector", "/m/v2")
        mv2.promote(ModelStage.STAGING)
        reg.promote_model("detector", 2, ModelStage.PRODUCTION)

        v1 = reg.get_model("detector", 1)
        assert v1.stage == ModelStage.ARCHIVED
        assert reg.get_production_model("detector").version == 2

    def test_list_models(self):
        reg = ModelRegistry()
        reg.register_model("detector", "/m/v1")
        reg.register_model("planner", "/m/p1")
        assert set(reg.list_models()) == {"detector", "planner"}

    def test_auto_promote_success(self):
        reg = ModelRegistry()
        reg.register_model("det", "/m/v1", metrics={"acc": 0.95, "latency": 10})
        result = reg.auto_promote("det", 1, {"acc": 0.9, "latency": 5})
        assert result is True
        assert reg.get_model("det", 1).stage == ModelStage.PRODUCTION

    def test_auto_promote_failure(self):
        reg = ModelRegistry()
        reg.register_model("det", "/m/v1", metrics={"acc": 0.7})
        result = reg.auto_promote("det", 1, {"acc": 0.9})
        assert result is False
        assert reg.get_model("det", 1).stage == ModelStage.DEVELOPMENT
