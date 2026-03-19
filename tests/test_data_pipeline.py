"""Tests for data_pipeline.data_ingestion module."""

import pytest
from data_pipeline.data_ingestion import (
    DataRecord, DataValidator, FeatureStore,
    PreprocessingPipeline, SensorType,
)


class TestDataRecord:
    def test_create_record(self):
        record = DataRecord(
            record_id="r001", sensor_type=SensorType.LIDAR,
            data={"points": [[1, 2, 3]], "intensity": [0.9]},
        )
        assert record.sensor_type == SensorType.LIDAR
        assert record.timestamp is not None

    def test_fingerprint_consistency(self):
        data = {"x": 1.0, "y": 2.0}
        r1 = DataRecord(record_id="a", sensor_type=SensorType.IMU, data=data)
        r2 = DataRecord(record_id="b", sensor_type=SensorType.IMU, data=data)
        assert r1.fingerprint() == r2.fingerprint()

    def test_fingerprint_changes_with_data(self):
        r1 = DataRecord(record_id="a", sensor_type=SensorType.IMU, data={"x": 1})
        r2 = DataRecord(record_id="a", sensor_type=SensorType.IMU, data={"x": 2})
        assert r1.fingerprint() != r2.fingerprint()


class TestDataValidator:
    def test_valid_record(self):
        validator = DataValidator()
        validator.register_schema(SensorType.IMU, {
            "accel_x": {"type": "float", "required": True, "min": -20, "max": 20},
        })
        record = DataRecord(
            record_id="r1", sensor_type=SensorType.IMU,
            data={"accel_x": 9.8},
        )
        errors = validator.validate(record)
        assert errors == []

    def test_missing_required_field(self):
        validator = DataValidator()
        validator.register_schema(SensorType.IMU, {
            "accel_x": {"required": True},
        })
        record = DataRecord(record_id="r1", sensor_type=SensorType.IMU, data={})
        errors = validator.validate(record)
        assert len(errors) == 1

    def test_out_of_range(self):
        validator = DataValidator()
        validator.register_schema(SensorType.IMU, {
            "accel_x": {"type": "float", "required": True, "min": -20, "max": 20},
        })
        record = DataRecord(
            record_id="r1", sensor_type=SensorType.IMU,
            data={"accel_x": 50.0},
        )
        errors = validator.validate(record)
        assert any("above max" in e for e in errors)


class TestPreprocessingPipeline:
    def test_single_step(self):
        pipeline = PreprocessingPipeline()
        pipeline.add_step("double", lambda d: {k: v * 2 for k, v in d.items()})
        result = pipeline.process({"x": 5, "y": 10})
        assert result == {"x": 10, "y": 20}

    def test_chained_steps(self):
        pipeline = PreprocessingPipeline()
        pipeline.add_step("add_one", lambda d: {k: v + 1 for k, v in d.items()})
        pipeline.add_step("double", lambda d: {k: v * 2 for k, v in d.items()})
        result = pipeline.process({"x": 5})
        assert result == {"x": 12}  # (5+1)*2

    def test_remove_step(self):
        pipeline = PreprocessingPipeline()
        pipeline.add_step("a", lambda d: d)
        pipeline.add_step("b", lambda d: d)
        assert pipeline.remove_step("a") is True
        assert pipeline.steps == ["b"]
        assert pipeline.remove_step("nonexistent") is False


class TestFeatureStore:
    def test_ingest_and_retrieve(self):
        store = FeatureStore()
        store.ingest("robot_01", "nav_features", {"speed": 1.5, "heading": 90})
        features = store.get_features("robot_01", "nav_features")
        assert features["speed"] == 1.5

    def test_get_all_features(self):
        store = FeatureStore()
        store.ingest("robot_01", "nav", {"speed": 1.5})
        store.ingest("robot_01", "sensor", {"temp": 25.0})
        all_f = store.get_all_features("robot_01")
        assert "nav" in all_f
        assert "sensor" in all_f

    def test_list_entities(self):
        store = FeatureStore()
        store.ingest("r01", "nav", {"speed": 1})
        store.ingest("r02", "nav", {"speed": 2})
        store.ingest("r03", "sensor", {"temp": 20})
        assert set(store.list_entities()) == {"r01", "r02", "r03"}
        assert set(store.list_entities("nav")) == {"r01", "r02"}

    def test_register_and_info(self):
        store = FeatureStore()
        store.register_feature_group("nav", ["speed", "heading"], "Navigation features")
        info = store.feature_group_info("nav")
        assert info["feature_names"] == ["speed", "heading"]
        assert "nav" in store.list_feature_groups()

    def test_missing_entity(self):
        store = FeatureStore()
        assert store.get_features("nonexistent", "group") is None
