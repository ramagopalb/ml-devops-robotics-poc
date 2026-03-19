"""Tests for ml_pipeline.experiment_tracker module."""

import json
import pytest
from ml_pipeline.experiment_tracker import ExperimentRun, ExperimentTracker


class TestExperimentRun:
    def test_create_run(self):
        run = ExperimentRun(run_id="abc123", experiment_name="lidar_detector")
        assert run.run_id == "abc123"
        assert run.status == "created"
        assert run.metrics == {}
        assert run.parameters == {}

    def test_log_metric(self):
        run = ExperimentRun(run_id="r1", experiment_name="test")
        run.log_metric("accuracy", 0.95)
        run.log_metric("accuracy", 0.97, step=10)
        assert len(run.metrics["accuracy"]) == 2
        assert run.metrics["accuracy"][0]["value"] == 0.95
        assert run.metrics["accuracy"][1]["step"] == 10

    def test_log_parameter(self):
        run = ExperimentRun(run_id="r1", experiment_name="test")
        run.log_parameter("learning_rate", 0.001)
        run.log_parameter("batch_size", 64)
        assert run.parameters["learning_rate"] == 0.001
        assert run.parameters["batch_size"] == 64

    def test_log_artifact(self):
        run = ExperimentRun(run_id="r1", experiment_name="test")
        run.log_artifact("/models/v1.onnx", "model")
        assert len(run.artifacts) == 1
        assert run.artifacts[0]["path"] == "/models/v1.onnx"
        assert run.artifacts[0]["type"] == "model"

    def test_get_latest_metric(self):
        run = ExperimentRun(run_id="r1", experiment_name="test")
        run.log_metric("loss", 0.5)
        run.log_metric("loss", 0.3)
        run.log_metric("loss", 0.1)
        assert run.get_latest_metric("loss") == 0.1
        assert run.get_latest_metric("nonexistent") is None

    def test_finish(self):
        run = ExperimentRun(run_id="r1", experiment_name="test")
        run.finish("completed")
        assert run.status == "completed"
        assert run.ended_at is not None

    def test_to_dict(self):
        run = ExperimentRun(run_id="r1", experiment_name="test")
        d = run.to_dict()
        assert d["run_id"] == "r1"
        assert isinstance(d, dict)


class TestExperimentTracker:
    def test_create_run(self):
        tracker = ExperimentTracker()
        run = tracker.create_run("obstacle_avoidance", parameters={"lr": 0.01})
        assert run.experiment_name == "obstacle_avoidance"
        assert run.status == "running"
        assert run.parameters["lr"] == 0.01

    def test_active_run(self):
        tracker = ExperimentTracker()
        assert tracker.active_run is None
        run = tracker.create_run("test")
        assert tracker.active_run is run

    def test_end_run(self):
        tracker = ExperimentTracker()
        tracker.create_run("test")
        tracker.end_run("completed")
        assert tracker.active_run is None

    def test_list_runs_by_experiment(self):
        tracker = ExperimentTracker()
        tracker.create_run("exp_a")
        tracker.create_run("exp_b")
        tracker.create_run("exp_a")
        assert len(tracker.list_runs("exp_a")) == 2
        assert len(tracker.list_runs("exp_b")) == 1

    def test_compare_runs(self):
        tracker = ExperimentTracker()
        r1 = tracker.create_run("test", parameters={"lr": 0.01})
        r1.log_metric("accuracy", 0.85)
        r2 = tracker.create_run("test", parameters={"lr": 0.001})
        r2.log_metric("accuracy", 0.92)
        comparison = tracker.compare_runs([r1.run_id, r2.run_id], "accuracy")
        assert len(comparison) == 2
        assert comparison[0]["value"] == 0.85
        assert comparison[1]["value"] == 0.92

    def test_best_run(self):
        tracker = ExperimentTracker()
        r1 = tracker.create_run("nav")
        r1.log_metric("f1", 0.80)
        r2 = tracker.create_run("nav")
        r2.log_metric("f1", 0.95)
        best = tracker.best_run("nav", "f1", higher_is_better=True)
        assert best.run_id == r2.run_id

    def test_best_run_lower_is_better(self):
        tracker = ExperimentTracker()
        r1 = tracker.create_run("nav")
        r1.log_metric("loss", 0.5)
        r2 = tracker.create_run("nav")
        r2.log_metric("loss", 0.1)
        best = tracker.best_run("nav", "loss", higher_is_better=False)
        assert best.run_id == r2.run_id

    def test_export_runs(self):
        tracker = ExperimentTracker()
        tracker.create_run("test")
        exported = tracker.export_runs()
        parsed = json.loads(exported)
        assert len(parsed) == 1
