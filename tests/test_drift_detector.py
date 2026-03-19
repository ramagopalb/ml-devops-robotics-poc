"""Tests for drift_monitor.drift_detector module."""

import random
import pytest
from drift_monitor.drift_detector import (
    DriftDetector, DriftSeverity, DriftType,
    PerformanceTracker, StatisticalTests,
)


class TestStatisticalTests:
    def test_psi_identical_distributions(self):
        data = [random.gauss(0, 1) for _ in range(500)]
        psi = StatisticalTests.population_stability_index(data, data)
        assert psi < 0.1  # should be near zero

    def test_psi_shifted_distribution(self):
        random.seed(42)
        ref = [random.gauss(0, 1) for _ in range(500)]
        cur = [random.gauss(3, 1) for _ in range(500)]
        psi = StatisticalTests.population_stability_index(ref, cur)
        assert psi > 0.25  # significant shift

    def test_psi_empty_data(self):
        assert StatisticalTests.population_stability_index([], [1, 2]) == 0.0

    def test_mean_shift(self):
        ref = [1.0, 1.0, 1.0, 1.0]
        cur = [5.0, 5.0, 5.0, 5.0]
        shift = StatisticalTests.mean_shift(ref, cur)
        assert shift > 0

    def test_variance_ratio_same(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        ratio = StatisticalTests.variance_ratio(data, data)
        assert abs(ratio - 1.0) < 0.01


class TestDriftDetector:
    def test_no_drift_same_distribution(self):
        random.seed(42)
        ref = [random.gauss(0, 1) for _ in range(500)]
        detector = DriftDetector()
        detector.set_reference("sensor_x", ref)
        report = detector.check_drift("sensor_x", ref)
        assert report.is_drifted is False
        assert report.severity == DriftSeverity.NONE

    def test_drift_detected_shifted(self):
        random.seed(42)
        ref = [random.gauss(0, 1) for _ in range(500)]
        cur = [random.gauss(5, 1) for _ in range(500)]
        detector = DriftDetector()
        detector.set_reference("sensor_x", ref)
        report = detector.check_drift("sensor_x", cur)
        assert report.is_drifted is True
        assert report.severity in (DriftSeverity.HIGH, DriftSeverity.CRITICAL)

    def test_no_reference_data(self):
        detector = DriftDetector()
        report = detector.check_drift("missing", [1, 2, 3])
        assert report.is_drifted is False
        assert "No reference data" in report.details.get("error", "")

    def test_check_all_features(self):
        random.seed(42)
        detector = DriftDetector()
        detector.set_reference("a", [random.gauss(0, 1) for _ in range(200)])
        detector.set_reference("b", [random.gauss(0, 1) for _ in range(200)])
        current = {
            "a": [random.gauss(0, 1) for _ in range(200)],
            "b": [random.gauss(5, 1) for _ in range(200)],
        }
        reports = detector.check_all_features(current)
        assert len(reports) == 2


class TestPerformanceTracker:
    def test_no_degradation(self):
        tracker = PerformanceTracker()
        tracker.set_baseline("accuracy", 0.95)
        for i in range(10):
            tracker.record("accuracy", 0.94 + random.uniform(0, 0.02))
        report = tracker.check_degradation("accuracy", tolerance=0.1)
        assert report.is_drifted is False

    def test_degradation_detected(self):
        tracker = PerformanceTracker()
        tracker.set_baseline("accuracy", 0.95)
        for i in range(10):
            tracker.record("accuracy", 0.70)  # big drop
        report = tracker.check_degradation("accuracy", tolerance=0.1, window_size=5)
        assert report.is_drifted is True
        assert report.drift_type == DriftType.CONCEPT_DRIFT

    def test_insufficient_data(self):
        tracker = PerformanceTracker()
        tracker.set_baseline("accuracy", 0.95)
        tracker.record("accuracy", 0.9)
        report = tracker.check_degradation("accuracy", window_size=5)
        assert report.is_drifted is False
        assert "Insufficient" in report.details.get("reason", "")
