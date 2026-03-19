"""Tests for ml_pipeline.hyperparameter_tuner module."""

import pytest
from ml_pipeline.hyperparameter_tuner import SearchSpace, HyperparameterTuner


class TestSearchSpace:
    def test_add_continuous(self):
        space = SearchSpace()
        space.add_continuous("lr", 1e-5, 1e-2)
        assert len(space) == 1
        assert "lr" in space.param_names

    def test_add_discrete(self):
        space = SearchSpace()
        space.add_discrete("batch_size", [16, 32, 64])
        sample = space.sample_random()
        assert sample["batch_size"] in [16, 32, 64]

    def test_add_categorical(self):
        space = SearchSpace()
        space.add_categorical("backbone", ["resnet", "mobilenet"])
        sample = space.sample_random()
        assert sample["backbone"] in ["resnet", "mobilenet"]

    def test_grid_points(self):
        space = SearchSpace()
        space.add_discrete("a", [1, 2])
        space.add_discrete("b", ["x", "y"])
        points = space.grid_points()
        assert len(points) == 4

    def test_sample_random_respects_bounds(self):
        space = SearchSpace()
        space.add_continuous("x", 0.0, 1.0)
        for _ in range(50):
            sample = space.sample_random()
            assert 0.0 <= sample["x"] <= 1.0


class TestHyperparameterTuner:
    def _make_objective(self, optimal_lr=0.005):
        """Create a simple objective function: higher accuracy near optimal lr."""
        def objective(params):
            lr = params.get("lr", 0.01)
            return 1.0 - abs(lr - optimal_lr) * 100
        return objective

    def test_random_search(self):
        space = SearchSpace()
        space.add_continuous("lr", 0.001, 0.01)
        tuner = HyperparameterTuner(
            space, self._make_objective(), strategy="random", max_iterations=20, seed=42
        )
        result = tuner.run()
        assert result is not None
        assert result.score is not None
        assert len(tuner.results) == 20

    def test_grid_search(self):
        space = SearchSpace()
        space.add_discrete("lr", [0.001, 0.005, 0.01])
        tuner = HyperparameterTuner(
            space, self._make_objective(), strategy="grid", max_iterations=10
        )
        result = tuner.run()
        assert result.params["lr"] == 0.005  # optimal
        assert len(tuner.results) == 3

    def test_early_stopping(self):
        space = SearchSpace()
        space.add_continuous("lr", 0.001, 0.01)
        # With patience=3, should stop early if no improvement
        tuner = HyperparameterTuner(
            space, self._make_objective(), strategy="random",
            max_iterations=100, early_stopping_patience=3, seed=99
        )
        result = tuner.run()
        assert len(tuner.results) < 100  # should have stopped early

    def test_invalid_strategy(self):
        space = SearchSpace()
        with pytest.raises(ValueError, match="Unsupported strategy"):
            HyperparameterTuner(space, lambda p: 0.0, strategy="bayesian")

    def test_best_result_property(self):
        space = SearchSpace()
        space.add_discrete("x", [1, 2, 3])
        tuner = HyperparameterTuner(
            space, lambda p: p["x"] * 10, strategy="grid", max_iterations=10
        )
        tuner.run()
        assert tuner.best_result.score == 30
