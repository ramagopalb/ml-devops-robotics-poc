"""Hyperparameter tuning for robotics ML models.

Implements grid search and random search strategies for optimising
model hyperparameters, with support for early stopping and
resource-aware scheduling.
"""

import random
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class TuningResult:
    """Result of a single hyperparameter evaluation."""

    params: dict
    score: float
    iteration: int
    metadata: dict = field(default_factory=dict)


class SearchSpace:
    """Defines the hyperparameter search space for tuning.

    Example for a robotics perception model:
        space = SearchSpace()
        space.add_continuous("learning_rate", 1e-5, 1e-2)
        space.add_discrete("batch_size", [16, 32, 64, 128])
        space.add_categorical("backbone", ["resnet50", "efficientnet", "mobilenet"])
    """

    def __init__(self):
        self._params: dict[str, dict] = {}

    def add_continuous(self, name: str, low: float, high: float) -> None:
        """Add a continuous parameter with uniform sampling."""
        self._params[name] = {"type": "continuous", "low": low, "high": high}

    def add_discrete(self, name: str, values: list) -> None:
        """Add a discrete parameter with explicit values."""
        self._params[name] = {"type": "discrete", "values": values}

    def add_categorical(self, name: str, categories: list[str]) -> None:
        """Add a categorical parameter."""
        self._params[name] = {"type": "categorical", "values": categories}

    def sample_random(self, rng: random.Random | None = None) -> dict:
        """Sample a random point from the search space."""
        rng = rng or random.Random()
        sample = {}
        for name, spec in self._params.items():
            if spec["type"] == "continuous":
                sample[name] = rng.uniform(spec["low"], spec["high"])
            elif spec["type"] in ("discrete", "categorical"):
                sample[name] = rng.choice(spec["values"])
        return sample

    def grid_points(self, continuous_steps: int = 5) -> list[dict]:
        """Generate all grid points. Continuous params are discretised."""
        param_values = {}
        for name, spec in self._params.items():
            if spec["type"] == "continuous":
                step = (spec["high"] - spec["low"]) / max(continuous_steps - 1, 1)
                param_values[name] = [
                    spec["low"] + i * step for i in range(continuous_steps)
                ]
            elif spec["type"] in ("discrete", "categorical"):
                param_values[name] = spec["values"]

        keys = list(param_values.keys())
        combos = list(itertools.product(*[param_values[k] for k in keys]))
        return [dict(zip(keys, combo)) for combo in combos]

    @property
    def param_names(self) -> list[str]:
        return list(self._params.keys())

    def __len__(self) -> int:
        return len(self._params)


class HyperparameterTuner:
    """Orchestrates hyperparameter search for ML training pipelines.

    Supports grid search and random search with optional early stopping
    based on a patience parameter (stops if no improvement for N iterations).
    """

    def __init__(
        self,
        search_space: SearchSpace,
        objective_fn: Callable[[dict], float],
        strategy: str = "random",
        max_iterations: int = 50,
        early_stopping_patience: int | None = None,
        higher_is_better: bool = True,
        seed: int = 42,
    ):
        if strategy not in ("grid", "random"):
            raise ValueError(f"Unsupported strategy: {strategy}")
        self.search_space = search_space
        self.objective_fn = objective_fn
        self.strategy = strategy
        self.max_iterations = max_iterations
        self.early_stopping_patience = early_stopping_patience
        self.higher_is_better = higher_is_better
        self._rng = random.Random(seed)
        self._results: list[TuningResult] = []

    def run(self) -> TuningResult:
        """Execute the hyperparameter search and return the best result."""
        if self.strategy == "grid":
            candidates = self.search_space.grid_points()
        else:
            candidates = [
                self.search_space.sample_random(self._rng)
                for _ in range(self.max_iterations)
            ]

        best_result = None
        no_improvement_count = 0

        for i, params in enumerate(candidates):
            if i >= self.max_iterations:
                break

            score = self.objective_fn(params)
            result = TuningResult(params=params, score=score, iteration=i)
            self._results.append(result)

            if best_result is None or self._is_better(score, best_result.score):
                best_result = result
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            if (
                self.early_stopping_patience is not None
                and no_improvement_count >= self.early_stopping_patience
            ):
                break

        return best_result

    def _is_better(self, new_score: float, old_score: float) -> bool:
        if self.higher_is_better:
            return new_score > old_score
        return new_score < old_score

    @property
    def results(self) -> list[TuningResult]:
        return list(self._results)

    @property
    def best_result(self) -> TuningResult | None:
        if not self._results:
            return None
        return (
            max(self._results, key=lambda r: r.score)
            if self.higher_is_better
            else min(self._results, key=lambda r: r.score)
        )
