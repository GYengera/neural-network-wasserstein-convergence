"""Core interfaces for CLT simulation components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class SimulationBatch:
    """Samples of process values on a fixed input grid."""

    values: Array
    grid: Array


class NeuralNetworkProcess(ABC):
    """Finite-width network process simulator."""

    @abstractmethod
    def sample_paths(self, *, width: int, grid: Array, n_paths: int, seed: int) -> SimulationBatch:
        """Return network evaluations on a grid with shape (n_paths, grid_size)."""


class GaussianProcessModel(ABC):
    """Limiting Gaussian-process model."""

    @abstractmethod
    def covariance(self, grid: Array) -> Array:
        """Return covariance matrix with shape (grid_size, grid_size)."""

    @abstractmethod
    def sample_paths(self, *, grid: Array, n_paths: int, seed: int) -> SimulationBatch:
        """Return GP samples on the same grid."""


class CovarianceEstimator(ABC):
    """Empirical covariance surrogate estimator for finite-width model."""

    @abstractmethod
    def estimate(self, *, width: int, grid: Array, seed: int) -> Array:
        """Estimate empirical covariance matrix Sigma_n on a grid."""


class DistanceMetric(ABC):
    """Distance metric between empirical process laws."""

    @abstractmethod
    def estimate(self, lhs: Array, rhs: Array) -> float:
        """Estimate distance between two sample clouds with shape (n_samples, dim)."""


@dataclass(frozen=True)
class ExperimentResult:
    """Aggregated convergence summary for one width value."""

    width: int
    w2_mean: float
    w2_std: float
    w2_ci_low: float
    w2_ci_high: float
    w2_analytical_mean: float
    w2_analytical_std: float
    w2_analytical_ci_low: float
    w2_analytical_ci_high: float
    a_n_mean: float
    b_n_mean: float
    proxy_bound_mean: float
    marginal_w2_mean: float = float("nan")
    marginal_w2_std: float = float("nan")
    marginal_w2_ci_low: float = float("nan")
    marginal_w2_ci_high: float = float("nan")


class ExperimentRunner(ABC):
    """Orchestrates multi-width convergence experiments."""

    @abstractmethod
    def run(self) -> list[ExperimentResult]:
        """Run experiment and return aggregated results."""
