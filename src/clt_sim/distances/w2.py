"""Wasserstein-2 estimators for sample clouds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarginalW2Distance:
    """
    Average 1D marginal Wasserstein-2 distance across coordinates.

    For samples in R^d (function values on a d-point grid), computes
    the exact 1D W2 at each coordinate via sorting and averages.
    """

    def estimate(self, lhs: np.ndarray, rhs: np.ndarray) -> float:
        return self.estimate_squared(lhs, rhs) ** 0.5

    def estimate_squared(self, lhs: np.ndarray, rhs: np.ndarray) -> float:
        x = np.asarray(lhs, dtype=float)
        y = np.asarray(rhs, dtype=float)
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("lhs and rhs must have shape (n_samples, dim)")
        if x.shape[1] != y.shape[1]:
            raise ValueError("lhs and rhs must share ambient dimension")
        n = min(x.shape[0], y.shape[0])
        d = x.shape[1]
        total = 0.0
        for j in range(d):
            sx = np.sort(x[:n, j])
            sy = np.sort(y[:n, j])
            total += float(np.mean((sx - sy) ** 2))
        return total / d


@dataclass(frozen=True)
class SlicedW2Distance:
    """
    Sliced Wasserstein-2 distance between empirical measures in R^d.

    Draws random unit directions, computes exact 1D W2 on projections,
    and averages across projections.
    """

    n_projections: int = 1024

    def _unit_directions(self, dim: int, seed: int) -> np.ndarray:
        if self.n_projections <= 0:
            raise ValueError("n_projections must be positive")
        rng = np.random.default_rng(seed)
        dirs = rng.normal(size=(self.n_projections, dim))
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return dirs / norms

    def estimate_squared(self, lhs: np.ndarray, rhs: np.ndarray, *, seed: int = 0) -> float:
        x = np.asarray(lhs, dtype=float)
        y = np.asarray(rhs, dtype=float)
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("lhs and rhs must have shape (n_samples, dim)")
        if x.shape[1] != y.shape[1]:
            raise ValueError("lhs and rhs must share ambient dimension")
        if x.shape[0] != y.shape[0]:
            raise ValueError("lhs and rhs must have equal number of samples")

        dirs = self._unit_directions(x.shape[1], seed)
        x_proj = x @ dirs.T
        y_proj = y @ dirs.T
        sx = np.sort(x_proj, axis=0)
        sy = np.sort(y_proj, axis=0)
        return float(np.mean((sx - sy) ** 2))

    def estimate_with_seed(self, lhs: np.ndarray, rhs: np.ndarray, *, seed: int) -> float:
        return float(np.sqrt(self.estimate_squared(lhs, rhs, seed=seed)))

    def estimate(self, lhs: np.ndarray, rhs: np.ndarray) -> float:
        return self.estimate_with_seed(lhs, rhs, seed=0)
