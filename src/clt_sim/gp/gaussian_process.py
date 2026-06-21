"""Gaussian process model with recursive limiting kernel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clt_sim.interfaces import GaussianProcessModel, SimulationBatch
from clt_sim.kernels.recursive_kernel import RecursiveKernelBuilder


def _nearest_psd(matrix: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    return (eigvecs * eigvals) @ eigvecs.T


@dataclass(frozen=True)
class RecursiveKernelGaussianProcess(GaussianProcessModel):
    """GP with deterministic covariance from recursive kernel propagation."""

    kernel_builder: RecursiveKernelBuilder
    depth: int = 3

    def covariance(self, grid: np.ndarray) -> np.ndarray:
        cov = self.kernel_builder.build(grid=grid, depth=self.depth)
        return _nearest_psd(cov)

    def sample_paths(self, *, grid: np.ndarray, n_paths: int, seed: int) -> SimulationBatch:
        cov = self.covariance(grid)
        mean = np.zeros(cov.shape[0], dtype=float)
        rng = np.random.default_rng(seed)
        values = rng.multivariate_normal(mean=mean, cov=cov, size=n_paths, method="eigh")
        return SimulationBatch(values=values, grid=np.asarray(grid, dtype=float))
