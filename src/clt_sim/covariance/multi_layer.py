"""Empirical output covariance for L-hidden-layer networks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clt_sim.interfaces import CovarianceEstimator
from clt_sim.networks.common import ACTIVATIONS, as_input_matrix


@dataclass(frozen=True)
class MultiLayerEmpiricalCovariance(CovarianceEstimator):
    """
    Random output covariance Sigma_n from the last hidden representation.

    Conditional on all lower randomness, the readout layer is Gaussian with this kernel.
    """

    num_hidden_layers: int
    input_dim: int = 1
    c_w: float = 1.0
    c_b: float = 0.1
    activation: str = "relu"

    def estimate(self, *, width: int, grid: np.ndarray, seed: int) -> np.ndarray:
        if self.num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")

        x = as_input_matrix(grid, self.input_dim)
        act = ACTIVATIONS[self.activation]
        rng = np.random.default_rng(seed)
        b_scale = np.sqrt(self.c_b)
        h = x
        in_dim = self.input_dim

        for _ in range(self.num_hidden_layers):
            w_scale = np.sqrt(self.c_w / in_dim)
            w = rng.normal(0.0, w_scale, size=(width, in_dim))
            b = rng.normal(0.0, b_scale, size=(width,))
            h = act(h @ w.T + b)
            in_dim = width

        return self.c_b + (self.c_w / width) * (h @ h.T)
