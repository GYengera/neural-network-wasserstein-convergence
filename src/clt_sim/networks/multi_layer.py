"""Finite-width network with an arbitrary number of equal-width hidden layers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clt_sim.interfaces import NeuralNetworkProcess, SimulationBatch
from clt_sim.networks.common import ACTIVATIONS, as_input_matrix


@dataclass(frozen=True)
class MultiHiddenLayerGaussianNet(NeuralNetworkProcess):
    """Monte-Carlo sampler for L-hidden-layer networks (equal width in each hidden layer)."""

    num_hidden_layers: int
    input_dim: int = 1
    c_w: float = 1.0
    c_b: float = 0.1
    activation: str = "relu"

    def _last_hidden(self, x: np.ndarray, width: int, rng: np.random.Generator) -> np.ndarray:
        act = ACTIVATIONS[self.activation]
        b_scale = np.sqrt(self.c_b)
        h = x
        in_dim = self.input_dim

        for _ in range(self.num_hidden_layers):
            w_scale = np.sqrt(self.c_w / in_dim)
            w = rng.normal(0.0, w_scale, size=(width, in_dim))
            b = rng.normal(0.0, b_scale, size=(width,))
            h = act(h @ w.T + b)
            in_dim = width

        return h

    def sample_paths(self, *, width: int, grid: np.ndarray, n_paths: int, seed: int) -> SimulationBatch:
        if self.num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        if width <= 0 or n_paths <= 0:
            raise ValueError("width and n_paths must be positive")

        x = as_input_matrix(grid, self.input_dim)
        rng = np.random.default_rng(seed)
        m = x.shape[0]
        outputs = np.empty((n_paths, m), dtype=float)
        w_out_scale = np.sqrt(self.c_w / width)
        b_scale = np.sqrt(self.c_b)

        for r in range(n_paths):
            h = self._last_hidden(x, width, rng)
            w_out = rng.normal(0.0, w_out_scale, size=(width,))
            b_out = rng.normal(0.0, b_scale)
            outputs[r] = h @ w_out + b_out

        return SimulationBatch(values=outputs, grid=np.asarray(grid, dtype=float))
