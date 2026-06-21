"""Recursive limiting covariance construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from clt_sim.networks.common import ACTIVATIONS, as_input_matrix


def _relu_expectation_closed_form(*, var_x: float, var_y: float, cov_xy: float) -> float:
    """Closed-form E[ReLU(u) * ReLU(v)] for (u,v) ~ N(0, K).
    
    For Gaussian (u,v) with covariance K = [[var_x, cov_xy], [cov_xy, var_y]]:
    E[ReLU(u) * ReLU(v)] = sqrt(det(K)) / (2π) + (cov_xy / 2) * (1 - arccos(ρ)/π)
    where ρ = cov_xy / sqrt(var_x * var_y) and det(K) = var_x * var_y - cov_xy^2.
    """
    if var_x <= 0.0 or var_y <= 0.0:
        return 0.0
    
    # Compute determinant
    det_k = var_x * var_y - cov_xy * cov_xy
    if det_k < 0.0:
        det_k = 0.0  # numerical safety
    
    # Compute correlation coefficient
    rho = cov_xy / np.sqrt(var_x * var_y)
    rho = float(np.clip(rho, -1.0, 1.0))
    
    # First term: sqrt(det(K)) / (2π)
    term1 = np.sqrt(det_k) / (2.0 * np.pi)
    
    # Second term: (cov_xy / 2) * (1 - arccos(ρ)/π)
    term2 = (cov_xy / 2.0) * (1.0 - np.arccos(rho) / np.pi)
    
    return float(term1 + term2)


def _gaussian_pair_expectation(
    *,
    var_x: float,
    var_y: float,
    cov_xy: float,
    activation: Callable[[np.ndarray], np.ndarray],
    z1: np.ndarray,
    z2: np.ndarray,
) -> float:
    if var_x <= 0.0 or var_y <= 0.0:
        return 0.0
    rho = cov_xy / np.sqrt(var_x * var_y)
    rho = float(np.clip(rho, -1.0, 1.0))
    u = np.sqrt(var_x) * z1
    v = np.sqrt(var_y) * (rho * z1 + np.sqrt(max(0.0, 1.0 - rho * rho)) * z2)
    return float(np.mean(activation(u) * activation(v)))


@dataclass(frozen=True)
class RecursiveKernelBuilder:
    """Construct deterministic limiting kernel K^(L) on a finite grid."""

    input_dim: int = 1
    c_w: float = 1.0
    c_b: float = 0.1
    activation: str = "tanh"
    n_mc: int = 8192
    mc_seed: int = 0

    def build(self, grid: np.ndarray, depth: int = 3) -> np.ndarray:
        if depth < 1:
            raise ValueError("depth must be >= 1")

        x = as_input_matrix(grid, self.input_dim)
        act = ACTIVATIONS.get(self.activation)
        if act is None:
            raise ValueError(f"Unsupported activation '{self.activation}'.")

        k = self.c_b + (self.c_w / self.input_dim) * (x @ x.T)
        if depth == 1:
            return k

        # Use closed-form for ReLU, Monte Carlo for others
        use_closed_form_relu = (self.activation == "relu")
        
        if not use_closed_form_relu:
            rng = np.random.default_rng(self.mc_seed)
            z1 = rng.normal(size=self.n_mc)
            z2 = rng.normal(size=self.n_mc)

        for _ in range(1, depth):
            m = k.shape[0]
            next_k = np.empty_like(k)
            for i in range(m):
                for j in range(i, m):
                    if use_closed_form_relu:
                        exp_val = _relu_expectation_closed_form(
                            var_x=float(k[i, i]),
                            var_y=float(k[j, j]),
                            cov_xy=float(k[i, j]),
                        )
                    else:
                        exp_val = _gaussian_pair_expectation(
                            var_x=float(k[i, i]),
                            var_y=float(k[j, j]),
                            cov_xy=float(k[i, j]),
                            activation=act,
                            z1=z1,
                            z2=z2,
                        )
                    entry = self.c_b + self.c_w * exp_val
                    next_k[i, j] = entry
                    next_k[j, i] = entry
            k = next_k
        return k
