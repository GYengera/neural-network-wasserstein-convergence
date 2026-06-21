"""Shared network utilities."""

from __future__ import annotations

from typing import Callable

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "tanh": np.tanh,
    "relu": relu,
}


def as_input_matrix(grid: np.ndarray, input_dim: int) -> np.ndarray:
    arr = np.asarray(grid, dtype=float)
    if arr.ndim == 1:
        if input_dim != 1:
            raise ValueError("1D grid requires input_dim=1.")
        return arr[:, None]
    if arr.ndim == 2 and arr.shape[1] == input_dim:
        return arr
    raise ValueError("Grid must have shape (m,) or (m, input_dim).")
