"""Statistical helper utilities for convergence experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfidenceInterval:
    mean: float
    std: float
    low: float
    high: float


def normal_ci(values: np.ndarray, z: float = 1.96) -> ConfidenceInterval:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("values cannot be empty")
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if x.size > 1 else 0.0
    half = z * std / np.sqrt(max(x.size, 1))
    return ConfidenceInterval(mean=mean, std=std, low=mean - half, high=mean + half)


def loglog_slope(widths: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(widths, dtype=float)
    v = np.asarray(y, dtype=float)
    if x.size != v.size or x.size < 2:
        raise ValueError("Need matching arrays of length >= 2.")
    if np.any(x <= 0.0) or np.any(v <= 0.0):
        raise ValueError("log-log slope requires strictly positive values.")
    slope, _ = np.polyfit(np.log(x), np.log(v), 1)
    return float(slope)
