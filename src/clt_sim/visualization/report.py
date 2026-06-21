"""Mixture-vs-limit data collection for marginal distribution figures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clt_sim.interfaces import CovarianceEstimator, GaussianProcessModel, NeuralNetworkProcess


@dataclass(frozen=True)
class ThesisFigureConfig:
    mixture_widths: tuple[int, ...] = (8, 48, 96)
    n_paths_mixture: int = 2000
    n_conditional_slices: int = 8
    seed: int = 123


def collect_mixture_marginal_data(
    *,
    grid: np.ndarray,
    network: NeuralNetworkProcess,
    gp_model: GaussianProcessModel,
    covariance_estimator: CovarianceEstimator,
    config: ThesisFigureConfig | None = None,
) -> dict:
    """Build serializable mixture-vs-limit data at the grid point nearest x=0."""
    cfg = config or ThesisFigureConfig()
    k_limit = gp_model.covariance(grid)
    x = np.asarray(grid, dtype=float).ravel()
    mid_idx = int(np.argmin(np.abs(x - 0.0)))

    by_width: dict[str, dict] = {}
    for i, width in enumerate(cfg.mixture_widths):
        seed = cfg.seed + 80_000 + i
        net = network.sample_paths(
            width=width, grid=grid, n_paths=cfg.n_paths_mixture, seed=seed
        )
        gp = gp_model.sample_paths(grid=grid, n_paths=cfg.n_paths_mixture, seed=seed + 1)
        slice_vars = [
            float(
                covariance_estimator.estimate(width=width, grid=grid, seed=seed + 10 + s)[
                    mid_idx, mid_idx
                ]
            )
            for s in range(cfg.n_conditional_slices)
        ]
        by_width[str(width)] = dict(
            network_values=net.values[:, mid_idx],
            gp_values=gp.values[:, mid_idx],
            limit_var=float(k_limit[mid_idx, mid_idx]),
            slice_vars=slice_vars,
        )

    return {
        "grid": x.tolist(),
        "x_point": float(x[mid_idx]),
        "center_index": mid_idx,
        "mixture_widths": list(cfg.mixture_widths),
        "n_paths_mixture": cfg.n_paths_mixture,
        "n_conditional_slices": cfg.n_conditional_slices,
        "seed": cfg.seed,
        "by_width": by_width,
    }


def mixture_payload_to_by_width(payload: dict) -> dict[int, dict]:
    return {int(width): data for width, data in payload["by_width"].items()}
