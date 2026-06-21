"""Convergence experiment assembly (simulation only, no I/O)."""

from __future__ import annotations

import numpy as np

from clt_sim.experiments.factory import build_experiment_stack
from clt_sim.experiments.runner import ExperimentConfig, WidthSweepExperimentRunner, WidthSweepOutput
from clt_sim.results import RunConfig


def build_grid(config: RunConfig) -> np.ndarray:
    if config.input_dim != 1:
        raise ValueError("v1 supports input_dim=1 only.")
    return np.linspace(config.x_min, config.x_max, config.grid_size)


def run_convergence_experiment(config: RunConfig) -> tuple[WidthSweepOutput, np.ndarray]:
    """Execute width-sweep experiment; returns aggregated and raw W2 data."""
    grid = build_grid(config)
    stack = build_experiment_stack(config)
    runner = WidthSweepExperimentRunner(
        network=stack.network,
        gp_model=stack.gp_model,
        grid=grid,
        config=ExperimentConfig(
            widths=config.widths,
            replications=config.replications,
            n_paths=config.n_paths,
            base_seed=config.seed,
            w2_averages=config.w2_averages,
            sliced_n_projections=config.sliced_n_projections,
        ),
    )
    return runner.run_with_raw(), grid
