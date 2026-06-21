"""Visualization pipeline: load saved results and render figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from clt_sim.interfaces import ExperimentResult
from clt_sim.results import RunConfig, dual_metric_floor_means, load_results, load_run_config, save_summary
from clt_sim.stats import loglog_slope
from clt_sim.visualization.figures import ConvergenceRow, plot_convergence_w2


def _results_to_rows(results: list[ExperimentResult]) -> list[ConvergenceRow]:
    return [
        ConvergenceRow(
            width=float(r.width),
            w2_mean=r.w2_mean,
            w2_std=r.w2_std,
            w2_ci_low=r.w2_ci_low,
            w2_ci_high=r.w2_ci_high,
        )
        for r in results
    ]


def _architecture_label(config: RunConfig) -> str:
    n = config.num_hidden_layers
    suffix = "s" if n > 1 else ""
    return f"{n} hidden layer{suffix}"


def run_visualization(output_dir: Path) -> dict[str, Any]:
    """Load ``results.json`` + ``run_config.json`` and write the convergence W2 figure."""
    results = load_results(output_dir)
    config = load_run_config(output_dir)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sliced_floor = None
    dual_path = output_dir / "dual_metrics.json"
    if dual_path.exists():
        try:
            sliced_floor = dual_metric_floor_means(output_dir)
        except (KeyError, TypeError, ValueError):
            sliced_floor = None

    slope = plot_convergence_w2(
        _results_to_rows(results),
        fig_dir / "convergence_w2",
        gp_floor_by_width=sliced_floor,
    )

    widths = np.array([r.width for r in results], dtype=float)
    w2_mean = np.array([r.w2_mean for r in results], dtype=float)
    slope_m = float("nan")
    if all(np.isfinite(r.marginal_w2_mean) for r in results):
        marginal = np.array([r.marginal_w2_mean for r in results], dtype=float)
        slope_m = loglog_slope(widths, np.maximum(marginal, 1e-14))

    summary = {
        "stage": "visualization",
        "architecture": _architecture_label(config),
        "num_hidden_layers": config.num_hidden_layers,
        "activation": config.activation,
        "loglog_slope_w2_sliced": slope,
        "loglog_slope_w2_marginal": slope_m,
        "figures": {
            "convergence_w2": str((fig_dir / "convergence_w2").with_suffix(".pdf")),
        },
        "output_dir": str(output_dir),
    }
    save_summary(output_dir, summary)
    return summary
