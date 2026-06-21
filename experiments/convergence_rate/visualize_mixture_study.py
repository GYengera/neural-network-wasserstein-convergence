#!/usr/bin/env python3
"""Visualize mixture W2 study results (thesis figures from saved data)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clt_sim.results import load_results, load_run_config, save_summary
from clt_sim.visualization import (
    ConvergenceRow,
    plot_architecture_comparison,
    plot_mixture_marginal_panel,
    run_visualization,
)
from clt_sim.visualization.report import mixture_payload_to_by_width
from clt_sim.results import load_mixture_marginals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize mixture W2 study")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/convergence_rate/output"),
    )
    parser.add_argument("--depths", nargs="+", type=int, default=[1, 2])
    parser.add_argument(
        "--comparison-depths",
        nargs="+",
        type=int,
        default=[1, 2],
        help="Depths included in the overlay comparison figure",
    )
    return parser.parse_args()


def _depth_label(num_layers: int) -> str:
    return rf"$L={num_layers}$"


def _to_rows(results) -> list[ConvergenceRow]:
    return [
        ConvergenceRow(
            width=float(r.width),
            w2_mean=r.w2_mean,
            w2_std=r.w2_std,
            w2_ci_low=r.w2_ci_low,
            w2_ci_high=r.w2_ci_high,
            w2_analytical_mean=r.w2_analytical_mean,
            w2_analytical_ci_low=r.w2_analytical_ci_low,
            w2_analytical_ci_high=r.w2_analytical_ci_high,
        )
        for r in results
    ]


def main() -> None:
    args = parse_args()
    out = args.output_dir
    per_depth: dict[str, dict] = {}
    comparison_series: dict[str, list[ConvergenceRow]] = {}

    for num_layers in args.depths:
        depth_dir = out / f"L{num_layers}"
        if not (depth_dir / "results.json").exists():
            continue
        per_depth[_depth_label(num_layers)] = run_visualization(depth_dir)
        if num_layers in args.comparison_depths:
            comparison_series[_depth_label(num_layers)] = _to_rows(load_results(depth_dir))

        # Mixture panel from saved JSON (no resampling)
        mixture_json = depth_dir / "mixture_marginals.json"
        if mixture_json.exists():
            payload = load_mixture_marginals(depth_dir)
            fig_dir = depth_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            plot_mixture_marginal_panel(
                mixture_by_width=mixture_payload_to_by_width(payload),
                x_point=float(payload["x_point"]),
                path=fig_dir / "mixture_vs_limit_marginals",
            )

    comp_dir = out / "comparison" / "figures"
    comp_dir.mkdir(parents=True, exist_ok=True)

    if comparison_series:
        sample_slopes = plot_architecture_comparison(
            comparison_series,
            comp_dir / "w2_depth_overlay",
            show_reference_slopes=False,
        )
    else:
        sample_slopes = {}

    report = {
        "stage": "visualization",
        "per_depth": per_depth,
        "comparison": {
            "w2_depth_overlay": str((comp_dir / "w2_depth_overlay").with_suffix(".pdf")),
            "sample_slopes": sample_slopes,
        },
    }
    save_summary(out / "comparison", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
