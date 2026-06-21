#!/usr/bin/env python3
"""Mixture W2 study: sliced W2 between network and GP sample laws."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clt_sim.experiments.convergence import run_convergence_experiment
from clt_sim.experiments.factory import build_experiment_stack
from clt_sim.results import (
    RunConfig,
    save_dual_metrics,
    save_mixture_marginals,
    save_raw_results,
    save_results,
    save_run_config,
    save_summary,
)
from clt_sim.visualization.report import ThesisFigureConfig, collect_mixture_marginal_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mixture W2 convergence study")
    parser.add_argument(
        "--widths",
        nargs="+",
        type=int,
        default=[8, 16, 24, 32, 48, 64, 96],
        help="Widths for W2 convergence sweep",
    )
    parser.add_argument(
        "--mixture-widths",
        nargs="+",
        type=int,
        default=[8, 48, 96],
        help="Widths for mixture-vs-limit panel (may include widths outside --widths)",
    )
    parser.add_argument("--depths", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--replications", type=int, default=8)
    parser.add_argument("--n-paths", type=int, default=20000)
    parser.add_argument("--w2-averages", type=int, default=3)
    parser.add_argument("--sliced-projections", type=int, default=200)
    parser.add_argument("--grid-size", type=int, default=31)
    parser.add_argument("--kernel-mc", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/convergence_rate/output"),
    )
    parser.add_argument(
        "--clean",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove previous contents of output-dir before running",
    )
    return parser.parse_args()


def run_one(
    config: RunConfig,
    output_dir: Path,
    *,
    mixture_widths: tuple[int, ...],
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep, grid = run_convergence_experiment(config)
    csv_path, json_path = save_results(output_dir, sweep.results)
    raw_path = save_raw_results(output_dir, w2_by_width=sweep.w2_by_width)
    dual_path = save_dual_metrics(output_dir, {"by_width": sweep.metric_raw_by_width})
    save_run_config(output_dir, config)

    stack = build_experiment_stack(config)
    mixture_cfg = ThesisFigureConfig(
        seed=config.seed,
        mixture_widths=mixture_widths,
        panel_widths=mixture_widths,
        path_widths=(config.widths[0], config.widths[-1]),
    )
    mixture_path = save_mixture_marginals(
        output_dir,
        collect_mixture_marginal_data(
            grid=grid,
            network=stack.network,
            gp_model=stack.gp_model,
            covariance_estimator=stack.covariance_estimator,
            config=mixture_cfg,
        ),
    )

    return {
        "num_hidden_layers": config.num_hidden_layers,
        "results_csv": str(csv_path),
        "results_json": str(json_path),
        "raw_results_json": str(raw_path),
        "dual_metrics_json": str(dual_path),
        "mixture_marginals_json": str(mixture_path),
    }


def main() -> None:
    args = parse_args()
    out = args.output_dir
    mixture_widths = tuple(args.mixture_widths)

    if args.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    runs: dict[str, dict] = {}
    for num_layers in args.depths:
        config = RunConfig(
            widths=args.widths,
            replications=args.replications,
            n_paths=args.n_paths,
            grid_size=args.grid_size,
            x_min=-1.0,
            x_max=1.0,
            input_dim=1,
            activation="relu",
            c_w=1.0,
            c_b=0.1,
            num_hidden_layers=num_layers,
            kernel_mc=args.kernel_mc,
            seed=args.seed + 10 * num_layers,
            w2_averages=args.w2_averages,
            sliced_n_projections=args.sliced_projections,
            compute_analytical_w2=False,
            mixture_widths=list(mixture_widths),
        )
        runs[f"L{num_layers}"] = run_one(
            config,
            out / f"L{num_layers}",
            mixture_widths=mixture_widths,
        )

    summary = {
        "stage": "experiment",
        "activation": "relu",
        "estimator": "sliced_and_marginal_w2_raw",
        "depths": args.depths,
        "widths": args.widths,
        "mixture_widths": list(mixture_widths),
        "n_paths": args.n_paths,
        "sliced_n_projections": args.sliced_projections,
        "w2_averages": args.w2_averages,
        "replications": args.replications,
        "architectures": runs,
        "next_step": "python experiments/convergence_rate/visualize_mixture_study.py",
    }
    save_summary(out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
