"""Experiment runner for width-wise convergence estimation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from clt_sim.distances.w2 import MarginalW2Distance, SlicedW2Distance
from clt_sim.interfaces import (
    ExperimentResult,
    ExperimentRunner,
    GaussianProcessModel,
    NeuralNetworkProcess,
)
from clt_sim.stats.regression import normal_ci


@dataclass(frozen=True)
class ExperimentConfig:
    widths: list[int]
    replications: int
    n_paths: int
    base_seed: int = 0
    w2_averages: int = 1
    sliced_n_projections: int = 1024


@dataclass(frozen=True)
class WidthSweepOutput:
    results: list[ExperimentResult]
    w2_by_width: dict[int, list[float]]
    metric_raw_by_width: dict[int, dict[str, list[float]]]


@dataclass
class WidthSweepExperimentRunner(ExperimentRunner):
    network: NeuralNetworkProcess
    gp_model: GaussianProcessModel
    grid: np.ndarray
    config: ExperimentConfig

    def run_with_raw(self) -> WidthSweepOutput:
        if self.config.replications <= 0:
            raise ValueError("replications must be positive")
        if self.config.n_paths <= 0:
            raise ValueError("n_paths must be positive")

        metric_sliced = SlicedW2Distance(n_projections=self.config.sliced_n_projections)
        metric_marginal = MarginalW2Distance()
        results: list[ExperimentResult] = []
        w2_by_width: dict[int, list[float]] = {}
        metric_raw_by_width: dict[int, dict[str, list[float]]] = {}

        for width in self.config.widths:
            sliced_values: list[float] = []
            marginal_values: list[float] = []
            metric_raw_by_width[width] = {
                "sliced_raw": [],
                "sliced_floor_gp": [],
                "sliced_debiased": [],
                "marginal_raw": [],
                "marginal_floor_gp": [],
                "marginal_debiased": [],
            }

            for rep in range(self.config.replications):
                seed_root = self.config.base_seed + 10_000 * width + rep
                sliced_rep = 0.0
                marginal_rep = 0.0
                sliced_raw_rep = 0.0
                sliced_floor_rep = 0.0
                marginal_raw_rep = 0.0
                marginal_floor_rep = 0.0
                for avg in range(self.config.w2_averages):
                    pair_seed = seed_root + 1_000 * avg
                    net = self.network.sample_paths(
                        width=width,
                        grid=self.grid,
                        n_paths=self.config.n_paths,
                        seed=pair_seed + 1,
                    )
                    gp = self.gp_model.sample_paths(
                        grid=self.grid,
                        n_paths=self.config.n_paths,
                        seed=pair_seed + 2,
                    )
                    gp_ref = self.gp_model.sample_paths(
                        grid=self.grid,
                        n_paths=self.config.n_paths,
                        seed=pair_seed + 3,
                    )

                    sliced_raw = metric_sliced.estimate_with_seed(
                        net.values,
                        gp.values,
                        seed=pair_seed + 4,
                    )
                    sliced_floor = metric_sliced.estimate_with_seed(
                        gp.values,
                        gp_ref.values,
                        seed=pair_seed + 5,
                    )
                    marginal_raw = metric_marginal.estimate(net.values, gp.values)
                    marginal_floor = metric_marginal.estimate(gp.values, gp_ref.values)

                    sliced_rep += sliced_raw
                    marginal_rep += marginal_raw
                    sliced_raw_rep += sliced_raw
                    sliced_floor_rep += sliced_floor
                    marginal_raw_rep += marginal_raw
                    marginal_floor_rep += marginal_floor

                sliced_rep /= self.config.w2_averages
                marginal_rep /= self.config.w2_averages
                sliced_raw_rep /= self.config.w2_averages
                sliced_floor_rep /= self.config.w2_averages
                marginal_raw_rep /= self.config.w2_averages
                marginal_floor_rep /= self.config.w2_averages
                sliced_debiased_rep = float(
                    np.sqrt(max(0.0, sliced_raw_rep**2 - sliced_floor_rep**2))
                )
                marginal_debiased_rep = float(
                    np.sqrt(max(0.0, marginal_raw_rep**2 - marginal_floor_rep**2))
                )
                sliced_values.append(sliced_rep)
                marginal_values.append(marginal_rep)
                metric_raw_by_width[width]["sliced_raw"].append(float(sliced_raw_rep))
                metric_raw_by_width[width]["sliced_floor_gp"].append(float(sliced_floor_rep))
                metric_raw_by_width[width]["sliced_debiased"].append(sliced_debiased_rep)
                metric_raw_by_width[width]["marginal_raw"].append(float(marginal_raw_rep))
                metric_raw_by_width[width]["marginal_floor_gp"].append(float(marginal_floor_rep))
                metric_raw_by_width[width]["marginal_debiased"].append(marginal_debiased_rep)

            w2_by_width[width] = sliced_values
            sliced_ci = normal_ci(np.asarray(sliced_values, dtype=float))
            marginal_ci = normal_ci(np.asarray(marginal_values, dtype=float))
            results.append(
                ExperimentResult(
                    width=width,
                    w2_mean=sliced_ci.mean,
                    w2_std=sliced_ci.std,
                    w2_ci_low=max(0.0, sliced_ci.low),
                    w2_ci_high=max(0.0, sliced_ci.high),
                    w2_analytical_mean=float("nan"),
                    w2_analytical_std=float("nan"),
                    w2_analytical_ci_low=float("nan"),
                    w2_analytical_ci_high=float("nan"),
                    a_n_mean=float("nan"),
                    b_n_mean=float("nan"),
                    proxy_bound_mean=float("nan"),
                    marginal_w2_mean=marginal_ci.mean,
                    marginal_w2_std=marginal_ci.std,
                    marginal_w2_ci_low=max(0.0, marginal_ci.low),
                    marginal_w2_ci_high=max(0.0, marginal_ci.high),
                )
            )

        return WidthSweepOutput(
            results=results,
            w2_by_width=w2_by_width,
            metric_raw_by_width=metric_raw_by_width,
        )

    def run(self) -> list[ExperimentResult]:
        return self.run_with_raw().results
