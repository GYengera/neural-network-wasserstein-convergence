from __future__ import annotations

import numpy as np

from clt_sim.distances import SlicedW2Distance
from clt_sim.experiments import ExperimentConfig, WidthSweepExperimentRunner
from clt_sim.experiments.convergence import run_convergence_experiment
from clt_sim.gp import RecursiveKernelGaussianProcess
from clt_sim.kernels import RecursiveKernelBuilder
from clt_sim.networks import MultiHiddenLayerGaussianNet
from clt_sim.results import RunConfig


def test_sliced_w2_zero_for_identical_clouds() -> None:
    rng = np.random.default_rng(0)
    metric = SlicedW2Distance(n_projections=64)
    cloud = rng.normal(size=(40, 7))
    assert metric.estimate_with_seed(cloud, cloud, seed=1) == 0.0


def test_network_sampler_reproducible() -> None:
    net = MultiHiddenLayerGaussianNet(
        input_dim=1, num_hidden_layers=2, c_w=1.0, c_b=0.1, activation="tanh"
    )
    grid = np.linspace(-1.0, 1.0, 7)
    s1 = net.sample_paths(width=8, grid=grid, n_paths=3, seed=11).values
    s2 = net.sample_paths(width=8, grid=grid, n_paths=3, seed=11).values
    assert np.allclose(s1, s2)


def test_recursive_gp_covariance_is_symmetric_psd() -> None:
    builder = RecursiveKernelBuilder(input_dim=1, c_w=1.0, c_b=0.1, activation="tanh", n_mc=512, mc_seed=0)
    gp = RecursiveKernelGaussianProcess(kernel_builder=builder, depth=2)
    grid = np.linspace(-1.0, 1.0, 9)
    cov = gp.covariance(grid)
    assert np.allclose(cov, cov.T)
    eigvals = np.linalg.eigvalsh(cov)
    assert float(eigvals.min()) >= -1e-8


def test_runner_smoke() -> None:
    grid = np.linspace(-0.5, 0.5, 7)
    network = MultiHiddenLayerGaussianNet(input_dim=1, num_hidden_layers=2)
    builder = RecursiveKernelBuilder(input_dim=1, n_mc=512, mc_seed=123)
    gp_model = RecursiveKernelGaussianProcess(kernel_builder=builder, depth=2)
    runner = WidthSweepExperimentRunner(
        network=network,
        gp_model=gp_model,
        grid=grid,
        config=ExperimentConfig(
            widths=[4, 8],
            replications=1,
            n_paths=24,
            base_seed=7,
            w2_averages=1,
            sliced_n_projections=32,
        ),
    )
    result = runner.run()
    assert len(result) == 2
    assert all(r.w2_mean >= 0.0 for r in result)


def test_convergence_smoke_one_layer() -> None:
    config = RunConfig(
        widths=[4, 8],
        replications=2,
        n_paths=8,
        grid_size=7,
        x_min=-0.5,
        x_max=0.5,
        input_dim=1,
        activation="relu",
        c_w=1.0,
        c_b=0.1,
        num_hidden_layers=1,
        kernel_mc=256,
        seed=1,
    )
    results, grid = run_convergence_experiment(config)
    assert len(results.results) == 2
    assert grid.shape == (7,)


def test_convergence_smoke_two_layer() -> None:
    config = RunConfig(
        widths=[8, 16],
        replications=2,
        n_paths=12,
        grid_size=9,
        x_min=-1.0,
        x_max=1.0,
        input_dim=1,
        activation="relu",
        c_w=1.0,
        c_b=0.1,
        num_hidden_layers=2,
        kernel_mc=512,
        seed=3,
        w2_averages=2,
    )
    sweep, _ = run_convergence_experiment(config)
    assert len(sweep.results) == 2
