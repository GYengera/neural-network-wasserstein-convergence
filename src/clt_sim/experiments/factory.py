"""Build experiment components from run configuration."""

from __future__ import annotations

from dataclasses import dataclass

from clt_sim.covariance import MultiLayerEmpiricalCovariance
from clt_sim.interfaces import CovarianceEstimator, GaussianProcessModel, NeuralNetworkProcess
from clt_sim.kernels import RecursiveKernelBuilder
from clt_sim.gp import RecursiveKernelGaussianProcess
from clt_sim.networks import MultiHiddenLayerGaussianNet
from clt_sim.results import RunConfig


@dataclass(frozen=True)
class ExperimentStack:
    network: NeuralNetworkProcess
    gp_model: GaussianProcessModel
    covariance_estimator: CovarianceEstimator
    kernel_depth: int
    architecture: str


def gp_depth(num_hidden_layers: int) -> int:
    """Limiting kernel depth at the network output (num_hidden_layers + 1)."""
    if num_hidden_layers < 1:
        raise ValueError("num_hidden_layers must be >= 1")
    return num_hidden_layers + 1


def architecture_label(num_hidden_layers: int) -> str:
    return f"{num_hidden_layers}_hidden_layer"


def build_experiment_stack(config: RunConfig) -> ExperimentStack:
    common = dict(
        input_dim=config.input_dim,
        c_w=config.c_w,
        c_b=config.c_b,
        activation=config.activation,
    )
    kernel_builder = RecursiveKernelBuilder(
        **common,
        n_mc=config.kernel_mc,
        mc_seed=config.seed,
    )
    depth = gp_depth(config.num_hidden_layers)
    layer_kw = dict(num_hidden_layers=config.num_hidden_layers, **common)

    return ExperimentStack(
        network=MultiHiddenLayerGaussianNet(**layer_kw),
        gp_model=RecursiveKernelGaussianProcess(kernel_builder=kernel_builder, depth=depth),
        covariance_estimator=MultiLayerEmpiricalCovariance(**layer_kw),
        kernel_depth=depth,
        architecture=architecture_label(config.num_hidden_layers),
    )
