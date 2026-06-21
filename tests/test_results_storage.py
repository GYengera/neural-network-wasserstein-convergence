from __future__ import annotations

from pathlib import Path

from clt_sim.interfaces import ExperimentResult
from clt_sim.results import RunConfig, load_results, load_run_config, save_results, save_run_config


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    results = [
        ExperimentResult(
            width=16,
            w2_mean=0.5,
            w2_std=0.1,
            w2_ci_low=0.4,
            w2_ci_high=0.6,
            w2_analytical_mean=0.35,
            w2_analytical_std=0.05,
            w2_analytical_ci_low=0.3,
            w2_analytical_ci_high=0.4,
            a_n_mean=0.2,
            b_n_mean=0.3,
            proxy_bound_mean=0.4,
        )
    ]
    save_results(tmp_path, results)
    config = RunConfig(
        widths=[16],
        replications=2,
        n_paths=10,
        grid_size=11,
        x_min=-1.0,
        x_max=1.0,
        input_dim=1,
        activation="tanh",
        c_w=1.0,
        c_b=0.1,
        num_hidden_layers=2,
        kernel_mc=256,
        seed=7,
    )
    save_run_config(tmp_path, config)

    loaded = load_results(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].width == 16
    assert loaded[0].w2_mean == 0.5

    loaded_cfg = load_run_config(tmp_path)
    assert loaded_cfg.widths == [16]
    assert loaded_cfg.seed == 7
