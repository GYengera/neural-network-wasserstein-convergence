from __future__ import annotations

from pathlib import Path

import numpy as np

from clt_sim.interfaces import ExperimentResult
from clt_sim.visualization.figures import ConvergenceRow, plot_convergence_w2


def test_plot_convergence_writes_pdf(tmp_path: Path) -> None:
    rows = [
        ConvergenceRow(
            width=16.0,
            w2_mean=0.5,
            w2_std=0.05,
            w2_ci_low=0.45,
            w2_ci_high=0.55,
        ),
        ConvergenceRow(
            width=64.0,
            w2_mean=0.3,
            w2_std=0.04,
            w2_ci_low=0.26,
            w2_ci_high=0.34,
        ),
    ]
    slope = plot_convergence_w2(rows, tmp_path / "conv")
    assert (tmp_path / "conv.pdf").exists()
    assert (tmp_path / "conv.png").exists()
    assert slope < 0
