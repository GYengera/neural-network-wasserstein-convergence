from .figures import (
    ConvergenceRow,
    plot_architecture_comparison,
    plot_convergence_w2,
    plot_mixture_marginal_panel,
)
from .pipeline import run_visualization
from .report import ThesisFigureConfig, collect_mixture_marginal_data, mixture_payload_to_by_width
from .style import COLORS, apply_thesis_style

__all__ = [
    "COLORS",
    "ConvergenceRow",
    "ThesisFigureConfig",
    "apply_thesis_style",
    "collect_mixture_marginal_data",
    "mixture_payload_to_by_width",
    "plot_architecture_comparison",
    "plot_convergence_w2",
    "plot_mixture_marginal_panel",
    "run_visualization",
]
