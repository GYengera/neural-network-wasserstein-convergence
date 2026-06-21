"""Matplotlib styling for thesis-ready figures."""

from __future__ import annotations

import matplotlib as mpl


def apply_thesis_style(*, font_size: float = 11.0, use_tex: bool = False) -> None:
    """Apply publication-oriented defaults (serif fonts, vector-friendly lines)."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "serif"],
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size + 1,
            "legend.fontsize": font_size - 1,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "lines.linewidth": 1.8,
            "lines.markersize": 6.5,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": ":",
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "text.usetex": use_tex,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# Okabe–Ito inspired, tuned for thesis print
COLORS = {
    "network": "#0072B2",
    "gp": "#D55E00",
    "limit": "#009E73",
    "slice": "#7856A9",
    "bound": "#CC79A7",
    "diag": "#E69F00",
    "ref": "#BBBBBB",
}

# Depth overlay palette (L=1, L=2, L=4)
DEPTH_COLORS = ("#0072B2", "#D55E00", "#7856A9")
