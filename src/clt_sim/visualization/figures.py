"""Figure builders for W2 convergence and mixture marginal comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from clt_sim.stats.regression import loglog_slope
from clt_sim.visualization.style import COLORS, DEPTH_COLORS, apply_thesis_style


@dataclass(frozen=True)
class ConvergenceRow:
    width: float
    w2_mean: float
    w2_std: float
    w2_ci_low: float
    w2_ci_high: float
    w2_analytical_mean: float = float("nan")
    w2_analytical_ci_low: float = float("nan")
    w2_analytical_ci_high: float = float("nan")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def _plain_log_width_axis(ax: plt.Axes, widths: np.ndarray) -> None:
    """Log-scaled x-axis with integer width labels (no exponent notation)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ticks = sorted({int(w) for w in np.asarray(widths, dtype=float)})
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(round(x))}"))
    ax.xaxis.set_minor_locator(NullLocator())


DEFAULT_REFERENCE_SLOPES: tuple[tuple[float, str], ...] = (
    (-1 / 8, r"$n^{-1/8}$"),
    (-1 / 4, r"$n^{-1/4}$"),
    (-1 / 2, r"$n^{-1/2}$"),
)

REFERENCE_LINE_STYLE: tuple[tuple[str, str, float], ...] = (
    ("--", COLORS["diag"], 1.3),
    ("-.", COLORS["gp"], 1.3),
    (":", COLORS["bound"], 1.6),
)


def plot_convergence_w2(
    rows: Sequence[ConvergenceRow],
    path: Path,
    *,
    reference_slopes: Sequence[tuple[float, str]] = DEFAULT_REFERENCE_SLOPES,
    title: str | None = None,
    gp_floor_by_width: dict[int, float] | None = None,
    show_reference_slopes: bool = True,
    show_slope_annotation: bool = False,
) -> float:
    """Log-log sliced W2 convergence with optional CI band and reference slopes."""
    apply_thesis_style()
    widths = np.array([r.width for r in rows], dtype=float)
    w2 = np.array([r.w2_mean for r in rows], dtype=float)
    low = np.maximum(np.array([r.w2_ci_low for r in rows]), 1e-14)
    high = np.maximum(np.array([r.w2_ci_high for r in rows]), 1e-14)

    slope = loglog_slope(widths, np.maximum(w2, 1e-14))

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.loglog(widths, w2, "o-", color=COLORS["network"], label=r"Sliced $W_2$", zorder=3)
    ax.fill_between(widths, low, high, color=COLORS["network"], alpha=0.16, zorder=2)

    if gp_floor_by_width:
        floor = np.array([gp_floor_by_width.get(int(w), float("nan")) for w in widths], dtype=float)
        if np.any(np.isfinite(floor) & (floor > 0)):
            ax.loglog(
                widths,
                floor,
                "--",
                color=COLORS["ref"],
                lw=1.4,
                label=r"GP floor",
                zorder=1,
            )

    if show_reference_slopes:
        w0 = float(w2[0])
        n0 = float(widths[0])
        for (ref_slope, ref_label), (ls, color, lw) in zip(
            reference_slopes, REFERENCE_LINE_STYLE
        ):
            ref = w0 * (widths / n0) ** ref_slope
            ax.loglog(widths, ref, ls, color=color, lw=lw, label=ref_label, zorder=1)

    _plain_log_width_axis(ax, widths)
    ax.set_xlabel(r"Hidden width $n$")
    ax.set_ylabel(r"Sliced $W_2$ (network vs GP)")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.95, edgecolor="#DDDDDD")
    if show_slope_annotation:
        ax.text(
            0.03,
            0.03,
            rf"fitted slope $\approx {slope:.3f}$",
            transform=ax.transAxes,
            fontsize=9,
            va="bottom",
        )
    _save(fig, path)
    return slope


def plot_architecture_comparison(
    series: dict[str, Sequence[ConvergenceRow]],
    path: Path,
    *,
    reference_slopes: dict[str, float] | None = None,
    use_analytical: bool = False,
    show_reference_slopes: bool = False,
) -> dict[str, float]:
    """Overlay sliced W2 convergence for multiple depths on one plot."""
    apply_thesis_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    slopes: dict[str, float] = {}
    all_widths: list[float] = []

    for i, (label, rows) in enumerate(series.items()):
        color = DEPTH_COLORS[i % len(DEPTH_COLORS)]
        widths = np.array([r.width for r in rows], dtype=float)
        all_widths.extend(widths.tolist())
        if use_analytical:
            w2 = np.maximum(np.array([r.w2_analytical_mean for r in rows]), 1e-14)
            low = np.maximum(np.array([r.w2_analytical_ci_low for r in rows]), 1e-14)
            high = np.maximum(np.array([r.w2_analytical_ci_high for r in rows]), 1e-14)
        else:
            w2 = np.maximum(np.array([r.w2_mean for r in rows]), 1e-14)
            low = np.maximum(np.array([r.w2_ci_low for r in rows]), 1e-14)
            high = np.maximum(np.array([r.w2_ci_high for r in rows]), 1e-14)
        slope = loglog_slope(widths, w2)
        slopes[label] = slope

        ax.loglog(widths, w2, "o-", color=color, label=label, zorder=3)
        ax.fill_between(widths, low, high, color=color, alpha=0.14, zorder=2)

        if show_reference_slopes and reference_slopes and label in reference_slopes:
            ref_slope = reference_slopes[label]
            ref = w2[-1] * (widths / widths[-1]) ** ref_slope
            ax.loglog(
                widths,
                ref,
                "--",
                color=color,
                alpha=0.45,
                lw=1.0,
                zorder=1,
            )

    if all_widths:
        _plain_log_width_axis(ax, np.array(all_widths))
    ax.set_xlabel(r"Hidden width $n$")
    ax.set_ylabel(r"Sliced $W_2$ (network vs GP)")
    ax.legend(loc="upper right", framealpha=0.95, edgecolor="#DDDDDD")
    _save(fig, path)
    return slopes


def plot_mixture_marginal_panel(
    *,
    mixture_by_width: dict[int, dict],
    x_point: float,
    path: Path,
) -> None:
    """Conditional Gaussian slices vs the limiting GP marginal at a fixed input."""
    from scipy.stats import norm

    apply_thesis_style()
    widths = sorted(mixture_by_width.keys())
    ncols = len(widths)
    fig, axes = plt.subplots(1, ncols, figsize=(3.8 * ncols, 3.6), squeeze=False)

    for ax, width in zip(axes[0], widths):
        data = mixture_by_width[width]
        limit_var = max(float(data["limit_var"]), 1e-12)
        slice_vars = [max(float(v), 1e-12) for v in data["slice_vars"]]

        scale = np.sqrt(max(limit_var, max(slice_vars)))
        t = np.linspace(-4.0 * scale, 4.0 * scale, 400)
        limit_pdf = norm.pdf(t, scale=np.sqrt(limit_var))

        for var in slice_vars:
            ax.plot(
                t,
                norm.pdf(t, scale=np.sqrt(var)),
                color=COLORS["slice"],
                alpha=0.42,
                lw=1.1,
            )
        ax.plot(
            t,
            limit_pdf,
            color=COLORS["limit"],
            lw=2.6,
            label=r"Limit $N(0, K_{xx})$",
        )
        ax.set_title(rf"$n={width}$", pad=8)
        ax.set_xlabel(r"Output $f(x)$")
        if width == widths[0]:
            ax.set_ylabel("density")

    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(
        handles
        + [plt.Line2D([0], [0], color=COLORS["slice"], alpha=0.55, lw=1.4)],
        labels + [r"Conditional $N(0,\Sigma_{n,xx})$"],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.08),
        fontsize=12,
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, path)
