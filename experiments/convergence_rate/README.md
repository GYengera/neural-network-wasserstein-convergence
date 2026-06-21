# Convergence rate experiment

See the [repository README](../../README.md) for install and usage.

## Scripts

- `run_mixture_study.py` — width sweep + mixture marginal data collection
- `visualize_mixture_study.py` — figures from saved JSON

## Outputs (per depth)

- `results.json` — aggregated sliced W₂ by width
- `dual_metrics.json` — sliced and marginal W₂ (raw + GP floor)
- `mixture_marginals.json` — data for mixture panel replotting
- `figures/convergence_w2.{pdf,png}`
- `figures/mixture_vs_limit_marginals.{pdf,png}`

Comparison overlay: `output/comparison/figures/w2_depth_overlay.{pdf,png}`.
