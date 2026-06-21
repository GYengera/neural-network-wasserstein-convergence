"""Load and save experiment outputs (no plotting)."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from clt_sim.interfaces import ExperimentResult


RESULTS_CSV = "results.csv"
RESULTS_JSON = "results.json"
RAW_RESULTS_JSON = "raw_results.json"
DUAL_METRICS_JSON = "dual_metrics.json"
MIXTURE_MARGINALS_JSON = "mixture_marginals.json"
RUN_CONFIG_JSON = "run_config.json"
SUMMARY_JSON = "summary.json"


@dataclass(frozen=True)
class RunConfig:
    """Hyperparameters needed to reproduce or visualize an experiment run."""

    widths: list[int]
    replications: int
    n_paths: int
    grid_size: int
    x_min: float
    x_max: float
    input_dim: int
    activation: str
    c_w: float
    c_b: float
    num_hidden_layers: int
    kernel_mc: int
    seed: int
    w2_averages: int = 1
    sliced_n_projections: int = 200
    compute_analytical_w2: bool = False
    mixture_widths: list[int] | None = None

    @property
    def depth(self) -> int:
        """Limiting GP kernel depth (num_hidden_layers + 1)."""
        return self.num_hidden_layers + 1


def results_to_rows(results: list[ExperimentResult]) -> list[dict[str, float]]:
    return [
        {
            "width": float(r.width),
            "w2_mean": r.w2_mean,
            "w2_std": r.w2_std,
            "w2_ci_low": r.w2_ci_low,
            "w2_ci_high": r.w2_ci_high,
            "w2_analytical_mean": r.w2_analytical_mean,
            "w2_analytical_std": r.w2_analytical_std,
            "w2_analytical_ci_low": r.w2_analytical_ci_low,
            "w2_analytical_ci_high": r.w2_analytical_ci_high,
            "a_n_mean": r.a_n_mean,
            "b_n_mean": r.b_n_mean,
            "proxy_bound_mean": r.proxy_bound_mean,
            "marginal_w2_mean": r.marginal_w2_mean,
            "marginal_w2_std": r.marginal_w2_std,
            "marginal_w2_ci_low": r.marginal_w2_ci_low,
            "marginal_w2_ci_high": r.marginal_w2_ci_high,
        }
        for r in results
    ]


def rows_to_results(rows: list[dict[str, Any]]) -> list[ExperimentResult]:
    return [
        ExperimentResult(
            width=int(r["width"]),
            w2_mean=float(r["w2_mean"]),
            w2_std=float(r["w2_std"]),
            w2_ci_low=float(r["w2_ci_low"]),
            w2_ci_high=float(r["w2_ci_high"]),
            w2_analytical_mean=float(r.get("w2_analytical_mean", float("nan"))),
            w2_analytical_std=float(r.get("w2_analytical_std", float("nan"))),
            w2_analytical_ci_low=float(r.get("w2_analytical_ci_low", float("nan"))),
            w2_analytical_ci_high=float(r.get("w2_analytical_ci_high", float("nan"))),
            a_n_mean=float(r["a_n_mean"]),
            b_n_mean=float(r["b_n_mean"]),
            proxy_bound_mean=float(r["proxy_bound_mean"]),
            marginal_w2_mean=float(r.get("marginal_w2_mean", float("nan"))),
            marginal_w2_std=float(r.get("marginal_w2_std", float("nan"))),
            marginal_w2_ci_low=float(r.get("marginal_w2_ci_low", float("nan"))),
            marginal_w2_ci_high=float(r.get("marginal_w2_ci_high", float("nan"))),
        )
        for r in rows
    ]


def save_raw_results(output_dir: Path, *, w2_by_width: dict[int, list[float]]) -> Path:
    """Persist per-replication W2 values for replotting without re-running."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / RAW_RESULTS_JSON
    payload = {
        "w2_by_width": {str(width): values for width, values in w2_by_width.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_raw_results(output_dir: Path) -> dict[int, list[float]]:
    path = output_dir / RAW_RESULTS_JSON
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(width): list(values) for width, values in raw["w2_by_width"].items()}


def save_dual_metrics(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Persist raw per-width values for sliced and marginal (raw/floor/debiased)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / DUAL_METRICS_JSON

    def _jsonify(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {str(k): _jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonify(v) for v in obj]
        return obj

    path.write_text(json.dumps(_jsonify(payload), indent=2), encoding="utf-8")
    return path


def save_mixture_marginals(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Persist mixture-vs-limit marginal samples used for qualitative figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / MIXTURE_MARGINALS_JSON

    def _jsonify(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {str(k): _jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonify(v) for v in obj]
        return obj

    path.write_text(json.dumps(_jsonify(payload), indent=2), encoding="utf-8")
    return path


def load_mixture_marginals(output_dir: Path) -> dict[str, Any]:
    path = output_dir / MIXTURE_MARGINALS_JSON
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_dual_metrics(output_dir: Path) -> dict[str, Any]:
    path = output_dir / DUAL_METRICS_JSON
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def dual_metric_floor_means(output_dir: Path) -> dict[int, float]:
    """Mean GP self-distance floor per width from saved dual metrics."""
    by_width = load_dual_metrics(output_dir)["by_width"]
    return {
        int(width): float(np.mean(values["sliced_floor_gp"]))
        for width, values in by_width.items()
    }


def dual_metric_marginal_floor_means(output_dir: Path) -> dict[int, float]:
    """Mean marginal GP floor per width from saved dual metrics."""
    by_width = load_dual_metrics(output_dir)["by_width"]
    return {
        int(width): float(np.mean(values["marginal_floor_gp"]))
        for width, values in by_width.items()
    }


def dual_metric_series(output_dir: Path) -> dict[str, dict[int, float]]:
    """Per-width mean values for all dual-metric components."""
    by_width = load_dual_metrics(output_dir)["by_width"]
    keys = (
        "sliced_raw",
        "sliced_floor_gp",
        "marginal_raw",
        "marginal_floor_gp",
    )
    out: dict[str, dict[int, float]] = {k: {} for k in keys}
    for width, values in by_width.items():
        w = int(width)
        for k in keys:
            out[k][w] = float(np.mean(values[k]))
    return out


def save_results(output_dir: Path, results: list[ExperimentResult]) -> tuple[Path, Path]:
    """Write ``results.csv`` and ``results.json`` under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = results_to_rows(results)
    csv_path = output_dir / RESULTS_CSV
    json_path = output_dir / RESULTS_JSON

    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return csv_path, json_path


def load_results(output_dir: Path) -> list[ExperimentResult]:
    """Load results from ``results.json`` in ``output_dir``."""
    json_path = output_dir / RESULTS_JSON
    if not json_path.exists():
        raise FileNotFoundError(f"Missing {json_path}")
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return rows_to_results(raw)


def save_run_config(output_dir: Path, config: RunConfig) -> Path:
    path = output_dir / RUN_CONFIG_JSON
    path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return path


def load_run_config(output_dir: Path) -> RunConfig:
    path = output_dir / RUN_CONFIG_JSON
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; re-run the experiment to create run_config.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "num_hidden_layers" not in data and "depth" in data:
        data["num_hidden_layers"] = int(data.pop("depth")) - 1
    data.pop("depth", None)
    data.setdefault("w2_averages", 1)
    data.setdefault("sliced_n_projections", 200)
    data.setdefault("compute_analytical_w2", False)
    data.setdefault("mixture_widths", None)
    # legacy keys from older runs
    data.pop("w2_pair_size", None)
    data.pop("w2_bootstrap", None)
    data.pop("w2_debias", None)
    data.pop("sinkhorn_reg", None)
    data.pop("sinkhorn_max_iter", None)
    data.pop("sinkhorn_device", None)
    return RunConfig(**data)


def save_summary(output_dir: Path, summary: dict[str, Any]) -> Path:
    path = output_dir / SUMMARY_JSON
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
