#!/usr/bin/env python3
"""Time vs trainable parameters for several datasets, colour = test quality.

Reads the sweep results under ``param_time_plots_runs`` and produces a
multi-panel figure with one panel per dataset.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = PROJECT_ROOT / "param_time_plots_runs"
IMAGES_DIR = Path(__file__).resolve().parent / "images"

DATASET_TASKS = {
    "abalone": "regression",
    "obesity": "regression",
    "winequalityc": "classification",
    "car_evaluation": "classification",
}
MODEL_CONFIGS = {"cpda": "CPD", "mpo2": "MPS", "lmpo2": "LMPO2", "mmpo2": "MMPO2"}
TRAINERS = {"ntn": "N", "gtn": "G"}
MODEL_MARKERS = {"CPD": "o", "MPS": "s", "LMPO2": "^", "MMPO2": "D"}
MODEL_COLORS = {
    "CPD": "#1f77b4",
    "MPS": "#e07b00",
    "LMPO2": "#2ca02c",
    "MMPO2": "#9467bd",
}
RUN_RE = re.compile(r"^L(\d+)_R(\d+)_seed(\d+)$")


def load_points():
    points = []
    for results in sorted(RESULTS_ROOT.glob("*/*/*/L*_R*_seed*/results.json")):
        run_dir = results.parent
        trainer = run_dir.parents[2].name
        dataset = run_dir.parents[1].name
        model_cfg = run_dir.parents[0].name
        match = RUN_RE.match(run_dir.name)
        if match is None:
            continue
        if dataset not in DATASET_TASKS:
            continue
        if model_cfg not in MODEL_CONFIGS or trainer not in TRAINERS:
            continue
        try:
            with open(results) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if not data.get("success"):
            continue
        quality = data.get("test_quality")
        if quality is None:
            continue
        n_params = data.get("n_parameters")
        total_time = data.get("total_time")
        if n_params is None or total_time is None:
            continue
        L, R, seed = (int(v) for v in match.groups())
        points.append(
            {
                "dataset": dataset,
                "task": DATASET_TASKS[dataset],
                "model": MODEL_CONFIGS[model_cfg],
                "trainer": TRAINERS[trainer],
                "L": L,
                "R": R,
                "seed": seed,
                "n_parameters": int(n_params),
                "quality": float(quality),
                "time": float(total_time),
            }
        )
    return points


def aggregate(points):
    buckets = {}
    for p in points:
        key = (p["dataset"], p["model"], p["trainer"], p["L"], p["R"])
        buckets.setdefault(key, []).append(p)
    out = {}
    for key, vals in buckets.items():
        q = [v["quality"] for v in vals]
        t = [v["time"] for v in vals]
        n = [v["n_parameters"] for v in vals]
        out[key] = {
            "quality": float(np.mean(q)),
            "time": float(np.mean(t)),
            "n_parameters": int(np.median(n)),
            "task": vals[0]["task"],
        }
    return out


def render(points, agg, mode: str, output: Path) -> None:
    datasets = list(DATASET_TASKS)
    ncols = 2
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0 * ncols, 5.2 * nrows))
    axes = axes.ravel()

    dataset_norms = {}
    for ds in datasets:
        vals = [p["quality"] for p in points if p["dataset"] == ds]
        lo = max(0.0, min(vals) - 0.02)
        hi = min(1.0, max(vals) + 0.02)
        if hi <= lo:
            hi = lo + 0.01
        dataset_norms[ds] = Normalize(vmin=lo, vmax=hi)
    if mode == "quality":
        cmap = plt.get_cmap("Blues")

    for ax, dataset in zip(axes, datasets):
        norm = dataset_norms[dataset]
        ds_points = [p for p in points if p["dataset"] == dataset]
        l_values = sorted({p["L"] for p in ds_points})
        r_values = sorted({p["R"] for p in ds_points})
        for model in MODEL_MARKERS:
            for trainer in TRAINERS.values():
                for L in l_values:
                    for R in r_values:
                        rec = agg.get((dataset, model, trainer, L, R))
                        if rec is None:
                            continue
                        if mode == "quality":
                            color = cmap(norm(rec["quality"]))
                        else:
                            base = np.asarray(to_rgb(MODEL_COLORS[model]))
                            # Lighter for lower accuracy; full model colour
                            # for the best accuracy.
                            frac = float(norm(rec["quality"]))
                            lightness = 0.75 * (1.0 - frac)
                            color = base * (1.0 - lightness) + lightness
                        ax.scatter(
                            rec["time"],
                            rec["n_parameters"],
                            s=75,
                            marker=MODEL_MARKERS[model],
                            facecolors=color if trainer == "N" else "none",
                            edgecolors=color,
                            linewidths=1.6,
                            alpha=0.95,
                            zorder=3,
                        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training time (s)")
        ax.set_ylabel("Trainable parameters")
        ax.set_title(f"{dataset} ({DATASET_TASKS[dataset]})")
        ax.grid(True, alpha=0.3)

    for ax in axes[len(datasets) :]:
        ax.axis("off")

    fig.subplots_adjust(
        left=0.06, right=0.98, top=0.88, bottom=0.10, wspace=0.28, hspace=0.35
    )

    model_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color=MODEL_COLORS[model] if mode == "model" else "0.3",
            linestyle="none",
            markersize=8,
            label=model,
        )
        for model, marker in MODEL_MARKERS.items()
    ]
    trainer_handles = [
        Line2D(
            [0], [0], marker="o", color="0.3", markerfacecolor="0.3",
            linestyle="none", markersize=8, label="N (filled)",
        ),
        Line2D(
            [0], [0], marker="o", color="0.3", markerfacecolor="none",
            markeredgewidth=1.5, linestyle="none", markersize=8,
            label="G (hollow)",
        ),
    ]
    fig.legend(
        handles=model_handles + trainer_handles,
        loc="upper center",
        ncol=len(model_handles) + len(trainer_handles),
        fontsize=8,
        bbox_to_anchor=(0.47, 0.945),
        frameon=False,
    )
    subtitles = {
        "quality": "Training time vs trainable parameters (colour = test quality)",
        "model": (
            "Training time vs trainable parameters "
            "(colour = model, lighter = lower accuracy)"
        ),
    }
    fig.suptitle(subtitles[mode], fontsize=12, y=0.995)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")
    print(f"Saved: {output.with_suffix('.png')}")


def main():
    points = load_points()
    if not points:
        raise SystemExit("No results found.")
    agg = aggregate(points)
    render(
        points,
        agg,
        "quality",
        IMAGES_DIR / "time_vs_params_quality_all_datasets.pdf",
    )
    render(
        points,
        agg,
        "model",
        IMAGES_DIR / "time_vs_params_models_all_datasets.pdf",
    )


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
