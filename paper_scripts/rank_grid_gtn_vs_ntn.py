#!/usr/bin/env python3
"""Rank ablation grid: models in rows, datasets in columns.

Reads the GPU rank sweeps (the MPS sweep plus the CPD / MMPO2 / LMPO2 job in
``submit_missing/submit_rank_cpd_mmpo2_lmpo2.sh``) and draws one panel per
(model, dataset) pair:

  * filled point  = N (Newton / NTN)
  * hollow point  = G (Gradient / GTN)
  * marker shape  = model (square MPS, circle CPD, triangle MMPO2, star LMPO2)
  * the two points for the same rank are joined by a line
  * green line    = N is faster than G (smaller training time)
  * red line      = G is faster than N

Usage:

    python paper_scripts/rank_grid_gtn_vs_ntn.py
    python paper_scripts/rank_grid_gtn_vs_ntn.py --layout models-columns
    python paper_scripts/rank_grid_gtn_vs_ntn.py --models CPD,MMPO2,LMPO2
    python paper_scripts/rank_grid_gtn_vs_ntn.py --time-metric total

Results are read from
``param_time_plots_runs_gpu/{trainer}/{dataset}/{model}/L{L}_R{R}_seed{seed}``.
CPD is run with ``bond_dim = R**2`` (see the submission script); its
``R**2`` results are matched against the directory rank ``R``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

import mps_rank_gtn_vs_ntn as mps

IMAGES_DIR = Path(__file__).resolve().parent / "images" / "rank_grid"

OUTPUT_STEM = "rank_grid_gtn_vs_ntn"

# Display model -> (Hydra model cfg, row label)
MODELS = {
    "MPS": ("mpo2", "MPS (MPO2)"),
    "CPD": ("cpda", "CPD"),
    "MMPO2": ("mmpo2", "MMPO2"),
    "LMPO2": ("lmpo2", "LMPO2"),
}

# Distinct marker per model (shared by its N and G points).
MODEL_MARKERS = {"MPS": "s", "CPD": "o", "MMPO2": "^", "LMPO2": "*"}

# Dataset -> (task, display title) used in the column titles.
DATASETS = {
    "abalone": ("regression", "Abalone"),
    "car_evaluation": ("classification", "Car Evaluation"),
}

DATASET_ABBR = {"abalone": "AB", "car_evaluation": "CE"}


def _dataset_heading(dataset: str) -> str:
    """Section title, e.g. 'Abalone (AB) - Regression'."""
    task, title = DATASETS[dataset]
    return f"{title} ({DATASET_ABBR[dataset]}) - {task.capitalize()}"

TRAINERS = ["ntn", "gtn"]

L_VALUE = 3
RANKS = list(range(2, 50, 2))
SEEDS = [42, 10090, 32874]

METRIC_SUFFIX = {"best": "time_to_best", "total": "total_time"}
XLABEL = "Time (s)"
METRIC_TITLE = {
    "best": "time to best validation quality",
    "total": "total training time up to early stopping",
}

MARKER_SIZE = 52
LINE_WIDTH = 1.8

# Only these reduction factors are accepted for LMPO2 panels (the sweep fixes
# 0.5). Set to None to accept every reduction factor found on disk.
LMPO2_REDUCTION_FACTOR = 0.5


def _parse_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_int_list(text: str) -> list[int]:
    return [int(part) for part in _parse_list(text)]


def _load_results(job: mps.Job) -> dict | None:
    results = job.output_dir / "results.json"
    if not results.exists():
        return None
    try:
        with open(results) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _model_cfg_ok(data: dict, model_cfg: str, rank: int) -> bool:
    """Reject runs that do not belong to this model's rank definition."""
    model = (data.get("config") or {}).get("model") or {}
    stored_bond = model.get("bond_dim")
    if model_cfg == "cpda":
        # CPD sweep uses bond_dim = R**2; older rank=R results are ignored.
        return stored_bond is not None and int(stored_bond) == rank * rank
    if model_cfg == "lmpo2" and LMPO2_REDUCTION_FACTOR is not None:
        rf = model.get("reduction_factor")
        if rf is not None and abs(float(rf) - LMPO2_REDUCTION_FACTOR) > 1e-9:
            return False
    return True


def load_aggregate(
    model_cfg: str,
    dataset: str,
    ranks: list[int],
    seeds: list[int],
    time_metric: str,
) -> dict[tuple[str, int], dict]:
    buckets: dict[tuple[str, int], list[dict]] = {}
    for trainer in TRAINERS:
        for rank in ranks:
            for seed in seeds:
                job = mps.Job(
                    trainer=trainer,
                    dataset=dataset,
                    model_cfg=model_cfg,
                    L=L_VALUE,
                    R=rank,
                    seed=seed,
                )
                rec = mps._load_seed(job)
                if rec is None:
                    continue
                data = _load_results(job)
                if data is None or not _model_cfg_ok(data, model_cfg, rank):
                    continue
                if time_metric == "total" and not rec["completed"]:
                    continue
                buckets.setdefault((trainer, rank), []).append(rec)

    agg: dict[tuple[str, int], dict] = {}
    for key, values in buckets.items():
        times = [
            v["time_to_best"] if time_metric == "best" else v["total_time"]
            for v in values
        ]
        agg[key] = {
            "time_mean": float(np.mean(times)),
            "n_parameters": int(statistics.median(v["n_parameters"] for v in values)),
            "n_seeds": len(values),
        }
    return agg


def _label_ticks(ax):
    """Label a handful of 1/2/5 log ticks inside the visible x range."""
    ax.autoscale_view()
    lo, hi = ax.get_xlim()
    if lo <= 0 or hi <= 0 or hi <= lo:
        return
    span = np.log10(hi) - np.log10(lo)
    subs = (1.0, 2.0, 5.0) if span <= 1.6 else (1.0,)
    ticks = [
        m * 10.0 ** e
        for e in range(-9, 10)
        for m in subs
        if lo <= m * 10.0 ** e <= hi
    ]
    if len(ticks) < 2:
        ticks = [
            m * 10.0 ** e
            for e in range(-9, 10)
            for m in (1.0, 2.0, 5.0)
            if lo <= m * 10.0 ** e <= hi
        ]
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])


def _draw_panel(ax, agg, ranks, time_metric, marker):
    plotted = 0
    # Scatter area in points**2; stars look smaller at equal area.
    size = MARKER_SIZE * (1.8 if marker == "*" else 1.0)
    for rank in ranks:
        n = agg.get(("ntn", rank))
        g = agg.get(("gtn", rank))
        # Only plot ranks where both trainers have results, so extra runs
        # never show up as an unpaired point.
        if n is None or g is None:
            continue

        line_color = (
            mps.FASTER_N_COLOR
            if n["time_mean"] < g["time_mean"]
            else mps.FASTER_G_COLOR
        )
        ax.plot(
            [n["time_mean"], g["time_mean"]],
            [n["n_parameters"], g["n_parameters"]],
            color=line_color,
            linewidth=LINE_WIDTH,
            alpha=0.85,
            zorder=1,
            solid_capstyle="round",
        )
        ax.scatter(
            n["time_mean"],
            n["n_parameters"],
            s=size,
            marker=marker,
            facecolors=mps.N_COLOR,
            edgecolors=mps.N_COLOR,
            linewidths=0.9,
            zorder=3,
        )
        ax.scatter(
            g["time_mean"],
            g["n_parameters"],
            s=size,
            marker=marker,
            facecolors="white",
            edgecolors=mps.G_COLOR,
            linewidths=1.5,
            zorder=3,
        )
        plotted += 1

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=11)
    ax.tick_params(axis="y", which="minor", labelsize=10)
    _label_ticks(ax)
    ax.grid(True, which="major", alpha=0.35)
    ax.grid(True, which="minor", alpha=0.12)

    if plotted == 0:
        ax.text(
            0.5, 0.5, "No complete results",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=10, color="0.45",
        )
    return plotted


def _trainer_handles() -> list[Line2D]:
    """Compact trainer/line keys so the one-line legend fits the grid width."""
    return [
        Line2D(
            [0], [0], marker="o", color=mps.N_COLOR,
            markerfacecolor=mps.N_COLOR, linestyle="none", markersize=7,
            label="N (Newton)",
        ),
        Line2D(
            [0], [0], marker="o", color=mps.G_COLOR, markerfacecolor="white",
            markeredgewidth=1.5, linestyle="none", markersize=7,
            label="G (Gradient)",
        ),
        Line2D([0], [0], color=mps.FASTER_N_COLOR, linewidth=LINE_WIDTH,
               label="N faster"),
        Line2D([0], [0], color=mps.FASTER_G_COLOR, linewidth=LINE_WIDTH,
               label="G faster"),
    ]


def _model_handles(models) -> list[Line2D]:
    return [
        Line2D(
            [0], [0],
            marker=MODEL_MARKERS[display],
            color="0.45",
            markerfacecolor="white",
            markeredgecolor="0.35",
            linestyle="none",
            markersize=10 if MODEL_MARKERS[display] == "*" else 7,
            label=display,
        )
        for display in models
    ]


def render(panels, models, output_path, png_path):
    nrows = len(panels)
    ncols = len(panels[0][1])
    panel_w, panel_h = 4.4, 4.5
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows), squeeze=False
    )

    for i, (row_label, cells) in enumerate(panels):
        for j, (agg, ranks, time_metric, col_title, marker) in enumerate(cells):
            ax = axes[i][j]
            _draw_panel(ax, agg, ranks, time_metric, marker)
            if i == 0:
                ax.set_title(col_title, fontsize=13.5)
            ax.set_xlabel(XLABEL, fontsize=11)
            ax.set_ylabel("Trainable parameters" if j == 0 else "", fontsize=11)

    time_metric = panels[0][1][0][2]
    handles = _trainer_handles() + _model_handles(models)
    height_pt = fig.get_size_inches()[1] * 72.0
    # Room for the suptitle at the top, the single-line legend at the bottom.
    top_frac = 1.0 - 62.0 / height_pt
    bottom_frac = 34.0 / height_pt
    fig.tight_layout(
        rect=(0, bottom_frac, 1, top_frac), w_pad=0.5, h_pad=3.2
    )

    # Row headings: the first sits just above the column titles, the others
    # are centred in the gap between the previous row's x-label and this row.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_h = fig.bbox.height
    first_heading_top_px = None
    for i, (row_label, cells) in enumerate(panels):
        ax = axes[i][0]
        if i == 0:
            y_px = ax.title.get_window_extent(renderer).y1 + 3.0
            fig.text(
                ax.get_position().x0, y_px / fig_h, row_label,
                ha="left", va="bottom", fontsize=14,
            )
            first_heading_top_px = (
                y_px + 14.0 * fig.dpi / 72.0
            )
        else:
            upper_bottom = (
                axes[i - 1][0].xaxis.label.get_window_extent(renderer).y0
            )
            this_top = ax.get_position().y1 * fig_h
            y_px = 0.5 * (upper_bottom + this_top)
            fig.text(
                ax.get_position().x0, y_px / fig_h, row_label,
                ha="left", va="center", fontsize=14,
            )

    # Figure title directly on top of the first row heading.
    fig.text(
        0.5,
        (first_heading_top_px + 6.0 * fig.dpi / 72.0) / fig_h,
        f"Gradient vs Newton: trainable parameters vs {METRIC_TITLE[time_metric]}",
        ha="center",
        va="bottom",
        fontsize=18,
    )

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        fontsize=14.5,
        columnspacing=0.7,
        handletextpad=0.35,
        bbox_to_anchor=(0.5, 0.004),
        frameon=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")
    print(f"Saved: {png_path}")


def build_panels(models, datasets, ranks, seeds, metric, layout):
    """Assemble (row_label, cells) rows for the requested orientation."""
    if layout == "models-rows":
        panels = []
        for display in models:
            model_cfg, row_label = MODELS[display]
            cells = []
            for dataset in datasets:
                agg = load_aggregate(
                    model_cfg, dataset, ranks, seeds, metric
                )
                cells.append(
                    (agg, ranks, metric, _dataset_heading(dataset),
                     MODEL_MARKERS[display])
                )
            panels.append((row_label, cells))
        return panels

    # layout == "models-columns": datasets in rows, models in columns.
    panels = []
    for dataset in datasets:
        cells = []
        for display in models:
            model_cfg, model_label = MODELS[display]
            agg = load_aggregate(
                model_cfg, dataset, ranks, seeds, metric
            )
            cells.append(
                (agg, ranks, metric, model_label, MODEL_MARKERS[display])
            )
        panels.append((_dataset_heading(dataset), cells))
    return panels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--layout", choices=["models-rows", "models-columns"],
        default="models-rows",
        help="models-rows: models as rows, datasets as columns (default); "
             "models-columns: datasets as rows, models as columns.",
    )
    parser.add_argument(
        "--models", type=str, default=",".join(MODELS),
        help=f"Comma-separated models from {list(MODELS)} (default: all).",
    )
    parser.add_argument(
        "--datasets", type=str, default=",".join(DATASETS),
        help=f"Comma-separated datasets from {list(DATASETS)}.",
    )
    parser.add_argument(
        "--time-metric", choices=["best", "total", "both"], default="best",
        help="best: wall time at the best-validation epoch (default); "
             "total: full run up to early stopping; both: one figure each.",
    )
    parser.add_argument(
        "--ranks", type=str, default=",".join(map(str, RANKS)),
        help="Comma-separated sweep ranks R.",
    )
    parser.add_argument(
        "--seeds", type=str, default=",".join(map(str, SEEDS)),
        help="Comma-separated seeds.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Root of the sweep results (default: the rank sweep's root).",
    )
    parser.add_argument(
        "--images-dir", type=Path, default=IMAGES_DIR,
        help=f"Directory for the generated figure (default: {IMAGES_DIR}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.output_root is not None:
        mps.OUTPUT_ROOT = args.output_root

    models = _parse_list(args.models)
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise SystemExit(
            f"Unknown model(s): {unknown}. Choose from {list(MODELS)}."
        )

    datasets = _parse_list(args.datasets)
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        raise SystemExit(
            f"Unknown dataset(s): {unknown}. Choose from {list(DATASETS)}."
        )

    ranks = _parse_int_list(args.ranks)
    seeds = _parse_int_list(args.seeds)

    metrics = (
        ["best", "total"] if args.time_metric == "both" else [args.time_metric]
    )
    pdf_dir = args.images_dir / "pdf"
    aux_dir = args.images_dir / "aux"

    for metric in metrics:
        panels = build_panels(models, datasets, ranks, seeds, metric, args.layout)

        layout_suffix = (
            "" if args.layout == "models-rows" else "_models_in_columns"
        )
        stem = f"{OUTPUT_STEM}{layout_suffix}_{METRIC_SUFFIX[metric]}"
        render(
            panels,
            models,
            pdf_dir / f"{stem}.pdf",
            aux_dir / f"{stem}.png",
        )


if __name__ == "__main__":
    main()
