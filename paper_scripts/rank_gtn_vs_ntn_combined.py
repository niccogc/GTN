#!/usr/bin/env python3
"""One tight row: GTN vs NTN rank sweeps for MPS and CMPO2.

Combines the two existing sweep figures into a single 1x3 panel row:

  * Abalone (regression)       - MPS (MPO2), bond dimension sweep
  * Car Evaluation (classif.)  - MPS (MPO2), bond dimension sweep
  * MNIST (classification)     - CMPO2, rank_pixel sweep

  * filled point  = N (Newton / NTN)
  * hollow point  = G (Gradient / GTN)
  * the two points for the same rank are joined by a line
  * green line    = N is faster than G (smaller training time)
  * red line      = G is faster than N

The sweeps themselves are run by ``mps_rank_gtn_vs_ntn.py`` and
``cmpo2_rank_gtn_vs_ntn.py``; this script only reads their results

    python paper_scripts/mps_rank_gtn_vs_ntn.py --run ...
    python paper_scripts/cmpo2_rank_gtn_vs_ntn.py --run ...

and then builds the combined figure:

    python paper_scripts/rank_gtn_vs_ntn_combined.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

import cmpo2_rank_gtn_vs_ntn as cmpo
import mps_rank_gtn_vs_ntn as mps

IMAGES_DIR = Path(__file__).resolve().parent / "images" / "rank_combined"

OUTPUT_STEM = "rank_gtn_vs_ntn"

METRIC_SUFFIX = {"best": "time_to_best", "total": "total_time"}
METRIC_XLABEL = {"best": "Time (s)", "total": "Time (s)"}

# Dataset display name -> (abbreviation, display title) for the panel titles.
DATASET_TITLES = {
    "Abalone": ("AB", "Abalone"),
    "Car Evaluation": ("CE", "Car Evaluation"),
    "MNIST": ("MN", "MNIST"),
}


def _panel_title(dataset: str, task: str) -> str:
    abbr, title = DATASET_TITLES.get(dataset, ("", dataset))
    stem = f"{title} ({abbr})" if abbr else title
    return f"{stem} - {task.capitalize()}"

# Marker sizes tuned for three panels in a row (smaller than the standalone
# per-sweep figures so the markers do not crowd the tight layout).
MARKER_SIZE = 58
LINE_WIDTH = 1.9


def build_panels(trainers, seeds, time_metric):
    """Return (name, task, ranks, aggregate) for every dataset in the row."""
    return [
        (
            "Abalone",
            "regression",
            mps.RANKS,
            mps.load_aggregate(
                "abalone", trainers, ranks=mps.RANKS, seeds=seeds,
                time_metric=time_metric,
            ),
        ),
        (
            "Car Evaluation",
            "classification",
            mps.RANKS,
            mps.load_aggregate(
                "car_evaluation", trainers, ranks=mps.RANKS, seeds=seeds,
                time_metric=time_metric,
            ),
        ),
        (
            "MNIST",
            "classification",
            cmpo.RANKS,
            cmpo.load_aggregate(
                "MNIST", trainers, ranks=cmpo.RANKS, seeds=seeds,
                time_metric=time_metric,
            ),
        ),
    ]


def _label_decades(ax):
    """Label a handful of 1/2/5 log ticks inside the visible x range.

    Ranges here span less than two decades, so one label per decade would
    leave a single tick; 1/2/5 subdivisions give 3-5 readable labels per
    panel instead.
    """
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


def _draw_panel(ax, agg, ranks, time_metric, show_ylabel):
    plotted = 0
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
            s=MARKER_SIZE,
            marker="o",
            facecolors=mps.N_COLOR,
            edgecolors=mps.N_COLOR,
            linewidths=1.0,
            zorder=3,
        )
        ax.scatter(
            g["time_mean"],
            g["n_parameters"],
            s=MARKER_SIZE,
            marker="o",
            facecolors="white",
            edgecolors=mps.G_COLOR,
            linewidths=1.6,
            zorder=3,
        )
        plotted += 1

    ax.set_xscale("log")
    ax.set_yscale("log")
    # Keep fine y labels; on a narrow panel the x minor labels collide, so
    # label only the decades on x.
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=11)
    ax.tick_params(axis="y", which="minor", labelsize=10)
    _label_decades(ax)
    ax.set_xlabel(METRIC_XLABEL[time_metric], fontsize=11)
    ax.set_ylabel("Trainable parameters" if show_ylabel else "", fontsize=11)
    ax.grid(True, which="major", alpha=0.35)
    ax.grid(True, which="minor", alpha=0.12)

    if plotted == 0:
        ax.text(
            0.5, 0.5, "No complete results",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=11, color="0.4",
        )
    return plotted


def _legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0], marker="o", color=mps.N_COLOR,
            markerfacecolor=mps.N_COLOR, linestyle="none", markersize=8,
            label="N (Newton / NTN)",
        ),
        Line2D(
            [0], [0], marker="o", color=mps.G_COLOR, markerfacecolor="white",
            markeredgewidth=1.6, linestyle="none", markersize=8,
            label="G (Gradient / GTN)",
        ),
        Line2D([0], [0], color=mps.FASTER_N_COLOR, linewidth=LINE_WIDTH,
               label="N faster"),
        Line2D([0], [0], color=mps.FASTER_G_COLOR, linewidth=LINE_WIDTH,
               label="G faster"),
    ]


def render(panels, time_metric, output_path, png_path):
    ncols = len(panels)
    fig, axes = plt.subplots(
        1, ncols, figsize=(4.8 * ncols, 4.7), squeeze=False
    )

    for col, (ax, (name, task, ranks, agg)) in enumerate(zip(axes[0], panels)):
        _draw_panel(ax, agg, ranks, time_metric, show_ylabel=(col == 0))
        ax.set_title(_panel_title(name, task), fontsize=14)

    time_note = (
        "time to best validation quality"
        if time_metric == "best"
        else "total training time up to early stopping"
    )
    fig.suptitle(
        f"GTN vs NTN: {time_note} vs trainable parameters",
        fontsize=13.5,
        y=0.995,
    )
    fig.legend(
        handles=_legend_handles(),
        loc="lower center",
        ncol=len(_legend_handles()),
        fontsize=11.5,
        columnspacing=0.9,
        handletextpad=0.4,
        bbox_to_anchor=(0.5, 0.005),
        frameon=False,
    )
    # Tight layout: room for the suptitle at the top and the legend below.
    fig.tight_layout(rect=(0, 0.095, 1, 0.935), w_pad=0.6, h_pad=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")
    print(f"Saved: {png_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--time-metric", choices=["best", "total", "both"], default="best",
        help="best: wall time at the best-validation epoch (default); "
             "total: full run up to early stopping; both: one figure each.",
    )
    parser.add_argument(
        "--trainers", type=str, default="ntn,gtn",
        help="Comma-separated trainers (ntn, gtn or N, G).",
    )
    parser.add_argument(
        "--seeds", type=str, default=None,
        help="Comma-separated seeds (default: the sweep script defaults).",
    )
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Root of the sweep results (default: each sweep's OUTPUT_ROOT).",
    )
    parser.add_argument(
        "--images-dir", type=Path, default=IMAGES_DIR,
        help=f"Directory for the generated figure (default: {IMAGES_DIR}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    trainers = mps._normalise_trainers(mps._parse_list(args.trainers))
    seeds = (
        mps._parse_int_list(args.seeds) if args.seeds else mps.SEEDS
    )

    if args.output_root is not None:
        mps.OUTPUT_ROOT = args.output_root
        cmpo.OUTPUT_ROOT = args.output_root

    pdf_dir = args.images_dir / "pdf"
    aux_dir = args.images_dir / "aux"

    metrics = (
        ["best", "total"] if args.time_metric == "both" else [args.time_metric]
    )
    for metric in metrics:
        render(
            build_panels(trainers, seeds, metric),
            metric,
            pdf_dir / f"{OUTPUT_STEM}_{METRIC_SUFFIX[metric]}.pdf",
            aux_dir / f"{OUTPUT_STEM}_{METRIC_SUFFIX[metric]}.png",
        )


if __name__ == "__main__":
    main()
