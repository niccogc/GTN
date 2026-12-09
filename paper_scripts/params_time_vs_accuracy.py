#!/usr/bin/env python3
"""Run the L x R sweep and plot parameters/time vs accuracy.

Two figures are produced:

  1. ``params_vs_accuracy_{split}.pdf``  -- trainable parameters vs test quality
  2. ``time_vs_accuracy_{split}.pdf``    -- training wall time vs test quality

Each figure has one panel per task (regression on Abalone, classification on
Wine Quality by default; override with ``--regression-dataset`` and
``--classification-dataset``).  Every plotted point is one configuration,
grouped by model (colour) and trainer (``N`` = Newton/NTN, ``G`` =
Gradient/GTN, marker shape), with the ``L`` and ``R`` values written next to
the point as ``(L, R)``.  The y-axis runs from -0.05 to 1.1; regression
configurations with negative test R^2 are treated as failed and omitted.

CPD is run with rank ``R**2`` (so R=2,3,4 maps to rank 4,9,16); every other
model uses bond dimension ``R``.  The label/axis keeps the conceptual R value.

Alternative layouts are available with ``--layout grouped`` (one panel per
``L``, all models overlaid) and ``--layout per-model`` (one row per model).

Everything is configured with the constants below *or* with the matching CLI
flags (run ``--help``).  Typical usage:

    # run any missing experiments, then plot
    .venv/bin/python paper_scripts/params_time_vs_accuracy.py --run

    # plot from results that already exist
    .venv/bin/python paper_scripts/params_time_vs_accuracy.py

    # override the sweep from the command line
    .venv/bin/python paper_scripts/params_time_vs_accuracy.py --run \
        --seeds 42,10090,32874 --L 2,3,4 --R 2,4,6,8 --jobs 4

The script calls ``run.py`` once per configuration (no Hydra multirun), using
``trainer.evaluate_test=true`` so that ``test_quality`` is recorded, and
``use_best_config=false`` so that the explicitly requested L / R are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# =============================================================================
# Configuration (edit here, or override with the CLI flags documented below)
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Smallest dataset of each task, per the experiment brief.  Override with
# --regression-dataset / --classification-dataset.
DATASETS = {
    "regression": "abalone",
    "classification": "winequalityc",
}

# Display name -> Hydra model config name.  MPO2 is a plain MPS here and is
# labelled "MPS" in the figures.
MODELS = {
    "CPD": "cpda",
    "MPS": "mpo2",
    "LMPO2": "lmpo2",
    "MMPO2": "mmpo2",
}

# Display prefix -> Hydra trainer name.
TRAINERS = {
    "N": "ntn",  # Newton / second order
    "G": "gtn",  # Gradient / first order
}

L_VALUES = [2, 3, 4]
R_VALUES = [2, 4, 6, 8]
SEEDS = [42, 10090, 32874]

# Which swept axis is drawn as a line ("L" or "R"). The other one becomes the
# marker shape.  With "L", each line is one L and the four markers along it are
# R = 2, 4, 6, 8.
CURVES_BY = "L"

OUTPUT_ROOT = PROJECT_ROOT / "param_time_plots_runs"
IMAGES_DIR = Path(__file__).resolve().parent / "images"

# Run.py overrides shared by every configuration.
RUN_OVERRIDES = [
    "trainer.evaluate_test=true",
    "use_best_config=false",
    "skip_completed=false",
    "update_tracking=false",
]

# Nice, colour-blind-friendly styling.
L_COLORS = ["#1f77b4", "#e07b00", "#2ca02c", "#9467bd"]
R_MARKERS = ["o", "s", "^", "D"]
TRAINER_LINESTYLES = {"N": "-", "G": "--"}
# Colours used when all models share a panel in the grouped layout.
MODEL_COLORS = ["#1f77b4", "#e07b00", "#2ca02c", "#9467bd"]
MODEL_MARKERS = {"CPD": "o", "MPS": "s", "LMPO2": "^", "MMPO2": "D"}

# Extra padding around each label's bounding box when checking collisions.
LABEL_PAD_PX = 2.0


# =============================================================================
# Sweep runner
# =============================================================================


@dataclass(frozen=True)
class Job:
    task: str
    dataset: str
    model_display: str
    model_cfg: str
    trainer_key: str
    trainer: str
    L: int
    R: int
    seed: int

    @property
    def output_dir(self) -> Path:
        return (
            OUTPUT_ROOT
            / self.trainer
            / self.dataset
            / self.model_cfg
            / f"L{self.L}_R{self.R}_seed{self.seed}"
        )

    @property
    def model_bond_dim(self) -> int:
        """Actual bond dimension/rank passed to run.py.

        The sweep axis R is kept at 2,4,6,8 for every model.  For CPD the
        rank is R**2, so it is compared against the other models at the same
        conceptual R.
        """
        return self.R * self.R if self.model_cfg == "cpda" else self.R

    @property
    def log_file(self) -> Path:
        return OUTPUT_ROOT / "logs" / (
            f"{self.trainer}_{self.dataset}_{self.model_cfg}"
            f"_L{self.L}_R{self.R}_seed{self.seed}.log"
        )

    def as_tuple(self) -> tuple:
        return (
            self.task,
            self.model_display,
            self.trainer_key,
            self.L,
            self.R,
            self.seed,
        )


def iter_jobs(
    datasets: dict[str, str],
    models: dict[str, str],
    trainers: dict[str, str],
    l_values: list[int],
    r_values: list[int],
    seeds: list[int],
) -> Iterable[Job]:
    for task, dataset in datasets.items():
        for model_display, model_cfg in models.items():
            for trainer_key, trainer in trainers.items():
                for L in l_values:
                    for R in r_values:
                        for seed in seeds:
                            yield Job(
                                task=task,
                                dataset=dataset,
                                model_display=model_display,
                                model_cfg=model_cfg,
                                trainer_key=trainer_key,
                                trainer=trainer,
                                L=L,
                                R=R,
                                seed=seed,
                            )


def discover_jobs(output_root: Path, datasets: dict[str, str]) -> list[Job]:
    """Discover completed sweep folders under ``output_root``.

    Directory layout is
    ``{trainer}/{dataset}/{model_cfg}/L{L}_R{R}_seed{seed}/results.json``.
    """
    dataset_to_task = {v: k for k, v in datasets.items()}
    model_cfg_to_display = {v: k for k, v in MODELS.items()}
    trainer_to_key = {v: k for k, v in TRAINERS.items()}

    jobs: list[Job] = []
    if not output_root.exists():
        return jobs

    pattern = re.compile(r"^L(\d+)_R(\d+)_seed(\d+)$")
    for results in sorted(output_root.glob("*/*/*/L*_R*_seed*/results.json")):
        run_dir = results.parent
        try:
            trainer = run_dir.parents[2].name
            dataset = run_dir.parents[1].name
            model_cfg = run_dir.parents[0].name
        except IndexError:
            continue
        match = pattern.match(run_dir.name)
        if match is None:
            continue
        task = dataset_to_task.get(dataset)
        model_display = model_cfg_to_display.get(model_cfg)
        trainer_key = trainer_to_key.get(trainer)
        if task is None or model_display is None or trainer_key is None:
            continue
        jobs.append(
            Job(
                task=task,
                dataset=dataset,
                model_display=model_display,
                model_cfg=model_cfg,
                trainer_key=trainer_key,
                trainer=trainer,
                L=int(match.group(1)),
                R=int(match.group(2)),
                seed=int(match.group(3)),
            )
        )
    return jobs


def _is_complete(job: Job) -> bool:
    results = job.output_dir / "results.json"
    if not results.exists():
        return False
    try:
        with open(results) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    if not (data.get("success") and data.get("test_quality") is not None):
        return False
    # CPD changed from rank=R to rank=R**2; treat old-rank results as
    # incomplete so they are re-run.
    if job.model_cfg == "cpda":
        stored_bond = (
            data.get("config", {}).get("model", {}).get("bond_dim")
        )
        if stored_bond is None or int(stored_bond) != job.R * job.R:
            return False
    return True


def run_job(job: Job, threads: int) -> tuple[Job, str]:
    """Run one configuration through run.py. Returns (job, status)."""
    if _is_complete(job):
        return job, "skip"

    job.output_dir.parent.mkdir(parents=True, exist_ok=True)
    job.log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "run.py",
        f"model={job.model_cfg}",
        f"dataset={job.dataset}",
        f"trainer={job.trainer}",
        f"model.L={job.L}",
        f"model.bond_dim={job.model_bond_dim}",
        f"seed={job.seed}",
        *RUN_OVERRIDES,
        f"hydra.run.dir={job.output_dir}",
    ]

    env = os.environ.copy()
    # Respect a thread count already set by the scheduler; otherwise split the
    # available CPUs across workers.
    if not env.get("OMP_NUM_THREADS"):
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["OPENBLAS_NUM_THREADS"] = str(threads)
        env["NUMEXPR_NUM_THREADS"] = str(threads)

    with open(job.log_file, "w") as log:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

    if proc.returncode != 0:
        return job, "failed"
    return job, "ran"


def run_sweep(jobs: list[Job], force: bool, max_workers: int) -> None:
    jobs = [j for j in jobs if force or not _is_complete(j)]
    total = len(jobs)
    if total == 0:
        print("All requested runs already complete; nothing to run.")
        return

    print(f"Running {total} configurations with {max_workers} worker(s)...")
    cpu_count = os.cpu_count() or 1
    threads = max(1, cpu_count // max(1, max_workers))
    print(f"Using {threads} BLAS thread(s) per worker ({cpu_count} CPUs total).")
    counts = {"ran": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(run_job, job, threads): job for job in jobs
        }
        for done, future in enumerate(as_completed(futures), start=1):
            job, status = future.result()
            counts[status] = counts.get(status, 0) + 1
            print(
                f"[{done:>4}/{total}] {status:<6} "
                f"{job.model_display:<5} {job.task:<14} {job.trainer_key} "
                f"L={job.L} R={job.R} seed={job.seed}"
            )
    print(
        f"Done. ran={counts.get('ran', 0)} failed={counts.get('failed', 0)} "
        f"skipped={len(jobs) - counts.get('ran', 0) - counts.get('failed', 0)}"
    )
    if counts.get("failed"):
        print(f"See logs under {OUTPUT_ROOT / 'logs'}")


# =============================================================================
# Result loading
# =============================================================================


@dataclass
class Point:
    task: str
    model: str
    trainer_key: str
    L: int
    R: int
    n_parameters: int
    quality: float
    time: float


def _quality_from_metrics(data: dict) -> float | None:
    """Fallback: test_quality at the selected best epoch."""
    best_epoch = data.get("best_epoch", -1)
    entries = data.get("metrics_log", []) or []
    for entry in entries:
        if entry.get("epoch") == best_epoch and entry.get("test_quality") is not None:
            return float(entry["test_quality"])
    return None


def load_points(jobs: list[Job]) -> list[Point]:
    points: list[Point] = []
    for job in jobs:
        results = job.output_dir / "results.json"
        if not results.exists():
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
            quality = _quality_from_metrics(data)
        if quality is None:
            continue

        # Keep the conceptual sweep values from the directory.  For CPD the
        # stored config.bond_dim is R**2, but the plot axis/label should stay
        # at R = 2,4,6,8.
        L = job.L
        R = job.R
        stored_bond = (
            data.get("config", {}).get("model", {}).get("bond_dim")
        )
        if (
            job.model_cfg == "cpda"
            and stored_bond is not None
            and int(stored_bond) != R * R
        ):
            # Old CPD results that used rank=R instead of rank=R**2.
            continue
        n_parameters = data.get("n_parameters")
        total_time = data.get("total_time")
        if n_parameters is None or total_time is None:
            continue

        points.append(
            Point(
                task=job.task,
                model=job.model_display,
                trainer_key=job.trainer_key,
                L=L,
                R=R,
                n_parameters=int(n_parameters),
                quality=float(quality),
                time=float(total_time),
            )
        )
    return points


def aggregate(points: list[Point]) -> dict[tuple, dict]:
    buckets: dict[tuple, list[Point]] = {}
    for p in points:
        key = (p.task, p.model, p.trainer_key, p.L, p.R)
        buckets.setdefault(key, []).append(p)

    agg = {}
    for key, bucket in buckets.items():
        qualities = [b.quality for b in bucket]
        times = [b.time for b in bucket]
        n_params = [b.n_parameters for b in bucket]
        quality_mean = float(np.mean(qualities))

        # A negative test R^2 means the regressor is worse than predicting the
        # mean; treat those configurations as failed and leave them out.
        if key[0] == "regression" and quality_mean < 0:
            continue

        agg[key] = {
            "n_parameters": int(statistics.median(n_params)),
            "quality_mean": quality_mean,
            "quality_std": float(np.std(qualities, ddof=1))
            if len(qualities) > 1
            else 0.0,
            "time_mean": float(np.mean(times)),
            "time_std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
            "n_seeds": len(bucket),
        }
    return agg


# =============================================================================
# Plotting
# =============================================================================


def _quality_transform(task: str, value: float) -> float:
    """Return quality on a common 0-1 scale (accuracy or R^2)."""
    return value


def _quality_label(task: str) -> str:
    return "Test $R^2$" if task == "regression" else "Test accuracy"


def _boxes_overlap(a: tuple[float, float, float, float],
                   b: tuple[float, float, float, float]) -> bool:
    """Return True when two (x0, y0, x1, y1) boxes intersect."""
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _build_legend_handles(
    curve_values: list[int],
    point_values: list[int],
    curves_by: str,
    point_by: str,
    trainer_keys: list[str],
) -> tuple[list[Line2D], list[Line2D]]:
    curve_handles = []
    for trainer_key in trainer_keys:
        for idx, value in enumerate(curve_values):
            curve_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=L_COLORS[idx % len(L_COLORS)],
                    linestyle=TRAINER_LINESTYLES[trainer_key],
                    linewidth=1.6,
                    label=f"{trainer_key}, {curves_by}={value}",
                )
            )

    point_handles = [
        Line2D(
            [0],
            [0],
            color="0.35",
            marker=R_MARKERS[idx % len(R_MARKERS)],
            linestyle="none",
            markersize=6,
            label=f"{point_by}={value}",
        )
        for idx, value in enumerate(point_values)
    ]
    return curve_handles, point_handles


def _build_grouped_legend_handles(
    models: dict[str, str],
    trainer_keys: list[str],
    point_values: list[int],
    point_by: str,
) -> tuple[list[Line2D], list[Line2D], list[Line2D]]:
    model_handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[idx % len(MODEL_COLORS)],
            linewidth=2.0,
            label=name,
        )
        for idx, name in enumerate(models)
    ]
    trainer_handles = [
        Line2D(
            [0],
            [0],
            color="0.35",
            linestyle=TRAINER_LINESTYLES[key],
            linewidth=1.6,
            label=f"{key} ({'Newton' if key == 'N' else 'Gradient'})",
        )
        for key in trainer_keys
    ]
    point_handles = [
        Line2D(
            [0],
            [0],
            color="0.35",
            marker=R_MARKERS[idx % len(R_MARKERS)],
            linestyle="none",
            markersize=6,
            label=f"{point_by}={value}",
        )
        for idx, value in enumerate(point_values)
    ]
    return model_handles, trainer_handles, point_handles


def make_figure_grouped(
    agg: dict[tuple, dict],
    metric: str,
    tasks: dict[str, str],
    models: dict[str, str],
    trainers: dict[str, str],
    l_values: list[int],
    r_values: list[int],
    curves_by: str,
    output_path: Path,
    save_png: bool = False,
) -> None:
    """All models share a panel; rows are the ``curves_by`` axis."""
    if curves_by == "L":
        row_values, point_values = l_values, r_values
        row_by, point_by = "L", "R"
    else:
        row_values, point_values = r_values, l_values
        row_by, point_by = "R", "L"

    nrows = len(row_values)
    ncols = len(tasks)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.4 * ncols, 3.0 * nrows),
        squeeze=False,
        sharex="col",
    )

    for row, row_value in enumerate(row_values):
        for col, task in enumerate(tasks):
            ax = axes[row][col]

            for model_idx, model_display in enumerate(models):
                for trainer_key in trainers:
                    pts = []
                    for point_idx, point_value in enumerate(point_values):
                        if curves_by == "L":
                            key = (
                                task,
                                model_display,
                                trainer_key,
                                row_value,
                                point_value,
                            )
                        else:
                            key = (
                                task,
                                model_display,
                                trainer_key,
                                point_value,
                                row_value,
                            )
                        rec = agg.get(key)
                        if rec is None:
                            continue
                        x = (
                            rec["n_parameters"]
                            if metric == "params"
                            else rec["time_mean"]
                        )
                        xerr = (
                            None
                            if metric == "params"
                            else rec["time_std"]
                        )
                        y = _quality_transform(task, rec["quality_mean"])
                        yerr = rec["quality_std"]
                        pts.append((x, y, xerr, yerr, point_idx))

                    if not pts:
                        continue
                    pts.sort(key=lambda item: item[0])
                    xs = np.asarray([p[0] for p in pts])
                    ys = np.asarray([p[1] for p in pts])
                    xerrs = (
                        np.asarray([p[2] for p in pts])
                        if metric != "params"
                        else None
                    )
                    yerrs = np.asarray([p[3] for p in pts])
                    color = MODEL_COLORS[model_idx % len(MODEL_COLORS)]

                    ax.errorbar(
                        xs,
                        ys,
                        xerr=xerrs,
                        yerr=yerrs,
                        color=color,
                        linestyle=TRAINER_LINESTYLES[trainer_key],
                        marker="none",
                        linewidth=1.3,
                        capsize=1.5,
                        elinewidth=0.6,
                        alpha=0.85,
                    )
                    for x, y, _, _, point_idx in pts:
                        ax.plot(
                            x,
                            y,
                            marker=R_MARKERS[point_idx % len(R_MARKERS)],
                            markersize=4.8,
                            color=color,
                            linestyle="none",
                        )

            ax.set_xscale("log")
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{task} — {row_by}={row_value}", fontsize=10)
            if row == nrows - 1:
                ax.set_xlabel(
                    "Trainable parameters"
                    if metric == "params"
                    else "Training time (s)"
                )
            if col == 0:
                ax.set_ylabel(_quality_label(task))

    for row in range(nrows):
        for col in range(ncols):
            axes[row][col].set_ylim(-0.05, 1.1)

    model_handles, trainer_handles, point_handles = _build_grouped_legend_handles(
        models, list(trainers), point_values, point_by
    )
    fig.legend(
        handles=model_handles + trainer_handles,
        loc="lower center",
        ncol=len(model_handles) + len(trainer_handles),
        fontsize=8,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
    )
    fig.legend(
        handles=point_handles,
        loc="lower center",
        ncol=len(point_handles),
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
    )

    metric_name = (
        "Trainable parameters vs test quality"
        if metric == "params"
        else "Training time vs test quality"
    )
    fig.suptitle(metric_name, fontsize=12, y=1.005)
    fig.tight_layout(rect=(0, 0.07, 1, 0.99))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {output_path}")
    if save_png:
        fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path.with_suffix('.png')}")
    plt.close(fig)


def make_figure_scatter(
    agg: dict[tuple, dict],
    metric: str,
    tasks: dict[str, str],
    models: dict[str, str],
    trainers: dict[str, str],
    l_values: list[int],
    r_values: list[int],
    annotate: bool,
    output_path: Path,
    save_png: bool = False,
) -> None:
    """Plain accuracy-vs-x scatter: one point per (model, trainer, L, R).

    Model is encoded by colour, trainer by marker shape, and every point is
    labelled with its L and R values.
    """
    fig, axes = plt.subplots(
        len(tasks),
        1,
        figsize=(9.0, 5.8 * len(tasks)),
        squeeze=False,
    )
    xs_by_task: dict[str, list[float]] = {task: [] for task in tasks}
    labels_by_ax: dict = {}

    for row, task in enumerate(tasks):
        ax = axes[row][0]
        label_candidates: list[tuple[float, float, str, str, float]] = []
        for model_idx, model_display in enumerate(models):
            color = MODEL_COLORS[model_idx % len(MODEL_COLORS)]
            for trainer_key in trainers:
                is_newton = trainer_key == "N"
                marker = "o" if is_newton else "s"
                for L in l_values:
                    for R in r_values:
                        rec = agg.get((task, model_display, trainer_key, L, R))
                        if rec is None:
                            continue
                        x = (
                            rec["n_parameters"]
                            if metric == "params"
                            else rec["time_mean"]
                        )
                        xerr = (
                            None
                            if metric == "params"
                            else rec["time_std"]
                        )
                        y = _quality_transform(task, rec["quality_mean"])
                        yerr = rec["quality_std"]
                        xs_by_task[task].append(x)
                        ax.errorbar(
                            x,
                            y,
                            xerr=xerr,
                            yerr=yerr,
                            fmt=marker,
                            color=color,
                            markerfacecolor="none" if is_newton else color,
                            markeredgecolor=color,
                            markeredgewidth=1.3 if is_newton else 0.8,
                            markersize=7.0 if is_newton else 5.5,
                            capsize=2,
                            elinewidth=0.7,
                            alpha=0.85,
                        )
                        if annotate:
                            # Stagger labels a little; when a point sits on the
                            # 100% ceiling, put the label underneath instead of
                            # colliding with the panel title.
                            if y > 0.95:
                                dy = -11
                            else:
                                dy = 4 + 4 * model_idx + (
                                    0 if trainer_key == "N" else 6
                                )
                            label_candidates.append(
                                (x, y, f"({L}, {R})", color, dy)
                            )

        positive_xs = [v for v in xs_by_task[task] if v > 0]
        if positive_xs and max(positive_xs) / min(positive_xs) > 20:
            ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.set_title(f"{tasks[task]} ({task})", fontsize=11, pad=14)
        ax.set_xlabel(
            "Trainable parameters"
            if metric == "params"
            else "Training time (s)"
        )
        ax.set_ylabel(_quality_label(task))
        ax.set_ylim(-0.05, 1.1)
        labels_by_ax[ax] = label_candidates

    model_handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[idx % len(MODEL_COLORS)],
            marker="o",
            linestyle="none",
            markersize=6,
            label=(
                r"CPD (rank $R^2$)" if name == "CPD" else name
            ),
        )
        for idx, name in enumerate(models)
    ]
    trainer_handles = []
    for key in trainers:
        if key == "N":
            handle = Line2D(
                [0],
                [0],
                color="none",
                marker="o",
                markerfacecolor="none",
                markeredgecolor="0.35",
                markeredgewidth=1.3,
                linestyle="none",
                markersize=7,
                label="N (Newton)",
            )
        else:
            handle = Line2D(
                [0],
                [0],
                color="0.35",
                marker="s",
                markerfacecolor="0.35",
                linestyle="none",
                markersize=6,
                label="G (Gradient)",
            )
        trainer_handles.append(handle)
    fig.legend(
        handles=model_handles + trainer_handles,
        loc="lower center",
        ncol=len(model_handles) + len(trainer_handles),
        fontsize=9,
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
    )

    metric_name = (
        "Trainable parameters vs test quality"
        if metric == "params"
        else "Training time vs test quality"
    )
    fig.suptitle(metric_name, fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 0.99))

    if annotate:
        # Draw labels after layout so the pixel checks match the final axes.
        # * identical labels that overlap -> keep only one;
        # * different labels that overlap -> nudge them apart (up/down/left/
        #   right) until they no longer collide.
        pt_to_px = fig.dpi / 72.0
        for ax, candidates in labels_by_ax.items():
            placed: list[tuple[str, tuple[float, float, float, float]]] = []
            for x, y, text, color, dy in candidates:
                px, py = ax.transData.transform((x, y))
                text_w = max(14.0, 3.8 * len(text))
                text_h = 9.0

                def make_box(dx_pt: float, dy_pt: float):
                    left = px + dx_pt * pt_to_px
                    center = py + dy_pt * pt_to_px
                    return (
                        left - LABEL_PAD_PX,
                        center - text_h / 2 - LABEL_PAD_PX,
                        left + text_w + LABEL_PAD_PX,
                        center + text_h / 2 + LABEL_PAD_PX,
                    )

                base_dx, base_dy = 4.0, float(dy)
                base_box = make_box(base_dx, base_dy)
                if any(
                    placed_text == text and _boxes_overlap(base_box, box)
                    for placed_text, box in placed
                ):
                    continue

                # Candidate offsets in points (spacing defined in pixels).
                offsets = [(base_dx, base_dy)]
                for k in (1, 2, 3, 4):
                    step = 10.0 * k / pt_to_px
                    offsets.append((base_dx, base_dy + step))
                    offsets.append((base_dx, base_dy - step))
                for k in (1, 2):
                    step = (text_w + 8.0) * k / pt_to_px
                    offsets.append((base_dx + step, base_dy))
                    offsets.append((base_dx - step, base_dy))

                chosen = None
                for dx_pt, dy_pt in offsets:
                    box = make_box(dx_pt, dy_pt)
                    if not any(
                        _boxes_overlap(box, placed_box)
                        for _, placed_box in placed
                    ):
                        chosen = (dx_pt, dy_pt, box)
                        break

                if chosen is None:
                    # No free spot nearby; drop this label rather than overlap.
                    continue

                dx_pt, dy_pt, box = chosen
                ax.annotate(
                    text,
                    (x, y),
                    textcoords="offset points",
                    xytext=(dx_pt, dy_pt),
                    ha="left",
                    va="center",
                    fontsize=6,
                    color=color,
                    alpha=0.85,
                )
                placed.append((text, box))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {output_path}")
    if save_png:
        fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path.with_suffix('.png')}")
    plt.close(fig)


def make_figure(
    agg: dict[tuple, dict],
    metric: str,
    tasks: dict[str, str],
    models: dict[str, str],
    trainers: dict[str, str],
    l_values: list[int],
    r_values: list[int],
    curves_by: str,
    output_path: Path,
    save_png: bool = False,
) -> None:
    if curves_by == "L":
        curve_values, point_values = l_values, r_values
        curve_by, point_by = "L", "R"
    else:
        curve_values, point_values = r_values, l_values
        curve_by, point_by = "R", "L"

    nrows = len(models)
    ncols = len(tasks)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.2 * ncols, 3.5 * nrows),
        squeeze=False,
        sharex="col",
    )

    for row, (model_display, _) in enumerate(models.items()):
        for col, task in enumerate(tasks):
            ax = axes[row][col]

            for trainer_key in trainers:
                for curve_idx, curve_value in enumerate(curve_values):
                    pts = []
                    for point_idx, point_value in enumerate(point_values):
                        if curves_by == "L":
                            key = (
                                task,
                                model_display,
                                trainer_key,
                                curve_value,
                                point_value,
                            )
                        else:
                            key = (
                                task,
                                model_display,
                                trainer_key,
                                point_value,
                                curve_value,
                            )
                        rec = agg.get(key)
                        if rec is None:
                            continue

                        x = (
                            rec["n_parameters"]
                            if metric == "params"
                            else rec["time_mean"]
                        )
                        xerr = (
                            None
                            if metric == "params"
                            else rec["time_std"]
                        )
                        y = _quality_transform(task, rec["quality_mean"])
                        yerr = rec["quality_std"]
                        pts.append((x, y, xerr, yerr, point_idx))

                    if not pts:
                        continue
                    pts.sort(key=lambda item: item[0])
                    xs = np.asarray([p[0] for p in pts])
                    ys = np.asarray([p[1] for p in pts])
                    xerrs = (
                        np.asarray([p[2] for p in pts])
                        if metric != "params"
                        else None
                    )
                    yerrs = np.asarray([p[3] for p in pts])

                    ax.errorbar(
                        xs,
                        ys,
                        xerr=xerrs,
                        yerr=yerrs,
                        color=L_COLORS[curve_idx % len(L_COLORS)],
                        linestyle=TRAINER_LINESTYLES[trainer_key],
                        marker="none",
                        linewidth=1.4,
                        capsize=2,
                        elinewidth=0.7,
                        alpha=0.9,
                    )
                    # Draw one marker per swept point value so the marker shape
                    # always encodes the same axis value.
                    for x, y, _, _, point_idx in pts:
                        ax.plot(
                            x,
                            y,
                            marker=R_MARKERS[point_idx % len(R_MARKERS)],
                            markersize=5.5,
                            color=L_COLORS[curve_idx % len(L_COLORS)],
                            linestyle="none",
                        )

            ax.set_xscale("log")
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{model_display} — {task}", fontsize=10)
            if row == nrows - 1:
                ax.set_xlabel(
                    "Trainable parameters"
                    if metric == "params"
                    else "Training time (s)"
                )
            if col == 0:
                ax.set_ylabel(_quality_label(task))

    for row in range(nrows):
        for col in range(ncols):
            axes[row][col].set_ylim(-0.05, 1.1)

    curve_handles, point_handles = _build_legend_handles(
        curve_values, point_values, curve_by, point_by, list(trainers)
    )
    fig.legend(
        handles=curve_handles,
        loc="lower center",
        ncol=len(curve_handles),
        fontsize=7.5,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
    )
    fig.legend(
        handles=point_handles,
        loc="lower center",
        ncol=len(point_handles),
        fontsize=7.5,
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
    )

    metric_name = (
        "Trainable parameters vs test quality"
        if metric == "params"
        else "Training time vs test quality"
    )
    fig.suptitle(metric_name, fontsize=12, y=1.005)
    fig.tight_layout(rect=(0, 0.07, 1, 0.99))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {output_path}")
    if save_png:
        fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path.with_suffix('.png')}")
    plt.close(fig)


def make_time_vs_params_figure(
    agg: dict[tuple, dict],
    tasks: dict[str, str],
    models: dict[str, str],
    trainers: dict[str, str],
    l_values: list[int],
    r_values: list[int],
    output_path: Path,
    save_png: bool = False,
) -> None:
    """Time vs trainable parameters; colour darkness encodes test quality."""
    ncols = len(tasks)
    fig, axes = plt.subplots(
        1, ncols, figsize=(7.0 * ncols, 5.8), squeeze=False
    )
    quality_values = [rec["quality_mean"] for rec in agg.values()]
    q_min = max(0.0, min(quality_values) - 0.02)
    q_max = min(1.0, max(quality_values) + 0.02)
    if q_max <= q_min:
        q_max = q_min + 0.01
    norm = Normalize(vmin=q_min, vmax=q_max)
    cmap = plt.get_cmap("Blues")

    for col, task in enumerate(tasks):
        ax = axes[0][col]
        for model_display in models:
            marker = MODEL_MARKERS.get(model_display, "o")
            for trainer_key in trainers:
                is_newton = trainer_key == "N"
                for L in l_values:
                    for R in r_values:
                        rec = agg.get((task, model_display, trainer_key, L, R))
                        if rec is None:
                            continue
                        color = cmap(norm(rec["quality_mean"]))
                        ax.scatter(
                            rec["time_mean"],
                            rec["n_parameters"],
                            s=85,
                            marker=marker,
                            facecolors=color if is_newton else "none",
                            edgecolors=color,
                            linewidths=1.7,
                            alpha=0.95,
                            zorder=3,
                        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training time (s)")
        ax.set_ylabel("Trainable parameters")
        ax.set_title(f"{tasks[task]} ({task})")
        ax.grid(True, alpha=0.3)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.30, wspace=0.25)
    cax = fig.add_axes([0.25, 0.075, 0.5, 0.02])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Test quality (darker = better)")

    model_handles = [
        Line2D(
            [0],
            [0],
            marker=MODEL_MARKERS.get(name, "o"),
            color="0.3",
            linestyle="none",
            markersize=8,
            label=name,
        )
        for name in models
    ]
    trainer_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="0.3",
            markerfacecolor="0.3",
            linestyle="none",
            markersize=8,
            label="N (filled)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="0.3",
            markerfacecolor="none",
            markeredgewidth=1.5,
            linestyle="none",
            markersize=8,
            label="G (hollow)",
        ),
    ]
    fig.legend(
        handles=model_handles + trainer_handles,
        loc="upper center",
        ncol=len(model_handles) + len(trainer_handles),
        fontsize=8,
        bbox_to_anchor=(0.5, 0.925),
        frameon=False,
    )
    fig.suptitle(
        "Training time vs trainable parameters (colour = test quality)",
        fontsize=12,
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved: {output_path}")
    if save_png:
        fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path.with_suffix('.png')}")
    plt.close(fig)


def write_summary_csv(agg: dict[tuple, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(
            "task,model,trainer,L,R,n_parameters,"
            "quality_mean,quality_std,time_mean,time_std,n_seeds\n"
        )
        for key in sorted(agg):
            task, model, trainer_key, L, R = key
            rec = agg[key]
            f.write(
                f"{task},{model},{trainer_key},{L},{R},"
                f"{rec['n_parameters']},{rec['quality_mean']:.8g},"
                f"{rec['quality_std']:.8g},{rec['time_mean']:.8g},"
                f"{rec['time_std']:.8g},{rec['n_seeds']}\n"
            )
    print(f"Saved: {path}")


# =============================================================================
# CLI
# =============================================================================


def _parse_int_list(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def _parse_names(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run any missing configurations before plotting.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run configurations even when results.json is already complete.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Parallel run.py processes (default: 4).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(map(str, SEEDS)),
        help=f"Comma-separated seeds (default: {','.join(map(str, SEEDS))}).",
    )
    parser.add_argument(
        "--L",
        type=str,
        default=",".join(map(str, L_VALUES)),
        help=f"Comma-separated L values (default: {','.join(map(str, L_VALUES))}).",
    )
    parser.add_argument(
        "--R",
        type=str,
        default=",".join(map(str, R_VALUES)),
        help=f"Comma-separated R / bond dimensions (default: {','.join(map(str, R_VALUES))}).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(MODELS),
        help=f"Comma-separated display models from {list(MODELS)}.",
    )
    parser.add_argument(
        "--trainers",
        type=str,
        default=",".join(TRAINERS),
        help=f"Comma-separated trainers from {list(TRAINERS)}.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(DATASETS),
        help=f"Comma-separated tasks from {list(DATASETS)}.",
    )
    parser.add_argument(
        "--regression-dataset",
        type=str,
        default=None,
        help=f"Regression dataset (default: {DATASETS['regression']}).",
    )
    parser.add_argument(
        "--classification-dataset",
        type=str,
        default=None,
        help=f"Classification dataset (default: {DATASETS['classification']}).",
    )
    parser.add_argument(
        "--curves-by",
        choices=["L", "R"],
        default=CURVES_BY,
        help=f"Which axis is drawn as a line (default: {CURVES_BY}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help=f"Root directory for sweep results (default: {OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=IMAGES_DIR,
        help=f"Directory for the generated figures (default: {IMAGES_DIR}).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Only run experiments; skip figure generation (useful in array jobs).",
    )
    parser.add_argument(
        "--png",
        action="store_true",
        help="Also save a PNG copy next to each PDF (PDF is always written).",
    )
    parser.add_argument(
        "--layout",
        choices=["scatter", "grouped", "per-model"],
        default="scatter",
        help=(
            "scatter: one accuracy-vs-x panel per task with L/R on each point; "
            "grouped: one panel per (L, task) with models overlaid; "
            "per-model: one row per model (default: scatter)."
        ),
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Do not write L/R labels next to scatter points (scatter layout).",
    )
    return parser.parse_args()


def main() -> None:
    global OUTPUT_ROOT, IMAGES_DIR

    args = parse_args()
    OUTPUT_ROOT = args.output_root
    IMAGES_DIR = args.images_dir

    models = {name: MODELS[name] for name in _parse_names(args.models)}
    trainers = {key: TRAINERS[key] for key in _parse_names(args.trainers)}
    active_datasets = dict(DATASETS)
    if args.regression_dataset:
        active_datasets["regression"] = args.regression_dataset
    if args.classification_dataset:
        active_datasets["classification"] = args.classification_dataset
    datasets = {
        task: active_datasets[task] for task in _parse_names(args.tasks)
    }
    l_values = _parse_int_list(args.L)
    r_values = _parse_int_list(args.R)
    seeds = _parse_int_list(args.seeds)

    jobs = list(
        iter_jobs(datasets, models, trainers, l_values, r_values, seeds)
    )
    print(
        f"Plan: {len(jobs)} runs = "
        f"{len(datasets)} tasks x {len(models)} models x {len(trainers)} trainers "
        f"x {len(l_values)} L x {len(r_values)} R x {len(seeds)} seeds"
    )

    if args.run:
        run_sweep(jobs, force=args.force, max_workers=args.jobs)

    if args.no_plot:
        return

    # Discover whatever result folders exist under the output root. This makes
    # plot-only runs work after any reduced sweep (e.g. --L 2,3 --R 2,3)
    # without having to repeat the same flags.
    plot_jobs = [
        job
        for job in discover_jobs(OUTPUT_ROOT, datasets)
        if job.model_display in models
        and job.trainer_key in trainers
        and job.task in datasets
    ]
    points = load_points(plot_jobs)
    if not points:
        print("No complete results found. Re-run with --run.")
        return

    agg = aggregate(points)
    if not agg:
        print("No successful results found.")
        return

    l_values = sorted({key[3] for key in agg})
    r_values = sorted({key[4] for key in agg})
    write_summary_csv(agg, OUTPUT_ROOT / "summary.csv")

    make_time_vs_params_figure(
        agg,
        tasks=datasets,
        models=models,
        trainers=trainers,
        l_values=l_values,
        r_values=r_values,
        output_path=IMAGES_DIR / "time_vs_params_quality.pdf",
        save_png=args.png,
    )

    suffix = args.curves_by
    if args.layout == "scatter":
        for metric, filename in (
            ("params", f"params_vs_accuracy_{suffix}.pdf"),
            ("time", f"time_vs_accuracy_{suffix}.pdf"),
        ):
            make_figure_scatter(
                agg,
                metric=metric,
                tasks=datasets,
                models=models,
                trainers=trainers,
                l_values=l_values,
                r_values=r_values,
                annotate=not args.no_annotate,
                output_path=IMAGES_DIR / filename,
                save_png=args.png,
            )
        return

    make_figure_fn = (
        make_figure_grouped if args.layout == "grouped" else make_figure
    )
    make_figure_fn(
        agg,
        metric="params",
        tasks=datasets,
        models=models,
        trainers=trainers,
        l_values=l_values,
        r_values=r_values,
        curves_by=args.curves_by,
        output_path=IMAGES_DIR / f"params_vs_accuracy_{suffix}.pdf",
        save_png=args.png,
    )
    make_figure_fn(
        agg,
        metric="time",
        tasks=datasets,
        models=models,
        trainers=trainers,
        l_values=l_values,
        r_values=r_values,
        curves_by=args.curves_by,
        output_path=IMAGES_DIR / f"time_vs_accuracy_{suffix}.pdf",
        save_png=args.png,
    )


if __name__ == "__main__":
    main()
