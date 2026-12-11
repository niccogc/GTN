#!/usr/bin/env python3
"""CMPO2 rank sweep on MNIST: time vs parameters for NTN and GTN.

For a single model (CMPO2), a single dataset (MNIST) and ``L = 3``, this
script runs the trainer comparison for a range of **pixel** bond dimensions
(``rank_pixel``), with ``rank_patch`` fixed, and draws time-vs-parameters
figures.

  * filled point  = N (Newton / NTN)
  * hollow point  = G (Gradient / GTN)
  * the two points for the same rank are joined by a line
  * green line    = N is faster than G (smaller training time)
  * red line      = G is faster than N

Typical usage on the cluster (one array task per trainer):

    python paper_scripts/cmpo2_rank_gtn_vs_ntn.py --run --no-plot \
        --trainers ntn --jobs 1 --data-dir /scratch/nicci/data

After all runs exist, build the figures on the login node:

    python paper_scripts/cmpo2_rank_gtn_vs_ntn.py

Results go under
``param_time_plots_runs_gpu/{trainer}/MNIST/cmpo2/L3_rp{R}_rpa{RANK_PATCH}_seed{seed}``.
Each configuration is run through ``run.py``, which uses CUDA automatically
when it is available.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Dedicated GPU sweep root so these timings are not mixed with the older
# CPU runs under ``param_time_plots_runs``.
OUTPUT_ROOT = PROJECT_ROOT / "param_time_plots_runs_gpu"
IMAGES_DIR = Path(__file__).resolve().parent / "images" / "cmpo2_rank"

DATASET_CFG = "_mnist"
DATASETS = ["MNIST"]
DATASET_TASKS = {"MNIST": "classification"}
MODEL_CFG = "cmpo2"
MODEL_LABEL = "CMPO2"

L_VALUE = 3
N_PATCHES = 7
RANK_PATCH = 7
RANKS = [2, 6, 10, 14, 18]
SEEDS = [42, 10090, 32874]

# trainer key used for the plot -> Hydra trainer config name
TRAINER_KEYS = {"ntn": "ntn", "gtn": "gtn"}

RUN_OVERRIDES = [
    "trainer.evaluate_test=true",
    "use_best_config=false",
    "skip_completed=false",
    "update_tracking=false",
]

N_COLOR = "#1f4e79"
G_COLOR = "#1f4e79"
FASTER_N_COLOR = "#2ca02c"
FASTER_G_COLOR = "#d62728"

OUTPUT_STEM = "cmpo2_rank_gtn_vs_ntn"


@dataclass(frozen=True)
class Job:
    trainer: str
    dataset: str
    model_cfg: str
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
            / (
                f"L{self.L}_rp{self.R}_rpa{RANK_PATCH}"
                f"_seed{self.seed}"
            )
        )

    @property
    def log_file(self) -> Path:
        return OUTPUT_ROOT / "logs" / (
            f"cmpo2_{self.trainer}_rp{self.R}_rpa{RANK_PATCH}"
            f"_seed{self.seed}.log"
        )


def _parse_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_int_list(text: str) -> list[int]:
    return [int(part) for part in _parse_list(text)]


def _normalise_trainers(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        key = value.lower()
        if key in ("n", "ntn", "newton"):
            key = "ntn"
        elif key in ("g", "gtn", "gradient"):
            key = "gtn"
        if key not in TRAINER_KEYS:
            raise SystemExit(f"Unknown trainer: {value!r}")
        out.append(key)
    # Preserve order but drop duplicates.
    return list(dict.fromkeys(out))


def _is_complete(job: Job) -> bool:
    results = job.output_dir / "results.json"
    if not results.exists():
        return False
    try:
        with open(results) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    if not (
        (data.get("success") or data.get("singular"))
        and data.get("test_quality") is not None
    ):
        return False
    cfg = data.get("config", {})
    model = cfg.get("model", {})
    dataset = cfg.get("dataset", {})
    trainer = cfg.get("trainer", {})
    if model.get("name") not in (None, "CMPO2"):
        return False
    if model.get("rank_pixel") is not None and int(model["rank_pixel"]) != job.R:
        return False
    if model.get("rank_patch") is not None and int(model["rank_patch"]) != RANK_PATCH:
        return False
    if model.get("n_patches") is not None and int(model["n_patches"]) != N_PATCHES:
        return False
    if model.get("L") is not None and int(model["L"]) != job.L:
        return False
    if dataset.get("name") is not None and dataset["name"] != job.dataset:
        return False
    if trainer.get("type") is not None and trainer["type"] != job.trainer:
        return False
    return True


def run_job(
    job: Job, threads: int, data_dir: str | None = None
) -> tuple[Job, str]:
    if _is_complete(job):
        return job, "skip"

    job.output_dir.parent.mkdir(parents=True, exist_ok=True)
    job.log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "run.py",
        f"model={job.model_cfg}",
        f"dataset={DATASET_CFG}",
        f"trainer={job.trainer}",
        f"model.L={job.L}",
        f"model.n_patches={N_PATCHES}",
        f"model.rank_pixel={job.R}",
        f"model.rank_patch={RANK_PATCH}",
        f"seed={job.seed}",
        *RUN_OVERRIDES,
    ]
    if data_dir:
        cmd.append(f"+data_dir={data_dir}")
    cmd.append(f"hydra.run.dir={job.output_dir}")

    env = os.environ.copy()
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
    return job, ("ran" if proc.returncode == 0 else "failed")


def run_sweep(
    jobs: list[Job],
    force: bool,
    max_workers: int,
    data_dir: str | None = None,
) -> None:
    jobs = [j for j in jobs if force or not _is_complete(j)]
    if not jobs:
        print("All requested runs already complete; nothing to run.")
        return

    print(f"Running {len(jobs)} configurations with {max_workers} worker(s)...")
    cpu_count = os.cpu_count() or 1
    threads = max(1, cpu_count // max(1, max_workers))
    print(f"Using {threads} BLAS thread(s) per worker ({cpu_count} CPUs total).")

    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(run_job, job, threads, data_dir): job for job in jobs
        }
        for done, future in enumerate(as_completed(futures), start=1):
            job, status = future.result()
            counts[status] = counts.get(status, 0) + 1
            print(
                f"[{done:>4}/{len(jobs)}] {status:<6} "
                f"{job.trainer} L={job.L} R={job.R} seed={job.seed}"
            )

    skipped = len(jobs) - sum(counts.values())
    print(
        f"Done. ran={counts.get('ran', 0)} failed={counts.get('failed', 0)} "
        f"skipped={skipped}"
    )
    if counts.get("failed"):
        print(f"See logs under {OUTPUT_ROOT / 'logs'}")


def _load_seed(job: Job) -> dict | None:
    results = job.output_dir / "results.json"
    if not results.exists():
        return None
    try:
        with open(results) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    success = bool(data.get("success"))
    singular = bool(data.get("singular"))
    # NTN can hit a singular matrix after it has already found a good model.
    # In that case run.py still records the best epoch and its test quality,
    # so the run remains usable for time-to-convergence.
    if not success and not singular:
        return None
    quality = data.get("test_quality")
    n_params = data.get("n_parameters")
    total_time = data.get("total_time")
    if quality is None or n_params is None or total_time is None:
        return None

    # Time to convergence = wall time at the epoch that achieved the best
    # validation quality. ``total_time`` is the full run up to early stopping
    # / the epoch cap, which can include many unneeded epochs.
    metrics = data.get("metrics_log") or []
    best_epoch = data.get("best_epoch")
    time_to_best = None
    if best_epoch is not None and int(best_epoch) >= 0:
        for entry in metrics:
            if (
                entry.get("epoch") == best_epoch
                and entry.get("wall_time") is not None
            ):
                time_to_best = float(entry["wall_time"])
                break
    if time_to_best is None:
        candidates = [
            m for m in metrics
            if m.get("wall_time") is not None
            and m.get("val_quality") is not None
        ]
        if candidates:
            time_to_best = float(
                max(candidates, key=lambda m: m["val_quality"])["wall_time"]
            )
    if time_to_best is None:
        time_to_best = float(total_time)

    return {
        "quality": float(quality),
        "n_parameters": int(n_params),
        "time_to_best": float(time_to_best),
        "total_time": float(total_time),
        "best_epoch": int(best_epoch) if best_epoch is not None else -1,
        "epochs_run": len(metrics),
        "completed": success,
        "singular": singular,
    }


def load_aggregate(
    dataset: str,
    trainers: list[str],
    ranks: list[int],
    seeds: list[int],
    time_metric: str = "best",
) -> dict[tuple[str, int], dict]:
    buckets: dict[tuple[str, int], list[dict]] = {}
    for trainer in trainers:
        for rank in ranks:
            for seed in seeds:
                rec = _load_seed(
                    Job(
                        trainer=trainer,
                        dataset=dataset,
                        model_cfg=MODEL_CFG,
                        L=L_VALUE,
                        R=rank,
                        seed=seed,
                    )
                )
                if rec is not None:
                    buckets.setdefault((trainer, rank), []).append(rec)

    agg: dict[tuple[str, int], dict] = {}
    for key, values in buckets.items():
        best_records = values
        completed_records = [v for v in values if v["completed"]]
        records = best_records if time_metric == "best" else completed_records
        if not records:
            continue

        best_times = [v["time_to_best"] for v in best_records]
        total_times = [v["total_time"] for v in completed_records]
        times = (
            [v["time_to_best"] for v in records]
            if time_metric == "best"
            else [v["total_time"] for v in records]
        )
        qualities = [v["quality"] for v in records]
        n_params = [v["n_parameters"] for v in records]
        agg[key] = {
            "time_mean": float(np.mean(times)),
            "time_std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
            "time_to_best_mean": float(np.mean(best_times)),
            "time_to_best_std": (
                float(np.std(best_times, ddof=1)) if len(best_times) > 1 else 0.0
            ),
            "total_time_mean": (
                float(np.mean(total_times)) if total_times else float("nan")
            ),
            "total_time_std": (
                float(np.std(total_times, ddof=1))
                if len(total_times) > 1 else 0.0
            ),
            "quality_mean": float(np.mean(qualities)),
            "n_parameters": int(statistics.median(n_params)),
            "n_seeds": len(records),
            "n_singular": sum(1 for v in records if v["singular"]),
        }
    return agg


def write_csv(agg: dict[tuple[str, int], dict], ranks: list[int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(
            "rank_pixel,n_parameters,"
            "ntn_time_to_best_mean,ntn_time_to_best_std,"
            "gtn_time_to_best_mean,gtn_time_to_best_std,"
            "ntn_total_time_mean,ntn_total_time_std,"
            "gtn_total_time_mean,gtn_total_time_std,"
            "ntn_quality,gtn_quality,"
            "faster_to_best,faster_total,"
            "ntn_n_seeds,gtn_n_seeds,"
            "ntn_singular,gtn_singular\n"
        )
        for rank in ranks:
            n = agg.get(("ntn", rank))
            g = agg.get(("gtn", rank))
            if n is None or g is None:
                continue
            faster_to_best = (
                "N" if n["time_to_best_mean"] < g["time_to_best_mean"] else "G"
            )
            faster_total = (
                "N" if n["total_time_mean"] < g["total_time_mean"] else "G"
            )
            f.write(
                f"{rank},{n['n_parameters']},"
                f"{n['time_to_best_mean']:.8g},{n['time_to_best_std']:.8g},"
                f"{g['time_to_best_mean']:.8g},{g['time_to_best_std']:.8g},"
                f"{n['total_time_mean']:.8g},{n['total_time_std']:.8g},"
                f"{g['total_time_mean']:.8g},{g['total_time_std']:.8g},"
                f"{n['quality_mean']:.8g},{g['quality_mean']:.8g},"
                f"{faster_to_best},{faster_total},"
                f"{n['n_seeds']},{g['n_seeds']},"
                f"{n['n_singular']},{g['n_singular']}\n"
            )
    print(f"Saved: {path}")


def _draw_panel(
    ax,
    agg: dict[tuple[str, int], dict],
    ranks: list[int],
    dataset: str,
    time_metric: str,
) -> int:
    plotted = 0
    for rank in ranks:
        n = agg.get(("ntn", rank))
        g = agg.get(("gtn", rank))
        if n is None and g is None:
            continue

        if n is not None and g is not None:
            line_color = (
                FASTER_N_COLOR if n["time_mean"] < g["time_mean"]
                else FASTER_G_COLOR
            )
            ax.plot(
                [n["time_mean"], g["time_mean"]],
                [n["n_parameters"], g["n_parameters"]],
                color=line_color,
                linewidth=2.2,
                alpha=0.85,
                zorder=1,
                solid_capstyle="round",
            )

        if n is not None:
            ax.scatter(
                n["time_mean"],
                n["n_parameters"],
                s=78,
                marker="o",
                facecolors=N_COLOR,
                edgecolors=N_COLOR,
                linewidths=1.0,
                zorder=3,
            )
        if g is not None:
            ax.scatter(
                g["time_mean"],
                g["n_parameters"],
                s=78,
                marker="o",
                facecolors="white",
                edgecolors=G_COLOR,
                linewidths=1.7,
                zorder=3,
            )

        # Rank labels are intentionally omitted: they overflowed the axes at
        # the top ranks. The rank is still recoverable from the CSV.
        plotted += 1

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(
        "Time to best validation quality (s)"
        if time_metric == "best"
        else "Total training time (s)"
    )
    ax.set_ylabel("Trainable parameters")
    task = DATASET_TASKS.get(dataset)
    ax.set_title(
        f"{dataset}" + (f" ({task})" if task else ""),
        fontsize=11,
    )
    ax.grid(True, which="both", alpha=0.25)

    if plotted == 0:
        ax.text(
            0.5,
            0.5,
            "No complete results",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color="0.4",
        )
    return plotted


def _legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0], marker="o", color=N_COLOR, markerfacecolor=N_COLOR,
            linestyle="none", markersize=8, label="N (Newton / NTN)",
        ),
        Line2D(
            [0], [0], marker="o", color=G_COLOR, markerfacecolor="white",
            markeredgewidth=1.6, linestyle="none", markersize=8,
            label="G (Gradient / GTN)",
        ),
        Line2D(
            [0], [0], color=FASTER_N_COLOR, linewidth=2.2,
            label="N faster",
        ),
        Line2D(
            [0], [0], color=FASTER_G_COLOR, linewidth=2.2,
            label="G faster",
        ),
    ]


def render(
    datasets_aggs: list[tuple[str, dict[tuple[str, int], dict]]],
    ranks: list[int],
    output_path: Path,
    time_metric: str = "best",
    png_path: Path | None = None,
) -> None:
    ncols = len(datasets_aggs)
    fig, axes = plt.subplots(
        1, ncols, figsize=(7.6 * ncols, 5.7), squeeze=False
    )
    for ax, (dataset, agg) in zip(axes[0], datasets_aggs):
        _draw_panel(ax, agg, ranks, dataset, time_metric)

    time_note = (
        "time to best validation quality"
        if time_metric == "best"
        else "total training time up to early stopping"
    )
    fig.suptitle(
        f"{MODEL_LABEL}, L={L_VALUE}: {time_note} vs trainable parameters",
        fontsize=12,
        y=0.99,
    )
    handles = _legend_handles()
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=9,
        bbox_to_anchor=(0.5, 0.945),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if png_path is None:
        png_path = output_path.with_suffix(".png")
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
    parser.add_argument("--run", action="store_true", help="Run missing configurations.")
    parser.add_argument("--force", action="store_true", help="Re-run even if complete.")
    parser.add_argument(
        "--jobs", type=int, default=1, help="Parallel run.py processes (default: 1)."
    )
    parser.add_argument(
        "--trainers",
        type=str,
        default="ntn,gtn",
        help="Comma-separated trainers (ntn, gtn or N, G).",
    )
    parser.add_argument(
        "--ranks",
        type=str,
        default=",".join(map(str, RANKS)),
        help=(
            "Comma-separated rank_pixel values "
            f"(default: {','.join(map(str, RANKS))})."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(map(str, SEEDS)),
        help=f"Comma-separated seeds (default: {','.join(map(str, SEEDS))}).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=",".join(DATASETS),
        help=(
            "Comma-separated dataset names for running. For plotting, all "
            f"datasets with results are drawn side by side (default: "
            f"{','.join(DATASETS)})."
        ),
    )
    parser.add_argument(
        "--time-metric",
        choices=["best", "total", "both"],
        default="both",
        help=(
            "best: wall time at the best-validation epoch; total: full run "
            "up to early stopping; both: draw both figures (default)."
        ),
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
        help=f"Directory for the generated figure (default: {IMAGES_DIR}).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=(
            "Dataset directory passed to run.py as +data_dir. "
            "Defaults to the loader's ~/data."
        ),
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Only run experiments."
    )
    return parser.parse_args()


def main() -> None:
    global OUTPUT_ROOT, IMAGES_DIR

    args = parse_args()
    OUTPUT_ROOT = args.output_root
    IMAGES_DIR = args.images_dir

    trainers = _normalise_trainers(_parse_list(args.trainers))
    ranks = _parse_int_list(args.ranks)
    seeds = _parse_int_list(args.seeds)

    datasets = _parse_list(args.dataset)
    if not datasets:
        raise SystemExit("No datasets requested.")

    pdf_dir = IMAGES_DIR / "pdf"
    aux_dir = IMAGES_DIR / "aux"

    jobs = [
        Job(
            trainer=trainer,
            dataset=dataset,
            model_cfg=MODEL_CFG,
            L=L_VALUE,
            R=rank,
            seed=seed,
        )
        for dataset in datasets
        for trainer in trainers
        for rank in ranks
        for seed in seeds
    ]
    print(
        f"Plan: {len(jobs)} runs = {len(datasets)} datasets x "
        f"{len(trainers)} trainers x {len(ranks)} ranks x {len(seeds)} seeds"
    )

    if args.run:
        run_sweep(
            jobs,
            force=args.force,
            max_workers=args.jobs,
            data_dir=args.data_dir,
        )

    if args.no_plot:
        return

    metrics = (
        ["best", "total"] if args.time_metric == "both" else [args.time_metric]
    )
    metric_suffix = {"best": "time_to_best", "total": "total_time"}

    aggs_by_metric: dict[
        str, list[tuple[str, dict[tuple[str, int], dict]]]
    ] = {}
    for metric in metrics:
        for dataset in datasets:
            agg = load_aggregate(
                dataset, trainers, ranks, seeds, time_metric=metric
            )
            if not agg:
                if metric == metrics[0]:
                    print(f"No complete results for {dataset}.")
                continue
            aggs_by_metric.setdefault(metric, []).append((dataset, agg))
            if metric == metrics[0]:
                write_csv(
                    agg, ranks, aux_dir / f"{OUTPUT_STEM}_{dataset}.csv"
                )

    if not aggs_by_metric:
        print("No complete results found. Re-run with --run.")
        return

    for metric, dataset_aggs in aggs_by_metric.items():
        suffix = metric_suffix[metric]
        for dataset, agg in dataset_aggs:
            stem = f"{OUTPUT_STEM}_{dataset}_{suffix}"
            render(
                [(dataset, agg)],
                ranks,
                pdf_dir / f"{stem}.pdf",
                time_metric=metric,
                png_path=aux_dir / f"{stem}.png",
            )

        if len(dataset_aggs) > 1:
            names = "_".join(dataset for dataset, _ in dataset_aggs)
            stem = f"{OUTPUT_STEM}_{names}_{suffix}"
            render(
                dataset_aggs,
                ranks,
                pdf_dir / f"{stem}.pdf",
                time_metric=metric,
                png_path=aux_dir / f"{stem}.png",
            )


if __name__ == "__main__":
    main()
