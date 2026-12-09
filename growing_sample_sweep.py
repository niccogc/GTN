#!/usr/bin/env python3
"""Sample-size sweep for polynomial / CPD / MPS growing comparisons.

Produces reference-style figures with:
  - colour = model  (Poly Regr, CPD, Grow CPD, (MPO)^2, Grow (MPO)^2)
  - line style/marker = number of training samples

Only the existing model implementations from ``growing_vs_mps`` are reused.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import growing_vs_mps as g  # noqa: E402

torch.set_default_dtype(torch.float64)

DEFAULT_DEGREES = list(range(1, 8))
DEFAULT_SEEDS = [42, 10090, 32874]
DEFAULT_SYNTHETIC_SIZES = [120, 330, 792, 1716, 3432]
DEFAULT_CONCRETE_SIZES = [120, 240, 360, 480, 600]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "growing_sample_out"
DEFAULT_JITTER = 0.0
DEFAULT_CPD_RANK = 16

MODEL_ORDER = ["full", "cpd", "grow_cpd", "mps", "growing"]
MODEL_LABELS = {
    "full": "Poly Regr",
    "cpd": "CPD",
    "grow_cpd": "Grow CPD",
    "mps": "MPS",
    "growing": "Grow MPS",
}
MODEL_COLORS = {
    "full": "#1f77b4",
    "cpd": "#e07b00",
    "grow_cpd": "#2ca02c",
    "mps": "#d62728",
    "growing": "#9467bd",
}
SIZE_STYLES = ["-", "--", ":", "-.", (0, (1, 1))]
SIZE_MARKERS = ["o", "x", "s", "+", "D"]


def _to_numpy(a):
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def synthetic_pool(target_degree, n_vars, max_train, noise, seed):
    """Generate a nested pool: fixed val/test tail, variable-size train prefix."""
    n_pool = int(max_train / 0.7) + 20
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_pool, n_vars))
    Phi = g.polynomial_features(X, target_degree)
    degrees = [0]
    for total in range(1, target_degree + 1):
        count = len(list(combinations_with_replacement(range(n_vars), total)))
        degrees.extend([total] * count)
    coeff_rng = np.random.default_rng(seed + 1)
    coeffs = coeff_rng.normal(size=Phi.shape[1]) * (0.6 ** np.asarray(degrees))
    y = Phi @ coeffs
    if noise > 0:
        y = y + rng.normal(0.0, noise, size=n_pool)
    perm = rng.permutation(n_pool)
    n_test = max(1, int(0.15 * n_pool))
    n_val = max(1, int(0.15 * n_pool))
    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_pool = perm[n_test + n_val :]
    return X, y, train_pool, val_idx, test_idx


def concrete_pool(seed):
    Xtr, ytr, Xva, yva, Xte, yte, info = g.concrete_data()
    Xtr = _to_numpy(Xtr)
    ytr = _to_numpy(ytr).reshape(-1)
    Xva = _to_numpy(Xva)
    yva = _to_numpy(yva).reshape(-1)
    Xte = _to_numpy(Xte)
    yte = _to_numpy(yte).reshape(-1)
    perm = np.random.default_rng(seed).permutation(len(ytr))
    return Xtr, ytr, perm, Xva, yva, Xte, yte


def _subset(X, y, idx):
    return X[idx], y[idx]


def run_models(Xtr, ytr, Xva, yva, Xte, yte, degree, seeds, cfg):
    """Return {model: {metric: [seed values]}} for one (sample_size, degree)."""
    out = {m: {k: [] for k in g.METRIC_KEYS} for m in MODEL_ORDER}
    for m in MODEL_ORDER:
        out[m]["seed"] = []

    for seed in seeds:
        candidates = {
            "growing": lambda: g.run_growing(
                Xtr, ytr, Xte, yte, degree, cfg["bond_dim"], seed,
                cfg["jitter"],
            ),
            "mps": lambda: g.run_generic_mps(
                Xtr, ytr, Xva, yva, Xte, yte, degree, cfg["bond_dim"],
                seed, cfg["jitter"],
            ),
            "grow_cpd": lambda: g.run_growing_cpd(
                Xtr, ytr, Xte, yte, degree, cfg["cpd_rank"], seed,
                cfg["jitter"],
            ),
            "cpd": lambda: g.run_cpd(
                Xtr, ytr, Xte, yte, degree, cfg["cpd_rank"], seed,
                cfg["jitter"],
            ),
            "full": lambda: g.full_polynomial_regression(
                Xtr, ytr, Xte, yte, degree
            ),
        }
        for model, fn in candidates.items():
            try:
                metrics = fn()
            except Exception as exc:  # singular systems at small sample sizes
                print(f"  warning: {model} seed={seed} failed: {exc}")
                continue
            for key in g.METRIC_KEYS:
                out[model][key].append(metrics[key])
            out[model]["seed"].append(seed)
    return out


def _run_rows(dataset_name, size, degree, res):
    rows = []
    for model in MODEL_ORDER:
        seeds = res[model].get("seed", [])
        for i, seed in enumerate(seeds):
            rows.append(
                {
                    "dataset": dataset_name,
                    "model": MODEL_LABELS[model],
                    "num_samples": size,
                    "degree": degree,
                    "seed": seed,
                    "r2_train": res[model]["r2_train"][i],
                    "r2_test": res[model]["r2_test"][i],
                    "rmse_train": res[model]["rmse_train"][i],
                    "rmse_test": res[model]["rmse_test"][i],
                }
            )
    return rows


def sweep_dataset(dataset_name, degrees, sample_sizes, seeds, cfg):
    results = {
        m: {s: {} for s in sample_sizes} for m in MODEL_ORDER
    }
    run_rows = []
    if dataset_name == "synthetic":
        X, y, train_pool, val_idx, test_idx = synthetic_pool(
            cfg["target_degree"],
            cfg["synthetic_vars"],
            max(sample_sizes),
            cfg["noise"],
            cfg["data_seed"],
        )
        Xva, yva = X[val_idx], y[val_idx]
        Xte, yte = X[test_idx], y[test_idx]
        for size in sample_sizes:
            idx = train_pool[: min(size, len(train_pool))]
            Xtr, ytr = X[idx], y[idx]
            for degree in degrees:
                res = run_models(Xtr, ytr, Xva, yva, Xte, yte, degree, seeds, cfg)
                for m in MODEL_ORDER:
                    results[m][size][degree] = res[m]
                run_rows.extend(_run_rows(dataset_name, size, degree, res))
                print(
                    f"{dataset_name} n={size:5d} degree={degree} | "
                    f"Grow MPS test R2={np.mean(res['growing']['r2_test']):.4f} | "
                    f"Grow CPD test R2={np.mean(res['grow_cpd']['r2_test']):.4f} | "
                    f"Poly test R2={np.mean(res['full']['r2_test']):.4f}"
                )
    else:
        X, y, perm, Xva, yva, Xte, yte = concrete_pool(cfg["data_seed"])
        for size in sample_sizes:
            idx = perm[: min(size, len(perm))]
            Xtr, ytr = X[idx], y[idx]
            for degree in degrees:
                res = run_models(Xtr, ytr, Xva, yva, Xte, yte, degree, seeds, cfg)
                for m in MODEL_ORDER:
                    results[m][size][degree] = res[m]
                run_rows.extend(_run_rows(dataset_name, size, degree, res))
                print(
                    f"{dataset_name} n={size:5d} degree={degree} | "
                    f"Grow MPS test R2={np.mean(res['growing']['r2_test']):.4f} | "
                    f"Grow CPD test R2={np.mean(res['grow_cpd']['r2_test']):.4f} | "
                    f"Poly test R2={np.mean(res['full']['r2_test']):.4f}"
                )
    return results, run_rows


def _mean_std(x):
    a = np.asarray(x, dtype=float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def plot_figure(results, degrees, sample_sizes, title, output_path, metric):
    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    metric_label = "$R^2$" if metric == "r2" else "RMSE"
    split = "test"

    for model in MODEL_ORDER:
        color = MODEL_COLORS[model]
        for sidx, size in enumerate(sample_sizes):
            means, lowers, uppers = [], [], []
            for degree in degrees:
                vals = np.asarray(
                    results[model][size][degree][f"{metric}_{split}"],
                    dtype=float,
                )
                if vals.size == 0:
                    means.append(np.nan)
                    lowers.append(np.nan)
                    uppers.append(np.nan)
                    continue
                if metric == "rmse":
                    logs = np.log10(np.maximum(vals, 1e-16))
                    m = float(logs.mean())
                    s = float(logs.std(ddof=1)) if logs.size > 1 else 0.0
                    means.append(10.0**m)
                    lowers.append(10.0 ** (m - s))
                    uppers.append(10.0 ** (m + s))
                else:
                    m = float(vals.mean())
                    s = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
                    means.append(m)
                    lowers.append(m - s)
                    uppers.append(m + s)

            x = np.asarray(degrees, dtype=float)
            style = SIZE_STYLES[sidx % len(SIZE_STYLES)]
            marker = SIZE_MARKERS[sidx % len(SIZE_MARKERS)]
            ax.plot(
                x,
                means,
                linestyle=style,
                marker=marker,
                markersize=4,
                linewidth=1.3,
                color=color,
                alpha=0.9,
            )
            if any(np.isfinite(lowers)) and any(np.isfinite(uppers)):
                ax.fill_between(
                    x,
                    lowers,
                    uppers,
                    color=color,
                    alpha=0.10,
                    linewidth=0,
                )

    ax.set_xlabel("Model Degree")
    ax.set_xticks(degrees)
    ax.grid(True, alpha=0.3)
    if metric == "rmse":
        ax.set_yscale("log")
    else:
        ax.axhline(0.0, color="0.45", linestyle=":", linewidth=1.0)

    model_handles = [
        plt.Line2D([0], [0], color=MODEL_COLORS[m], linewidth=2, label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    size_handles = [
        plt.Line2D(
            [0],
            [0],
            color="0.3",
            linestyle=SIZE_STYLES[i % len(SIZE_STYLES)],
            marker=SIZE_MARKERS[i % len(SIZE_MARKERS)],
            markersize=6,
            linewidth=1.3,
            label=f"{size}",
        )
        for i, size in enumerate(sample_sizes)
    ]
    header_model = plt.Line2D([0], [0], color="none", label="Model")
    header_size = plt.Line2D([0], [0], color="none", label="Num samples")
    handles = [header_model] + model_handles + [header_size] + size_handles
    ax.legend(
        handles=handles,
        loc="lower left",
        fontsize=7.5,
        frameon=True,
        handlelength=2.2,
    )
    ax.set_title(f"Test {metric_label} for {title}", fontsize=11)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--degrees", default=",".join(map(str, DEFAULT_DEGREES)))
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--synthetic-sizes", default=",".join(map(str, DEFAULT_SYNTHETIC_SIZES)))
    p.add_argument("--concrete-sizes", default=",".join(map(str, DEFAULT_CONCRETE_SIZES)))
    p.add_argument("--synthetic-vars", type=int, default=4)
    p.add_argument("--target-degree", type=int, default=3)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--identity-nodes", type=int, default=10)
    p.add_argument("--bond-dim", type=int, default=8)
    p.add_argument("--cpd-rank", type=int, default=DEFAULT_CPD_RANK)
    p.add_argument("--jitter", type=float, default=DEFAULT_JITTER)
    p.add_argument("--random-first", action="store_true")
    p.add_argument("--data-seed", type=int, default=12345)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--only", choices=["synthetic", "concrete", "both"], default="both")
    return p.parse_args()


def _ints(text):
    return [int(v) for v in text.split(",") if v.strip()]


def main():
    args = parse_args()
    degrees = _ints(args.degrees)
    seeds = _ints(args.seeds)
    cfg = {
        "synthetic_vars": args.synthetic_vars,
        "target_degree": args.target_degree,
        "noise": args.noise,
        "identity_nodes": args.identity_nodes,
        "bond_dim": args.bond_dim,
        "cpd_rank": args.cpd_rank,
        "jitter": args.jitter,
        "random_first": args.random_first,
        "data_seed": args.data_seed,
    }
    out = {}
    all_rows = []
    if args.only in ("synthetic", "both"):
        sizes = _ints(args.synthetic_sizes)
        res, rows = sweep_dataset("synthetic", degrees, sizes, seeds, cfg)
        out["synthetic"] = res
        all_rows.extend(rows)
        base = f"degree-{args.target_degree} polynomial, {args.synthetic_vars} vars"
        for metric, label in (("r2", "$R^2$"), ("rmse", "RMSE")):
            plot_figure(
                res,
                degrees,
                sizes,
                base,
                args.output_dir / f"sample_sweep_synthetic_{metric}.pdf",
                metric,
            )

    if args.only in ("concrete", "both"):
        sizes = _ints(args.concrete_sizes)
        res, rows = sweep_dataset("concrete", degrees, sizes, seeds, cfg)
        out["concrete"] = res
        all_rows.extend(rows)
        for metric, label in (("r2", "$R^2$"), ("rmse", "RMSE")):
            plot_figure(
                res,
                degrees,
                sizes,
                "Concrete",
                args.output_dir / f"sample_sweep_concrete_{metric}.pdf",
                metric,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "sample_sweep_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {args.output_dir / 'sample_sweep_results.json'}")

    csv_path = args.output_dir / "sample_sweep_runs.csv"
    fieldnames = [
        "dataset",
        "model",
        "num_samples",
        "degree",
        "seed",
        "r2_train",
        "r2_test",
        "rmse_train",
        "rmse_test",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved: {csv_path}")

    config_path = args.output_dir / "sample_sweep_config.json"
    with open(config_path, "w") as f:
        json.dump(
            {
                "args": vars(args),
                "degrees": degrees,
                "seeds": seeds,
                "config": cfg,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"Saved: {config_path}")


if __name__ == "__main__":
    main()
