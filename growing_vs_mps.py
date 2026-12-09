#!/usr/bin/env python3
"""Compare the growing-polynomial MPS against a generic MPS trained with NTN.

Two figures are produced:

1. ``growing_vs_mps_synthetic.pdf`` — exact polynomial targets, degree 1..7.
2. ``growing_vs_mps_concrete.pdf``  — real Concrete dataset, degree 1..7.

In both cases the models receive the *same* training budget: one left-to-right
half sweep, i.e. each trainable node is updated once. The growing method only
updates the random right block; the generic MPS updates all of its nodes.

Each site receives the same input vector repeated at every site, with a bias
appended (``create_inputs(..., append_bias=True)``), exactly as the other
methods. ``L`` is the degree: the trainable block has ``L`` sites, each carrying
``[inputs, 1]``, so the MPS spans monomials up to degree ``L``. The generic MPS
also uses ``L = degree`` trainable sites, with the same bond dimension. The
growing model additionally has a fixed identity prefix (``--identity-nodes``)
that only passes the bias; it does not increase the degree.

The synthetic experiment uses **4 variables** by default and a fixed random
polynomial of degree ``--target-degree`` (default 3), with **no noise** by
default (``--noise`` can add some).  The swept ``degree`` is the *model*
degree.  The growing method stops as soon as it solves the training data: once
the residual is zero, further Newton updates cannot change the model.  Pass
``--full`` to add the standard full polynomial regression baseline
(``torch.linalg.lstsq``).

Run from the repository root:

    nix develop -c .venv/bin/python growing_vs_mps.py --full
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
import quimb.tensor as qt
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from growing_polynomial import build_mps, polynomial  # noqa: E402
from model.base.NTN import NTN  # noqa: E402
from model.losses import MSELoss  # noqa: E402
from model.standard.MPO2_models import MPO2  # noqa: E402
from model.standard.CPD import CPDA  # noqa: E402
from model.utils import (  # noqa: E402
    REGRESSION_METRICS,
    compute_quality,
    create_inputs,
)
from utils.dataset_loader import load_dataset  # noqa: E402

torch.set_default_dtype(torch.float64)

DEFAULT_DEGREES = list(range(1, 8))
DEFAULT_SEEDS = [42, 10090, 32874, 47311, 47303]
DEFAULT_IDENTITY_NODES = 10
DEFAULT_BOND_DIM = 8
DEFAULT_CPD_RANK = 16
DEFAULT_JITTER = 0.0
SOLVE_RMSE_TOL = 1e-10
DEFAULT_SYNTHETIC_SAMPLES = 400
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "growing_vs_mps_out"

MODEL_COLORS = {
    "growing": "#1f77b4",
    "mps": "#e07b00",
    "full": "#2ca02c",
    "cpd": "#d62728",
    "grow_cpd": "#9467bd",
}
MARKERS = {
    "growing": "o",
    "mps": "s",
    "full": "^",
    "cpd": "v",
    "grow_cpd": "D",
}
METRIC_KEYS = ("r2_train", "r2_test", "rmse_train", "rmse_test")


# =============================================================================
# Data helpers
# =============================================================================


def _as_tensor(a) -> torch.Tensor:
    if torch.is_tensor(a):
        return a.to(dtype=torch.get_default_dtype())
    return torch.as_tensor(a, dtype=torch.get_default_dtype())


def make_loader(X, y, labels, batch_size=None):
    X = _as_tensor(X)
    y = _as_tensor(y)
    if y.ndim == 1:
        y = y.unsqueeze(1)
    return create_inputs(
        X,
        y,
        input_labels=labels,
        output_labels=["out"],
        batch_size=batch_size or len(y),
        append_bias=True,
    )


def split_synthetic(x: np.ndarray, y: np.ndarray, seed: int = 12345):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test = max(1, int(0.15 * len(y)))
    n_val = max(1, int(0.15 * len(y)))
    test_idx = idx[:n_test]
    val_idx = idx[n_test : n_test + n_val]
    train_idx = idx[n_test + n_val :]
    return (
        x[train_idx],
        y[train_idx],
        x[val_idx],
        y[val_idx],
        x[test_idx],
        y[test_idx],
    )


def synthetic_data(
    target_degree: int,
    n_samples: int,
    n_vars: int = 4,
    noise: float = 0.1,
    seed: int = 12345,
):
    """Random multivariate polynomial of fixed total degree, plus noise."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, n_vars))
    Phi = polynomial_features(X, target_degree)

    degrees = [0]
    for total in range(1, target_degree + 1):
        count = len(
            list(combinations_with_replacement(range(n_vars), total))
        )
        degrees.extend([total] * count)

    coeff_rng = np.random.default_rng(seed + 1)
    coeffs = coeff_rng.normal(size=Phi.shape[1]) * (
        0.6 ** np.asarray(degrees)
    )
    y = Phi @ coeffs
    if noise > 0:
        y = y + rng.normal(0.0, noise, size=n_samples)
    return split_synthetic(X, y, seed=seed), coeffs


def concrete_data():
    data, info = load_dataset("concrete", device="cpu")
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    return X_train, y_train, X_val, y_val, X_test, y_test, info


# =============================================================================
# Full polynomial regression baseline (torch least squares)
# =============================================================================


def _to_numpy(a) -> np.ndarray:
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def polynomial_features(X, degree: int) -> np.ndarray:
    """All monomials of total degree <= degree, including the constant."""
    X = _to_numpy(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n_samples, n_features = X.shape
    columns = [np.ones(n_samples, dtype=float)]
    for total_degree in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n_features), total_degree):
            columns.append(np.prod(X[:, combo], axis=1))
    return np.stack(columns, axis=1)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _metric_dict_from_preds(y_train, y_test, pred_train, pred_test):
    return {
        "r2_train": _r2(y_train, pred_train),
        "r2_test": _r2(y_test, pred_test),
        "rmse_train": _rmse(y_train, pred_train),
        "rmse_test": _rmse(y_test, pred_test),
    }


def _metric_dict_from_scores(train_scores, test_scores):
    return {
        "r2_train": float(compute_quality(train_scores)),
        "r2_test": float(compute_quality(test_scores)),
        "rmse_train": float(
            np.sqrt(max(float(train_scores["loss"]), 0.0))
        ),
        "rmse_test": float(np.sqrt(max(float(test_scores["loss"]), 0.0))),
    }


def full_polynomial_regression(
    X_train,
    y_train,
    X_test,
    y_test,
    degree: int,
    standardize: bool = True,
):
    """Standard full polynomial regression solved with torch.linalg.lstsq."""
    X_train = _to_numpy(X_train)
    X_test = _to_numpy(X_test)
    y_train = _to_numpy(y_train).reshape(-1)
    y_test = _to_numpy(y_test).reshape(-1)

    if standardize:
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0)
        std[std == 0] = 1.0
        X_train = (X_train - mean) / std
        X_test = (X_test - mean) / std

    Phi_train = torch.as_tensor(
        polynomial_features(X_train, degree), dtype=torch.get_default_dtype()
    )
    Phi_test = torch.as_tensor(
        polynomial_features(X_test, degree), dtype=torch.get_default_dtype()
    )
    y = torch.as_tensor(
        y_train.reshape(-1, 1), dtype=torch.get_default_dtype()
    )
    # torch.linalg.lstsq solves min ||Phi @ coef - y||_2.
    coef = torch.linalg.lstsq(Phi_train, y).solution
    pred_train = (Phi_train @ coef).detach().cpu().numpy()
    pred_test = (Phi_test @ coef).detach().cpu().numpy()
    return _metric_dict_from_preds(y_train, y_test, pred_train, pred_test)


# =============================================================================
# Models
# =============================================================================


def run_growing(
    X_train,
    y_train,
    X_test,
    y_test,
    degree: int,
    bond_dim: int,
    seed: int,
    jitter: float,
):
    torch.manual_seed(seed)
    n_identity = max(0, degree - 1)
    n_random = 1  # only the last node is random
    L = n_identity + n_random
    phys_dim = int(X_train.shape[1]) + 1  # appended bias
    labels = [f"x{i}" for i in range(L)]

    tn, train_tags, _ = build_mps(
        n_identity=n_identity,
        n_random=n_random,
        bond_dim=bond_dim,
        phys_dim=phys_dim,
        out_dim=1,
        init_std=1.0,
        seed=seed,
        train_identity=True,
        bias_index=phys_dim - 1,
        random_first=False,
    )

    train_loader = make_loader(X_train, y_train, labels)
    test_loader = make_loader(X_test, y_test, labels)

    ntn = NTN(
        tn=tn,
        output_dims=["out"],
        input_dims=labels,
        loss=MSELoss(),
        data_stream=train_loader,
    )
    for tag in train_tags:
        with torch.no_grad():
            ntn.update_tn_node(tag, regularize=True, jitter=jitter)

    train_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=train_loader)
    test_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=test_loader)
    return _metric_dict_from_scores(train_scores, test_scores)


def build_growing_cpd(
    n_identity: int,
    n_random: int,
    bond_dim: int,
    phys_dim: int,
    out_dim: int,
    init_std: float,
    seed: int,
    bias_index: int,
    random_first: bool = False,
):
    """CPD analogue of the growing MPS: bias-only identity prefix + random block."""
    torch.manual_seed(seed)
    L = n_identity + n_random
    tensors = []
    for i in range(L):
        is_identity = i < n_identity and not (random_first and i == 0)
        is_output = i == L - 1
        if L == 1:
            shape = (phys_dim, out_dim)
            inds = (f"x{i}", "out")
        elif is_output:
            shape = (phys_dim, bond_dim, out_dim)
            inds = (f"x{i}", "r", "out")
        else:
            shape = (phys_dim, bond_dim)
            inds = (f"x{i}", "r")

        if is_identity:
            data = torch.zeros(*shape)
            data[bias_index, :] = 1.0
            tags = {f"Node{i}", "NT"}
        else:
            data = torch.randn(*shape)
            data = data / data.norm() * init_std
            tags = {f"Node{i}"}
        tensors.append(qt.Tensor(data=data, inds=inds, tags=tags))

    tn = qt.TensorNetwork(tensors)
    train_tags = [f"Node{i}" for i in range(n_identity, L)]
    if random_first and n_identity > 0:
        train_tags.insert(0, "Node0")
    return tn, train_tags


def run_growing_cpd(
    X_train,
    y_train,
    X_test,
    y_test,
    degree: int,
    bond_dim: int,
    seed: int,
    jitter: float,
):
    torch.manual_seed(seed)
    n_identity = max(0, degree - 1)
    n_random = 1
    L = n_identity + n_random
    phys_dim = int(X_train.shape[1]) + 1
    labels = [f"x{i}" for i in range(L)]

    tn, _ = build_growing_cpd(
        n_identity,
        n_random,
        bond_dim,
        phys_dim,
        1,
        1.0,
        seed,
        bias_index=phys_dim - 1,
        random_first=False,
    )
    train_loader = make_loader(X_train, y_train, labels)
    test_loader = make_loader(X_test, y_test, labels)
    ntn = NTN(
        tn=tn,
        output_dims=["out"],
        input_dims=labels,
        loss=MSELoss(),
        data_stream=train_loader,
    )
    for i in range(L):
        with torch.no_grad():
            ntn.update_tn_node(f"Node{i}", regularize=True, jitter=jitter)
    train_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=train_loader)
    test_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=test_loader)
    return _metric_dict_from_scores(train_scores, test_scores)


def run_cpd(
    X_train,
    y_train,
    X_test,
    y_test,
    degree: int,
    bond_dim: int,
    seed: int,
    jitter: float,
):
    torch.manual_seed(seed)
    phys_dim = int(X_train.shape[1]) + 1
    model = CPDA(
        L=degree,
        bond_dim=bond_dim,
        phys_dim=phys_dim,
        output_dim=1,
        init_strength=0.1,
    )
    labels = model.input_labels
    train_loader = make_loader(X_train, y_train, labels)
    test_loader = make_loader(X_test, y_test, labels)
    ntn = NTN(
        tn=model.tn,
        output_dims=model.output_dims,
        input_dims=model.input_dims,
        loss=MSELoss(),
        data_stream=train_loader,
    )
    for i in range(degree):
        with torch.no_grad():
            ntn.update_tn_node(f"Node{i}", regularize=True, jitter=jitter)
        train_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=train_loader)
        if float(np.sqrt(max(float(train_scores["loss"]), 0.0))) <= SOLVE_RMSE_TOL:
            break
    train_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=train_loader)
    test_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=test_loader)
    return _metric_dict_from_scores(train_scores, test_scores)


def run_generic_mps(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    degree: int,
    bond_dim: int,
    seed: int,
    jitter: float,
):
    torch.manual_seed(seed)
    L = degree  # L = degree: one trainable site per polynomial degree
    phys_dim = int(X_train.shape[1]) + 1  # appended bias

    model = MPO2(
        L=L,
        bond_dim=bond_dim,
        phys_dim=phys_dim,
        output_dim=1,
        init_strength=0.1,
    )
    labels = model.input_labels

    train_loader = make_loader(X_train, y_train, labels)
    test_loader = make_loader(X_test, y_test, labels)

    ntn = NTN(
        tn=model.tn,
        output_dims=model.output_dims,
        input_dims=model.input_dims,
        loss=MSELoss(),
        data_stream=train_loader,
    )

    # Same budget as the growing method: one left-to-right half sweep.
    for i in range(L):
        with torch.no_grad():
            ntn.update_tn_node(f"Node{i}", regularize=True, jitter=jitter)
        train_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=train_loader)
        if float(np.sqrt(max(float(train_scores["loss"]), 0.0))) <= SOLVE_RMSE_TOL:
            break

    train_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=train_loader)
    test_scores = ntn.evaluate(REGRESSION_METRICS, data_stream=test_loader)
    return _metric_dict_from_scores(train_scores, test_scores)


# =============================================================================
# Sweep + plotting
# =============================================================================


def sweep(
    dataset_name: str,
    degrees: list[int],
    seeds: list[int],
    n_identity: int,
    bond_dim: int,
    cpd_rank: int,
    jitter: float,
    n_samples: int,
    n_vars: int,
    target_degree: int,
    noise: float,
    include_full: bool,
    random_first: bool,
):
    growing = {d: {k: [] for k in METRIC_KEYS} for d in degrees}
    generic = {d: {k: [] for k in METRIC_KEYS} for d in degrees}
    full = {d: {k: [] for k in METRIC_KEYS} for d in degrees}
    cpd = {d: {k: [] for k in METRIC_KEYS} for d in degrees}
    grow_cpd = {d: {k: [] for k in METRIC_KEYS} for d in degrees}
    grow_solved = {s: False for s in seeds}
    grow_last = {}
    cpd_solved = {s: False for s in seeds}
    cpd_last = {}
    run_rows = []
    full_metrics_by_degree = {}

    for degree in degrees:
        if dataset_name == "synthetic":
            (Xtr, ytr, Xva, yva, Xte, yte), _ = synthetic_data(
                target_degree, n_samples, n_vars, noise
            )
        elif dataset_name == "concrete":
            Xtr, ytr, Xva, yva, Xte, yte, _ = concrete_data()
        else:
            raise ValueError(dataset_name)

        if include_full:
            full_metrics = full_polynomial_regression(
                Xtr, ytr, Xte, yte, degree
            )
            full_metrics_by_degree[degree] = full_metrics
            for key in METRIC_KEYS:
                full[degree][key].append(full_metrics[key])

        for seed in seeds:
            grow_metrics = run_growing(
                Xtr, ytr, Xte, yte, degree, bond_dim, seed, jitter
            )
            mps_metrics = run_generic_mps(
                Xtr,
                ytr,
                Xva,
                yva,
                Xte,
                yte,
                degree,
                bond_dim,
                seed,
                jitter,
            )
            grow_cpd_metrics = run_growing_cpd(
                Xtr, ytr, Xte, yte, degree, cpd_rank, seed, jitter
            )
            cpd_metrics = run_cpd(
                Xtr, ytr, Xte, yte, degree, cpd_rank, seed, jitter
            )
            for key in METRIC_KEYS:
                growing[degree][key].append(grow_metrics[key])
                generic[degree][key].append(mps_metrics[key])
                grow_cpd[degree][key].append(grow_cpd_metrics[key])
                cpd[degree][key].append(cpd_metrics[key])

            for label, metrics in (
                ("Grow MPS", grow_metrics),
                ("MPS", mps_metrics),
                ("Grow CPD", grow_cpd_metrics),
                ("CPD", cpd_metrics),
                ("Poly Regr", full_metrics_by_degree.get(degree)),
            ):
                if metrics is None:
                    continue
                run_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": label,
                        "degree": degree,
                        "seed": seed,
                        **{k: metrics[k] for k in METRIC_KEYS},
                    }
                )

        extra = ""
        if include_full:
            extra = (
                f" | full R2 train/test={full[degree]['r2_train'][0]:.4f}/"
                f"{full[degree]['r2_test'][0]:.4f}"
                f" RMSE train/test={full[degree]['rmse_train'][0]:.3e}/"
                f"{full[degree]['rmse_test'][0]:.3e}"
            )
        print(
            f"{dataset_name:<9} degree={degree} | "
            f"growing R2 train/test={np.mean(growing[degree]['r2_train']):.4f}/"
            f"{np.mean(growing[degree]['r2_test']):.4f}"
            f" RMSE test={np.mean(growing[degree]['rmse_test']):.3e} | "
            f"generic R2 train/test={np.mean(generic[degree]['r2_train']):.4f}/"
            f"{np.mean(generic[degree]['r2_test']):.4f}"
            f" RMSE test={np.mean(generic[degree]['rmse_test']):.3e}"
            f"{extra}"
        )

    return (
        growing,
        generic,
        cpd,
        grow_cpd,
        (full if include_full else None),
        run_rows,
    )


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    return arr.mean(), (arr.std(ddof=1) if len(arr) > 1 else 0.0)


def plot_comparison(
    growing,
    generic,
    degrees,
    title,
    output_path: Path,
    full=None,
    cpd=None,
    grow_cpd=None,
    metric: str = "r2",
):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
    metric_label = "$R^2$" if metric == "r2" else "RMSE"

    series = []
    if full is not None:
        series.append(
            ("full", full, "Poly Regr", MODEL_COLORS["full"])
        )
    if cpd is not None:
        series.append(
            ("cpd", cpd, "CPD", MODEL_COLORS["cpd"])
        )
    if grow_cpd is not None:
        series.append(
            (
                "grow_cpd",
                grow_cpd,
                "Grow CPD",
                MODEL_COLORS["grow_cpd"],
            )
        )
    series.extend(
        [
            ("mps", generic, "MPS", MODEL_COLORS["mps"]),
            (
                "growing",
                growing,
                "Grow MPS",
                MODEL_COLORS["growing"],
            ),
        ]
    )

    for ax, split, split_title in zip(
        axes, ("train", "test"), (f"Train {metric_label}", f"Test {metric_label}")
    ):
        offsets = {
            "full": -0.08,
            "cpd": -0.04,
            "grow_cpd": 0.0,
            "mps": 0.04,
            "growing": 0.08,
        }
        for key, data, label, color in series:
            means, stds = [], []
            for degree in degrees:
                mean, std = _mean_std(data[degree][f"{metric}_{split}"])
                means.append(mean)
                stds.append(std)
            if metric == "rmse":
                means = np.maximum(np.asarray(means), 1e-16)
                stds = np.asarray(stds)
            hollow = key in ("growing", "grow_cpd")
            ax.errorbar(
                np.asarray(degrees, dtype=float) + offsets.get(key, 0.0),
                means,
                yerr=stds,
                marker=MARKERS[key],
                markerfacecolor="none" if hollow else color,
                markeredgecolor=color,
                markeredgewidth=1.6 if hollow else 0.8,
                markersize=7,
                color=color,
                linewidth=2,
                capsize=3,
                label=label,
            )
        ax.set_xlabel("degree")
        ax.set_title(split_title)
        ax.set_xticks(degrees)
        ax.set_xlim(min(degrees) - 0.25, max(degrees) + 0.25)
        ax.grid(True, alpha=0.3)
        if metric == "rmse":
            ax.set_yscale("log")
            ax.set_ylabel("RMSE")
        else:
            ax.axhline(0.0, color="0.45", linestyle=":", linewidth=1.0)

    if metric == "r2":
        all_values = []
        for _, data, _, _ in series:
            for degree in degrees:
                for split in ("train", "test"):
                    mean, std = _mean_std(data[degree][f"r2_{split}"])
                    all_values.extend([mean - std, mean + std])
        y_min = min(all_values)
        if y_min < -10:
            # Full polynomial regression can blow up on test data; symlog keeps
            # both that failure and the near-zero MPS curves visible.
            for ax in axes:
                ax.set_yscale("symlog", linthresh=1.0)
            axes[0].set_ylim(y_min - 1.0, 1.2)
        else:
            axes[0].set_ylim(min(-0.05, y_min - 0.05), 1.05)
        axes[0].set_ylabel("$R^2$")

    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# =============================================================================
# CLI
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--degrees",
        type=str,
        default=",".join(map(str, DEFAULT_DEGREES)),
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(map(str, DEFAULT_SEEDS)),
    )
    parser.add_argument("--identity-nodes", type=int, default=DEFAULT_IDENTITY_NODES)
    parser.add_argument("--bond-dim", type=int, default=DEFAULT_BOND_DIM)
    parser.add_argument(
        "--cpd-rank",
        type=int,
        default=DEFAULT_CPD_RANK,
        help="CPD rank (separate from the MPS bond dimension).",
    )
    parser.add_argument(
        "--random-first",
        action="store_true",
        help="Randomize (and train) the first tensor instead of fixing it to bias-only.",
    )
    parser.add_argument("--jitter", type=float, default=DEFAULT_JITTER)
    parser.add_argument("--samples", type=int, default=DEFAULT_SYNTHETIC_SAMPLES)
    parser.add_argument(
        "--synthetic-vars",
        type=int,
        default=4,
        help="Number of variables in the synthetic polynomial (default: 4).",
    )
    parser.add_argument(
        "--target-degree",
        type=int,
        default=3,
        help="True degree of the synthetic polynomial (default: 3).",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Gaussian noise std added to the synthetic target (default: 0).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also fit standard full polynomial regression with torch.linalg.lstsq.",
    )
    parser.add_argument(
        "--only",
        choices=["synthetic", "concrete", "both"],
        default="both",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    degrees = [int(v) for v in args.degrees.split(",") if v.strip()]
    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]

    results = {}
    all_run_rows = []
    if args.only in ("synthetic", "both"):
        growing, generic, cpd, grow_cpd, full, rows = sweep(
            "synthetic",
            degrees,
            seeds,
            args.identity_nodes,
            args.bond_dim,
            args.cpd_rank,
            args.jitter,
            args.samples,
            args.synthetic_vars,
            args.target_degree,
            args.noise,
            args.full,
            args.random_first,
        )
        results["synthetic"] = {
            "growing": growing,
            "generic": generic,
            "cpd": cpd,
            "grow_cpd": grow_cpd,
            "full": full,
        }
        all_run_rows.extend(rows)
        for metric, metric_label in (
            ("r2", "$R^2$"),
            ("rmse", "RMSE"),
        ):
            plot_comparison(
                growing,
                generic,
                degrees,
                f"Random degree-{args.target_degree} polynomial "
                f"({args.synthetic_vars} vars, noise={args.noise}): "
                f"{metric_label} vs model degree",
                args.output_dir / f"growing_vs_mps_synthetic_{metric}.pdf",
                full=full,
                cpd=cpd,
                grow_cpd=grow_cpd,
                metric=metric,
            )

    if args.only in ("concrete", "both"):
        growing, generic, cpd, grow_cpd, full, rows = sweep(
            "concrete",
            degrees,
            seeds,
            args.identity_nodes,
            args.bond_dim,
            args.cpd_rank,
            args.jitter,
            args.samples,
            args.synthetic_vars,
            args.target_degree,
            args.noise,
            args.full,
            args.random_first,
        )
        results["concrete"] = {
            "growing": growing,
            "generic": generic,
            "cpd": cpd,
            "grow_cpd": grow_cpd,
            "full": full,
        }
        all_run_rows.extend(rows)
        for metric, metric_label in (
            ("r2", "$R^2$"),
            ("rmse", "RMSE"),
        ):
            plot_comparison(
                growing,
                generic,
                degrees,
                f"Concrete: {metric_label} vs degree (train vs test)",
                args.output_dir / f"growing_vs_mps_concrete_{metric}.pdf",
                full=full,
                cpd=cpd,
                grow_cpd=grow_cpd,
                metric=metric,
            )

    summary_path = args.output_dir / "growing_vs_mps_results.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {summary_path}")

    runs_path = args.output_dir / "growing_vs_mps_runs.csv"
    fieldnames = [
        "dataset",
        "model",
        "degree",
        "seed",
        "r2_train",
        "r2_test",
        "rmse_train",
        "rmse_test",
    ]
    with open(runs_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_run_rows)
    print(f"Saved: {runs_path}")


if __name__ == "__main__":
    main()
