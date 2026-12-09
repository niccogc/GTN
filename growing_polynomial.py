#!/usr/bin/env python3
"""Growing-polynomial MPS trained with a single left-to-right Newton sweep.

Idea
----
Every site receives the same input vector, repeated, with a bias appended:
``[x_1, ..., x_d, 1]``.  The first ``--identity-nodes`` sites are fixed to the
identity on the bond/rank and to zero on every non-bias component, so initially
they only propagate the constant term.  The last ``--random-nodes`` sites are
randomly initialized.  Training then applies one Newton update to each node of
that random block, from left to right, and stops: a half sweep in which every
node is learned exactly once.

For a univariate input the ``--random-nodes`` sites span monomials up to that
degree; each site can contribute the ``x`` component, so the basis is
``{1, x, ..., x^R}`` for ``R = --random-nodes``.

The script is standalone: it does not use Hydra, the model registry, or the
normal experiment runner.  Run it from the repository root:

    .venv/bin/python growing_polynomial.py

Useful overrides:

    .venv/bin/python growing_polynomial.py \
        --identity-nodes 10 --random-nodes 10 \
        --coeffs 1,-2,0.5,0.1 --samples 200

    .venv/bin/python growing_polynomial.py --csv my_data.csv --x-col 0 --y-col 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import quimb.tensor as qt
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.base.NTN import NTN  # noqa: E402
from model.builder import Inputs  # noqa: E402
from model.losses import MSELoss  # noqa: E402
from model.utils import (  # noqa: E402
    REGRESSION_METRICS,
    compute_quality,
    create_inputs,
)

torch.set_default_dtype(torch.float64)
# Small networks: greedy is faster than the cached hyper-optimizer.
qt.set_contract_strategy("greedy")

# =============================================================================
# Defaults
# =============================================================================

DEFAULT_IDENTITY_NODES = 10
DEFAULT_RANDOM_NODES = 10
DEFAULT_BOND_DIM = 2
DEFAULT_INIT_STD = 1.0
DEFAULT_JITTER = 1e-8
DEFAULT_COEFFS = [1.0, -2.0, 0.5, 0.1]  # 1 - 2x + 0.5x^2 + 0.1x^3
DEFAULT_X_MIN = -1.0
DEFAULT_X_MAX = 1.0
DEFAULT_SAMPLES = 200
DEFAULT_NOISE = 0.0
DEFAULT_SEED = 42
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "growing_polynomial_out"


# =============================================================================
# MPS construction
# =============================================================================


def _site_shape_and_inds(i: int, L: int, bond_dim: int, phys_dim: int, out_dim: int):
    if L == 1:
        return (phys_dim, out_dim), (f"x{i}", "out")
    if i == 0:
        return (phys_dim, bond_dim), (f"x{i}", f"b{i}")
    if i == L - 1:
        return (bond_dim, phys_dim, out_dim), (f"b{i - 1}", f"x{i}", "out")
    return (bond_dim, phys_dim, bond_dim), (f"b{i - 1}", f"x{i}", f"b{i}")


def _identity_data(
    i: int,
    L: int,
    bond_dim: int,
    phys_dim: int,
    out_dim: int,
    bias_index: int,
):
    """Identity on the rank and zero on every non-bias input component."""
    shape, _ = _site_shape_and_inds(i, L, bond_dim, phys_dim, out_dim)
    data = torch.zeros(*shape)
    if L == 1:
        data[bias_index, 0] = 1.0
    elif i == 0:
        data[bias_index, 0] = 1.0
    elif i == L - 1:
        data[0, bias_index, 0] = 1.0
    else:
        for r in range(bond_dim):
            data[r, bias_index, r] = 1.0
    return data


def _random_data(
    i: int,
    L: int,
    bond_dim: int,
    phys_dim: int,
    out_dim: int,
    init_std: float,
):
    shape, _ = _site_shape_and_inds(i, L, bond_dim, phys_dim, out_dim)
    data = torch.randn(*shape)
    # Normalize each random tensor so the initial function does not vanish
    # through a long random block. `init_std` is the target Frobenius norm.
    return data / data.norm() * init_std


def build_mps(
    n_identity: int,
    n_random: int,
    bond_dim: int,
    phys_dim: int,
    out_dim: int,
    init_std: float,
    seed: int,
    train_identity: bool,
    bias_index: int = 0,
    random_first: bool = False,
):
    """Return (tensor_network, trainable_tags, all_tags)."""
    torch.manual_seed(seed)
    L = n_identity + n_random
    if L < 1:
        raise ValueError("Need at least one node.")

    tensors = []
    for i in range(L):
        shape, inds = _site_shape_and_inds(i, L, bond_dim, phys_dim, out_dim)
        is_identity = i < n_identity and not (random_first and i == 0)
        data = (
            _identity_data(i, L, bond_dim, phys_dim, out_dim, bias_index)
            if is_identity
            else _random_data(i, L, bond_dim, phys_dim, out_dim, init_std)
        )
        tags = {f"Node{i}"}
        if is_identity:
            # Fix the scaffolding prefix; NT is understood by NTN.
            tags.add("NT")
        tensors.append(qt.Tensor(data=data, inds=inds, tags=tags))

    tn = qt.TensorNetwork(tensors)
    all_tags = [f"Node{i}" for i in range(L)]
    if train_identity:
        train_tags = all_tags
    else:
        train_tags = [f"Node{i}" for i in range(n_identity, L)]
        if random_first and n_identity > 0:
            train_tags.insert(0, "Node0")
    return tn, train_tags, all_tags


# =============================================================================
# Data
# =============================================================================


def polynomial(x: np.ndarray, coeffs: list[float]) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    for degree, coeff in enumerate(coeffs):
        y += coeff * x**degree
    return y


def synthetic_data(
    coeffs: list[float],
    x_min: float,
    x_max: float,
    n_samples: int,
    noise: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, size=n_samples)
    y = polynomial(x, coeffs)
    if noise > 0:
        y = y + rng.normal(0.0, noise, size=n_samples)
    return x, y


def load_csv(path: Path, x_col: int, y_col: int):
    raw = np.genfromtxt(path, delimiter=",", skip_header=1)
    if raw.ndim == 1:
        raw = raw[None, :]
    return raw[:, x_col].astype(float), raw[:, y_col].astype(float)


def make_inputs(X: np.ndarray, y: np.ndarray, input_labels: list[str], batch_size=None):
    """Use the same input preparation as the rest of the repo (bias appended)."""
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X_t = torch.as_tensor(X, dtype=torch.get_default_dtype())
    y_t = torch.as_tensor(
        np.asarray(y).reshape(-1, 1), dtype=torch.get_default_dtype()
    )
    return create_inputs(
        X_t,
        y_t,
        input_labels=input_labels,
        output_labels=["out"],
        batch_size=batch_size or len(y),
        append_bias=True,
    )


def predict(ntn: NTN, x: np.ndarray, input_labels: list[str]) -> np.ndarray:
    y_dummy = np.zeros_like(x)
    inputs = make_inputs(x, y_dummy, input_labels)
    with torch.no_grad():
        tensor = ntn.forward(ntn.tn, inputs.data_mu)
    return tensor.data.detach().cpu().numpy().reshape(-1)


# =============================================================================
# Training
# =============================================================================


def train_half_sweep(
    ntn: NTN,
    inputs: Inputs,
    tags: list[str],
    jitter: float,
    x_grid: np.ndarray | None = None,
    input_labels: list[str] | None = None,
):
    records = []
    snapshots = []
    if x_grid is not None and input_labels is not None:
        snapshots.append(predict(ntn, x_grid, input_labels))

    scores = ntn.evaluate(REGRESSION_METRICS, data_stream=inputs)
    records.append(
        {
            "step": 0,
            "node": "init",
            "r2": float(compute_quality(scores)),
            "loss": float(scores["loss"]),
        }
    )
    print(
        f"{'init':<12} R2={records[-1]['r2']: .6f} "
        f"MSE={records[-1]['loss']: .6e}"
    )

    for step, tag in enumerate(tags, start=1):
        with torch.no_grad():
            ntn.update_tn_node(tag, regularize=True, jitter=jitter)
        if x_grid is not None and input_labels is not None:
            snapshots.append(predict(ntn, x_grid, input_labels))
        scores = ntn.evaluate(REGRESSION_METRICS, data_stream=inputs)
        r2 = float(compute_quality(scores))
        loss = float(scores["loss"])
        records.append({"step": step, "node": tag, "r2": r2, "loss": loss})
        print(f"{tag:<12} R2={r2: .6f} MSE={loss: .6e}")

    return records, snapshots


# =============================================================================
# Plots
# =============================================================================


def _save(fig, path: Path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")


def plot_all(
    x_train,
    y_train,
    x_grid,
    y_true,
    snapshots,
    records,
    output_dir,
    title,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x_train, y_train, s=14, color="0.35", alpha=0.5, label="data")
    ax.plot(x_grid, y_true, color="black", linewidth=2, label="true polynomial")
    ax.plot(
        x_grid,
        snapshots[-1],
        color="#1f77b4",
        linewidth=2,
        label=f"learned after {len(snapshots) - 1} node updates",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, output_dir / "growing_polynomial_fit.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_grid, y_true, color="black", linewidth=2, label="true")
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(snapshots)))
    for idx, (pred, step) in enumerate(zip(snapshots, records)):
        ax.plot(
            x_grid,
            pred,
            color=colors[idx],
            linewidth=1.2,
            alpha=0.75 if idx else 0.4,
            label="initial" if idx == 0 else f"after {step['node']}",
        )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Growing polynomial: one Newton update per node")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    _save(fig, output_dir / "growing_polynomial_evolution.pdf")
    plt.close(fig)

    steps = [r["step"] for r in records]
    r2 = [r["r2"] for r in records]
    mse = [r["loss"] for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(steps, r2, "o-", color="#1f77b4")
    ax1.set_xlabel("node update (left to right)")
    ax1.set_ylabel("Train R²")
    ax1.set_title("R² after each node")
    ax1.grid(True, alpha=0.3)
    ax2.semilogy(steps, mse, "s-", color="#e07b00")
    ax2.set_xlabel("node update (left to right)")
    ax2.set_ylabel("Train MSE")
    ax2.set_title("MSE after each node")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, output_dir / "growing_polynomial_metrics.pdf")
    plt.close(fig)

    print(f"Saved figures to {output_dir}")


# =============================================================================
# CLI
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--identity-nodes", type=int, default=DEFAULT_IDENTITY_NODES)
    parser.add_argument("--random-nodes", type=int, default=DEFAULT_RANDOM_NODES)
    parser.add_argument("--bond-dim", type=int, default=DEFAULT_BOND_DIM)
    parser.add_argument(
        "--init-std",
        type=float,
        default=DEFAULT_INIT_STD,
        help="Frobenius norm of each random tensor in the trainable block.",
    )
    parser.add_argument("--jitter", type=float, default=DEFAULT_JITTER)
    parser.add_argument(
        "--coeffs",
        type=str,
        default=",".join(map(str, DEFAULT_COEFFS)),
        help="Polynomial coefficients from degree 0 upwards.",
    )
    parser.add_argument("--x-min", type=float, default=DEFAULT_X_MIN)
    parser.add_argument("--x-max", type=float, default=DEFAULT_X_MAX)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--noise", type=float, default=DEFAULT_NOISE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--x-col", type=int, default=0)
    parser.add_argument("--y-col", type=int, default=1)
    parser.add_argument(
        "--train-identity",
        action="store_true",
        help="Also train the identity scaffolding prefix (default: fixed).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    coeffs = [float(v) for v in args.coeffs.split(",") if v.strip()]

    if args.csv is not None:
        x, y = load_csv(args.csv, args.x_col, args.y_col)
        title = f"Growing polynomial MPS — {args.csv.name}"
    else:
        x, y = synthetic_data(
            coeffs,
            args.x_min,
            args.x_max,
            args.samples,
            args.noise,
            args.seed,
        )
        title = "Growing polynomial MPS — synthetic"

    L = args.identity_nodes + args.random_nodes
    phys_dim = 2  # [x, 1] (bias appended by create_inputs)
    out_dim = 1

    tn, train_tags, all_tags = build_mps(
        n_identity=args.identity_nodes,
        n_random=args.random_nodes,
        bond_dim=args.bond_dim,
        phys_dim=phys_dim,
        out_dim=out_dim,
        init_std=args.init_std,
        seed=args.seed,
        train_identity=args.train_identity,
        bias_index=phys_dim - 1,
    )

    input_labels = [f"x{i}" for i in range(L)]
    inputs = make_inputs(x, y, input_labels)
    ntn = NTN(
        tn=tn,
        output_dims=["out"],
        input_dims=input_labels,
        loss=MSELoss(),
        data_stream=inputs,
    )

    print(
        f"MPS: {args.identity_nodes} identity + {args.random_nodes} random nodes, "
        f"bond_dim={args.bond_dim}, train={'all' if args.train_identity else 'random block only'}"
    )
    x_grid = np.linspace(x.min(), x.max(), 400)
    y_grid = (
        polynomial(x_grid, coeffs)
        if args.csv is None
        else np.interp(x_grid, np.sort(x), y[np.argsort(x)])
    )

    records, snapshots = train_half_sweep(
        ntn,
        inputs,
        train_tags,
        args.jitter,
        x_grid=x_grid,
        input_labels=input_labels,
    )

    if not args.no_plot:
        plot_all(
            x,
            y,
            x_grid,
            y_grid,
            snapshots,
            records,
            args.output_dir,
            title,
        )

    summary = {
        "title": title,
        "config": vars(args) | {"coeffs": coeffs},
        "records": records,
        "final_r2": records[-1]["r2"],
        "final_mse": records[-1]["loss"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "growing_polynomial_results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved results to {args.output_dir / 'growing_polynomial_results.json'}")


if __name__ == "__main__":
    main()
