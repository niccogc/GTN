#!/usr/bin/env python3
"""Interpret a fitted degree-3 MMPO2 on the UCI Real Estate Valuation dataset.

What this script does
---------------------
1. Loads the six-feature Real Estate Valuation dataset (UCI id 477), applies the
   same 70/15/15 split and ``StandardScaler`` used by the rest of this repo, and
   trains a degree-3 ``MMPO2`` model (``L = 3``) with the NTN trainer.
2. Extracts the *exact* polynomial represented by the trained tensor network.
   An ``MPO2``-style tensor network with ``L`` sites contracts the same input
   vector at every site, so its output is a polynomial of total degree at most
   ``L``.  Contracting the network while leaving the physical legs open gives
   the full coefficient tensor ``T[i0, ..., iL-1]``.  Symmetrising over the site
   positions recovers every monomial coefficient exactly (no sampling, no
   finite differences).
3. Prunes the polynomial by greedy backward elimination with coefficients held
   fixed: at each step it removes the term whose deletion increases the
   fit-split SSE the least.  It keeps the largest prefix whose fit ``R^2``
   stays above ``--r2-floor`` (default ``0.65``).
4. Writes the polynomial and its coefficients as LaTeX:
       polynomial.tex          full equation, split by degree
       polynomial_pruned.tex   backward-eliminated polynomial
       pruned_coefficients.tex coefficients retained by the pruning
       coefficients.tex        full table of all monomials
       coefficients.csv        same table, machine readable
5. Plots one-dimensional slices on ``x in [-1, 1]`` and the pruning
   diagnostics:
       backward_elimination.pdf  R^2 vs number of retained coefficients
       leading_terms.pdf         R^2 at 0, 10, 20, ... retained coefficients
                                 (with the retained fraction on the x-axis)

Everything is deterministic given ``--seed``.  Run from the repository root:

    .venv/bin/python paper_scripts/explainability_example/realstate_mmpo2_polynomial.py

Useful overrides:

    .venv/bin/python paper_scripts/explainability_example/realstate_mmpo2_polynomial.py \
        --bond-dim 8 --epochs 60 --outdir paper_scripts/explainability_example

    # also emit the polynomial re-expanded in the original (unscaled) units
    .venv/bin/python paper_scripts/explainability_example/realstate_mmpo2_polynomial.py --units both
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from itertools import combinations_with_replacement, permutations
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import quimb.tensor as qt
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model.base.NTN import NTN  # noqa: E402
from model.losses import MSELoss  # noqa: E402
from model.standard import MMPO2  # noqa: E402
from model.utils import (  # noqa: E402
    REGRESSION_METRICS,
    compute_quality,
    create_inputs,
)

torch.set_default_dtype(torch.float64)
# Tiny networks: greedy paths are faster than the cached hyper-optimiser.
qt.set_contract_strategy("greedy")

# =============================================================================
# Dataset
# =============================================================================

UCI_DATASET_ID = 477
DEFAULT_FEATURES = [
    "transaction date",
    "house age",
    "distance to nearest MRT station",
    "number of convenience stores",
    "latitude",
    "longitude",
]
DEFAULT_TARGET = "house price of unit area"
DEFAULT_CACHE = Path(__file__).resolve().parent / "realstate_uci477.csv"


def _read_realstate(csv_path: Path | None) -> pd.DataFrame:
    if csv_path is not None:
        return pd.read_csv(csv_path)

    if DEFAULT_CACHE.exists():
        return pd.read_csv(DEFAULT_CACHE)

    # ucimlrepo downloads from the UCI archive on first use.  Cache the raw
    # frame so later runs work offline.
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    DEFAULT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFAULT_CACHE, index=False)
    return df


CANONICAL_NAMES = [
    ("transaction date", "transaction date"),
    ("house age", "house age"),
    ("distance", "distance to nearest MRT station"),
    ("convenience", "number of convenience stores"),
    ("latitude", "latitude"),
    ("longitude", "longitude"),
    ("house price", "house price of unit area"),
]


def _canonical_column(name) -> str:
    """Turn UCI's 'X3 distance to ...' / 'Y house price...' names into labels."""
    cleaned = re.sub(r"^[XY]\d+\s+", "", str(name)).strip().lower()
    for key, label in CANONICAL_NAMES:
        if key in cleaned:
            return label
    return cleaned


def load_realstate(csv_path: Path | None = None):
    """Return scaled splits, feature names, target name and the fitted scaler."""
    df = _read_realstate(csv_path)
    df = df.rename(columns={c: _canonical_column(c) for c in df.columns})

    target_col = (
        DEFAULT_TARGET if DEFAULT_TARGET in df.columns else df.columns[-1]
    )
    # All remaining columns are features (the real-estate dataset has six).
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy(dtype=float).reshape(-1, 1)

    # Identical split to model/_preproc.py (fixed seed 42).
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_cols,
        "target_name": target_col,
        "scaler": scaler,
    }


# =============================================================================
# Training
# =============================================================================


def train_model(
    data,
    degree: int,
    bond_dim: int,
    epochs: int,
    ridge: float,
    ridge_decay: float,
    ridge_min: float,
    patience: int,
    batch_size: int,
    seed: int,
    init_strength: float = 0.1,
    verbose: bool = True,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_features = data["X_train"].shape[1]
    model = MMPO2(
        L=degree,
        bond_dim=bond_dim,
        phys_dim=n_features + 1,  # standardised features + bias
        output_dim=1,
        init_strength=init_strength,
    )

    def make_inputs(X, y):
        return create_inputs(
            X=torch.as_tensor(X, dtype=torch.get_default_dtype()),
            y=torch.as_tensor(y, dtype=torch.get_default_dtype()),
            input_labels=model.input_labels,
            output_labels=model.output_dims,
            batch_size=batch_size,
            append_bias=True,
        )

    train_inputs = make_inputs(data["X_train"], data["y_train"])
    val_inputs = make_inputs(data["X_val"], data["y_val"])
    test_inputs = make_inputs(data["X_test"], data["y_test"])

    ntn = NTN(
        tn=model.tn,
        output_dims=model.output_dims,
        input_dims=model.input_dims,
        loss=MSELoss(),
        data_stream=train_inputs,
    )

    schedule = [
        max(ridge * (ridge_decay**epoch), ridge_min) for epoch in range(epochs)
    ]
    ntn.fit(
        n_epochs=epochs,
        regularize=True,
        jitter=schedule,
        eval_metrics=REGRESSION_METRICS,
        val_data=val_inputs,
        verbose=verbose,
        patience=patience,
        min_delta=0.0,
        train_selection=True,
    )

    scores = {
        split: ntn.evaluate(REGRESSION_METRICS, data_stream=loader)
        for split, loader in (
            ("train", train_inputs),
            ("val", val_inputs),
            ("test", test_inputs),
        )
    }
    metrics = {
        split: {
            "mse": float(s["loss"]),
            "r2": float(compute_quality(s)),
        }
        for split, s in scores.items()
    }
    return ntn, model, metrics


# =============================================================================
# Evaluation and exact polynomial extraction
# =============================================================================


def predict(ntn, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Evaluate the trained network on standardised inputs X."""
    X = np.asarray(X, dtype=float)
    X_t = torch.as_tensor(X, dtype=torch.get_default_dtype())
    y_dummy = torch.zeros((X_t.shape[0], 1), dtype=X_t.dtype)
    inputs = create_inputs(
        X=X_t,
        y=y_dummy,
        input_labels=ntn.input_dims,
        output_labels=ntn.output_dims,
        batch_size=batch_size,
        append_bias=True,
    )
    with torch.no_grad():
        out = ntn.forward(ntn.tn, inputs.data_mu)
    return out.data.detach().cpu().numpy().reshape(-1)


def dense_coefficient_tensor(
    tn: qt.TensorNetwork, input_labels: list[str]
) -> np.ndarray:
    """Contract the network leaving the physical legs and output open.

    Returns an array of shape ``(phys_dim, ..., phys_dim)`` (output squeezed).
    """
    inds = list(input_labels) + ["out"]
    tensor = tn.contract(output_inds=inds)
    tensor.transpose_(*inds)
    data = tensor.data
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    arr = np.asarray(data)
    out_axis = inds.index("out")
    return np.squeeze(arr, axis=out_axis)


def extract_polynomial(T: np.ndarray, n_features: int, degree: int):
    """Convert the dense MPO2 tensor into monomial coefficients.

    ``T[i0, ..., i{L-1}]`` multiplies ``x_{i0} ... x_{i{L-1}}`` where the last
    symbol is the constant bias (value 1).  Grouping site positions by symbol
    gives, for every partition of ``degree`` into feature exponents,

        c_alpha = sum over distinct permutations of T[tuple(alpha)].

    The mapping from a symbol multiset to a feature exponent vector is
    one-to-one, so no terms are double counted.
    """
    n_symbols = n_features + 1
    bias = n_symbols - 1
    coef: dict[tuple[int, ...], float] = {}

    for combo in combinations_with_replacement(range(n_symbols), degree):
        value = 0.0
        for perm in set(permutations(combo)):
            value += float(T[perm])
        exponents = [0] * n_features
        for symbol in combo:
            if symbol != bias:
                exponents[symbol] += 1
        key = tuple(exponents)
        coef[key] = coef.get(key, 0.0) + value

    # Drop numerically empty entries.
    scale = max((abs(v) for v in coef.values()), default=1.0)
    tol = 1e-12 * max(scale, 1.0)
    return {k: v for k, v in coef.items() if abs(v) > tol}


def evaluate_polynomial(coef: dict[tuple[int, ...], float], X: np.ndarray) -> np.ndarray:
    """Evaluate the extracted polynomial on standardised inputs X (n, d)."""
    X = np.asarray(X, dtype=float)
    out = np.zeros(X.shape[0], dtype=float)
    for exponents, c in coef.items():
        term = np.ones(X.shape[0], dtype=float)
        for j, e in enumerate(exponents):
            if e:
                term *= X[:, j] ** e
        out += c * term
    return out


# =============================================================================
# Leading-term analysis on the unit cube
# =============================================================================


def monomial_values(exponents: tuple[int, ...], X: np.ndarray) -> np.ndarray:
    values = np.ones(X.shape[0], dtype=float)
    for j, e in enumerate(exponents):
        if e:
            values *= X[:, j] ** e
    return values


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    if denom <= 0:
        return 1.0
    return 1.0 - float(np.sum((y_true - y_pred) ** 2)) / denom


def backward_elimination(
    coef: dict[tuple[int, ...], float],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
):
    """Greedy backward elimination with the coefficients held fixed.

    At every step we remove the monomial whose deletion gives the smallest
    increase in the fit-split SSE.  This is the natural "least damaging"
    pruning when refitting is not allowed.
    """
    zero = tuple([0] * len(next(iter(coef))))
    c0 = float(coef.get(zero, 0.0))
    exps = [exp for exp in coef if sum(exp) > 0]
    cs = np.asarray([coef[exp] for exp in exps], dtype=float)
    V_fit = np.column_stack([monomial_values(e, X_fit) for e in exps])
    V_test = np.column_stack([monomial_values(e, X_test) for e in exps])

    current_fit = c0 + V_fit @ cs
    current_test = c0 + V_test @ cs

    remaining = set(range(len(exps)))
    removed_order: list[int] = []
    records = [
        {
            "step": 0,
            "n_retained": len(exps) + 1,
            "removed": None,
            "r2_fit": r2_score(y_fit, current_fit),
            "r2_test": r2_score(y_test, current_test),
        }
    ]

    while remaining:
        best_k = None
        best_sse = None
        for k in remaining:
            candidate = current_fit - cs[k] * V_fit[:, k]
            sse = float(np.sum((candidate - y_fit) ** 2))
            if best_sse is None or sse < best_sse:
                best_sse = sse
                best_k = k

        k = best_k
        current_fit = current_fit - cs[k] * V_fit[:, k]
        current_test = current_test - cs[k] * V_test[:, k]
        remaining.remove(k)
        removed_order.append(k)
        records.append(
            {
                "step": len(removed_order),
                "n_retained": len(remaining) + 1,
                "removed": exps[k],
                "r2_fit": r2_score(y_fit, current_fit),
                "r2_test": r2_score(y_test, current_test),
            }
        )

    return pd.DataFrame(records), exps, cs, removed_order


def select_pruned(
    df: pd.DataFrame,
    coef: dict[tuple[int, ...], float],
    exps: list[tuple[int, ...]],
    cs: np.ndarray,
    removed_order: list[int],
    floor: float,
):
    """Return the prefix of the elimination path with fit R^2 >= floor."""
    below = df[df["r2_fit"] < floor]
    step = int(below["step"].iloc[0]) - 1 if len(below) else int(df["step"].max())
    step = max(0, step)
    row = df[df["step"] == step].iloc[0]

    zero = tuple([0] * len(next(iter(coef))))
    kept = set(range(len(exps))) - set(removed_order[:step])
    pruned = {zero: float(coef.get(zero, 0.0))}
    for k in kept:
        pruned[exps[k]] = float(cs[k])
    return pruned, row, step


def plot_backward_elimination(
    df: pd.DataFrame,
    full_r2_fit: float,
    full_r2_test: float,
    floor: float,
    selected_n: int,
    outdir: Path,
    floors=(0.60, 0.65),
):
    fig, ax = plt.subplots(figsize=(8.0, 4.9))
    ax.plot(
        df["n_retained"],
        df["r2_fit"],
        color="#1f77b4",
        linewidth=2.2,
        label="fit split",
    )
    ax.plot(
        df["n_retained"],
        df["r2_test"],
        color="#2ca02c",
        linewidth=2.0,
        linestyle="--",
        label="test split",
    )
    for level in floors:
        ax.axhline(level, color="0.55", linestyle=":", linewidth=1.0)
        ax.text(
            0.99,
            level,
            f"${level:.2f}$",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8,
            color="0.35",
        )
    ax.axhline(
        full_r2_fit,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"full polynomial fit $R^2$={full_r2_fit:.3f}",
    )

    row = df[df["n_retained"] == selected_n].iloc[0]
    ax.axhline(
        row["r2_fit"],
        color="#d62728",
        linestyle="-",
        linewidth=1.6,
        label=(
            f"cutoff: {int(row['n_retained'])} coefficients "
            f"(fit $R^2$={row['r2_fit']:.3f})"
        ),
    )

    ax.set_xlim(max(5, selected_n - 20), int(df["n_retained"].max()))
    ax.set_ylim(0.45, max(0.76, full_r2_fit + 0.03))
    ax.set_xlabel("number of retained coefficients (including intercept)")
    ax.set_ylabel("$R^2$ against the targets")
    ax.set_title(
        "Backward elimination: remove the least damaging coefficient at each step"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    ax.text(
        0.02,
        0.04,
        "Further removals collapse $R^2$ off scale.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color="0.35",
    )

    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / "backward_elimination.pdf"
    png_path = outdir / "backward_elimination.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def plot_r2_decades(
    df: pd.DataFrame,
    selected_n: int,
    total_nonconstant: int,
    outdir: Path,
):
    """Bar chart of R^2 at 0, 10, 20, ... retained non-constant coefficients."""
    decades = list(range(0, total_nonconstant, 10)) + [total_nonconstant]
    if selected_n - 1 not in decades:
        decades.append(selected_n - 1)
    decades = sorted(set(decades))

    rows = []
    for k in decades:
        row = df[df["n_retained"] == k + 1].iloc[0]
        rows.append(
            {
                "n_nonconstant": k,
                "n_total": k + 1,
                "fraction": k / total_nonconstant if total_nonconstant else 0.0,
                "r2_fit": float(row["r2_fit"]),
                "r2_test": float(row["r2_test"]),
            }
        )

    x = np.arange(len(rows))
    width = 0.38
    fit = [r["r2_fit"] for r in rows]
    test = [r["r2_test"] for r in rows]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.bar(x - width / 2, fit, width, color="#1f77b4", label="fit split")
    ax.bar(x + width / 2, test, width, color="#2ca02c", label="test split")
    ax.axhline(0.60, color="0.45", linestyle=":", linewidth=1.0)
    ax.axhline(0.65, color="0.45", linestyle=":", linewidth=1.0)
    ax.text(
        len(x) - 0.5,
        0.605,
        "$0.60$",
        ha="right",
        va="bottom",
        fontsize=8,
        color="0.35",
    )
    ax.text(
        len(x) - 0.5,
        0.655,
        "$0.65$",
        ha="right",
        va="bottom",
        fontsize=8,
        color="0.35",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{r['n_nonconstant']}\n{r['fraction'] * 100:.0f}%"
            for r in rows
        ],
        fontsize=8,
    )
    ax.set_xlabel(
        "retained non-constant coefficients / fraction of the full support"
    )
    ax.set_ylabel("$R^2$ against the targets")
    ax.set_title(
        "Backward elimination: $R^2$ at 0, 10, 20, ... retained coefficients"
    )
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(
        min(-0.6, min(min(fit), min(test)) - 0.05),
        max(0.82, max(max(fit), max(test)) + 0.05),
    )

    cutoff_k = selected_n - 1
    if cutoff_k in decades:
        pos = decades.index(cutoff_k)
        ax.axvspan(
            pos - 0.5,
            pos + 0.5,
            color="#d62728",
            alpha=0.10,
            zorder=0,
        )
        ax.text(
            pos,
            ax.get_ylim()[1] * 0.97,
            f"cutoff\n{cutoff_k}/{total_nonconstant}",
            ha="center",
            va="top",
            fontsize=8,
            color="#d62728",
        )

    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / "leading_terms.pdf"
    png_path = outdir / "leading_terms.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "r2_decades.csv", index=False)
    return pdf_path, png_path, table


def theory_consistency(
    T: np.ndarray,
    coef: dict[tuple[int, ...], float],
    feature_names: list[str],
    ntn,
    seed: int = 0,
) -> dict:
    """Numerically check the M-MPO construction of the paper.

    The paper's cumulative-sum polynomial is

        p = sum_{d1<=...<=dL} T[d1,...,dL] x_{d1}...x_{dL},

    with one coefficient-tensor entry per monomial thanks to the mask.  This
    function verifies, on the trained network:

    * only the non-decreasing entries of T are non-zero,
    * their count equals C(M+D, M), the symmetric monomial count,
    * the literal nested sums reproduce the network output,
    * a chosen quadratic coefficient is a single entry of T.
    """
    L = len(T.shape)
    n_features = len(feature_names)
    P = n_features + 1  # features + bias
    bias = P - 1

    sorted_tuples = list(combinations_with_replacement(range(P), L))
    support = np.zeros(T.shape, dtype=bool)
    for combo in sorted_tuples:
        support[combo] = True

    n_all = P**L
    n_sym_cumsum = len(sorted_tuples)
    n_sym_formula = comb(n_features + L, n_features)
    n_deg_feature_only = n_features**L

    abs_T = np.abs(T)
    off_support_max = float(abs_T[~support].max()) if (~support).any() else 0.0
    on_support_nonzero = int((abs_T[support] > 1e-10).sum())

    # Literal nested sums: for every d1<=...<=dL, add T[d] x_{d1}...x_{dL}.
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(256, n_features))
    X_aug = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    nested = np.zeros(X.shape[0], dtype=float)

    def recurse(site: int, previous: int, indices: list[int]):
        if site == L:
            weight = T[tuple(indices)]
            for d in indices:
                weight = weight * X_aug[:, d]
            nested[:] += weight
            return
        for d in range(previous, P):
            indices.append(d)
            recurse(site + 1, d, indices)
            indices.pop()

    recurse(0, 0, [])
    net = predict(ntn, X)
    nested_err = float(np.max(np.abs(nested - net)))
    poly_err = float(np.max(np.abs(evaluate_polynomial(coef, X) - nested)))

    # Quadratic interaction example: c_{ij} is the single sorted entry with
    # the bias in the remaining slot.
    quadratic = [
        (abs(c), c, i, j)
        for exponents, c in coef.items()
        if sum(exponents) == 2 and sum(e == 1 for e in exponents) == 2
        for i, j in [[k for k, e in enumerate(exponents) if e == 1]]
    ]
    interaction = None
    if quadratic:
        _, c, i, j = max(quadratic)
        tuple_ij = tuple(sorted((i, j, bias)))
        interaction = {
            "features": [feature_names[i], feature_names[j]],
            "coefficient": float(c),
            "T_entry": tuple_ij,
            "T_value": float(T[tuple_ij]),
            "abs_difference": float(abs(c - T[tuple_ij])),
        }

    result = {
        "physical_symbols_P": P,
        "sites_L_degree": L,
        "ordered_tuples_P_pow_L": n_all,
        "nondecreasing_tuples": n_sym_cumsum,
        "N_sym_C(M+D,M)": n_sym_formula,
        "N_deg_M_pow_D_feature_only": n_deg_feature_only,
        "nonzero_entries_on_support": on_support_nonzero,
        "max_abs_T_off_support": off_support_max,
        "max_abs_nested_sum_minus_network": nested_err,
        "max_abs_polynomial_minus_nested_sum": poly_err,
        "quadratic_interaction": interaction,
    }

    print("\nTheory consistency check (M-MPO cumulative-sum construction)")
    print(f"  physical symbols P = {P} (features + bias), sites L = {L}")
    print(f"  all ordered index tuples P^L                     = {n_all}")
    print(f"  non-decreasing tuples (mask support)             = {n_sym_cumsum}")
    print(f"  N_sym = C(M+D, M) with M={n_features}, D={L}       = {n_sym_formula}")
    print(f"  N_deg = M^D (feature-only, paper convention)      = {n_deg_feature_only}")
    print(f"  nonzero T entries on non-decreasing support       = {on_support_nonzero}")
    print(f"  max |T| off the non-decreasing support            = {off_support_max:.3e}")
    print(f"  max |nested sums - network| on 256 random inputs  = {nested_err:.3e}")
    print(f"  max |extracted polynomial - nested sums|          = {poly_err:.3e}")
    if interaction is not None:
        print(
            "  quadratic example: c("
            + ", ".join(interaction["features"])
            + f") = {interaction['coefficient']:.6g} "
            + f"= T{interaction['T_entry']} = {interaction['T_value']:.6g}"
        )
    return result


def reexpand_in_raw_units(
    coef: dict[tuple[int, ...], float], scaler: StandardScaler
):
    """Substitute z_j = (x_j - mu_j) / sigma_j, returning raw-unit coefficients.

    Returns ``dict[exponent_tuple] -> coefficient`` for the polynomial in the
    original feature units.  Only feasible because the degree is small.
    """
    from math import comb

    mean = np.asarray(scaler.mean_, dtype=float)
    scale = np.asarray(scaler.scale_, dtype=float)
    raw: dict[tuple[int, ...], float] = {}

    for exponents, c in coef.items():
        # Expand prod_j ((x_j - mu_j)/sigma_j)^{a_j} term by term.
        expanded: dict[tuple[int, ...], float] = {tuple([0] * len(exponents)): c}
        for j, a in enumerate(exponents):
            if a == 0:
                continue
            factor: dict[tuple[int, ...], float] = {}
            for b in range(a + 1):
                # C(a, b) x^b (-mu)^(a-b) / sigma^a
                e = [0] * len(exponents)
                e[j] = b
                factor[tuple(e)] = (
                    comb(a, b)
                    * (-mean[j]) ** (a - b)
                    / (scale[j] ** a)
                )
            new: dict[tuple[int, ...], float] = {}
            for e1, c1 in expanded.items():
                for e2, c2 in factor.items():
                    key = tuple(i + k for i, k in zip(e1, e2))
                    new[key] = new.get(key, 0.0) + c1 * c2
            expanded = new
        for key, value in expanded.items():
            raw[key] = raw.get(key, 0.0) + value

    return {k: v for k, v in raw.items() if abs(v) > 1e-12 * max(
        max((abs(x) for x in raw.values()), default=1.0), 1.0
    )}


# =============================================================================
# LaTeX formatting
# =============================================================================

def _symbols(n_features: int, variable: str) -> list[str]:
    return [rf"{variable}_{{{j + 1}}}" for j in range(n_features)]


def _format_number(x: float, significant_digits: int = 2) -> str:
    """Plain decimal, comma decimal separator, 2 significant digits.

    The result is LaTeX-safe: the comma is wrapped as ``{,}`` so it does not
    acquire the spacing of a punctuation comma inside math mode.
    """
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    value = abs(float(x))
    exponent = int(math.floor(math.log10(value)))
    decimals = max(0, significant_digits - 1 - exponent)
    rounded = round(value, decimals)

    # Rounding may carry into a new power of ten (e.g. 9.99 -> 10).
    if rounded >= 10.0 ** (exponent + 1):
        exponent += 1
        decimals = max(0, significant_digits - 1 - exponent)
        rounded = round(value, decimals)

    text = f"{rounded:.{decimals}f}"
    return sign + text.replace(".", "{,}")


def _plain_number(x: float) -> str:
    """Same 2-significant-digit formatting, but for matplotlib text."""
    return _format_number(x).replace("{,}", ",")


def _monomial(exponents: tuple[int, ...], symbols: list[str]) -> str:
    parts = []
    for sym, e in zip(symbols, exponents):
        if e == 1:
            parts.append(sym)
        elif e > 1:
            parts.append(rf"{sym}^{{{e}}}")
    return r"\, ".join(parts)


def _term(exponents: tuple[int, ...], c: float, symbols: list[str]) -> str:
    body = _monomial(exponents, symbols)
    if not body:
        return _format_number(abs(c))
    return rf"{_format_number(abs(c))}\, {body}"


def polynomial_latex(
    coef: dict[tuple[int, ...], float],
    n_features: int,
    variable: str = "x",
    terms_per_line: int = 6,
) -> str:
    """Return an ``aligned`` LaTeX equation with a fixed terms-per-line count."""
    symbols = _symbols(n_features, variable)
    entries = sorted(
        coef.items(), key=lambda kv: (sum(kv[0]), kv[0]), reverse=False
    )
    # Group terms by total degree.
    groups: dict[int, list[tuple[tuple[int, ...], float]]] = {}
    for exponents, c in entries:
        groups.setdefault(sum(exponents), []).append((exponents, c))

    pieces: list[tuple[str, str]] = []
    for degree in sorted(groups):
        for exponents, c in sorted(groups[degree], key=lambda kv: kv[0]):
            sign = "-" if c < 0 else "+"
            pieces.append((sign, _term(exponents, c, symbols)))

    if not pieces:
        return rf"f(\mathbf{{{variable}}}) = 0"

    lines: list[str] = []
    for start in range(0, len(pieces), terms_per_line):
        chunk = pieces[start : start + terms_per_line]
        parts: list[str] = []
        for idx, (sign, piece) in enumerate(chunk):
            if start == 0 and idx == 0:
                parts.append(f"-{piece}" if sign == "-" else piece)
            else:
                parts.append(f" {sign} {piece}")
        lines.append("".join(parts))

    rendered = [rf"f(\mathbf{{{variable}}}) &= {lines[0]}"]
    for line in lines[1:]:
        rendered.append(rf"&\quad {line.lstrip()}")
    return "\\begin{aligned}\n" + " \\\\\n".join(rendered) + "\n\\end{aligned}"


def polynomial_latex_by_degree(
    coef: dict[tuple[int, ...], float],
    n_features: int,
    variable: str = "x",
    terms_per_line: int = 6,
) -> str:
    """Split the polynomial into constant, linear, quadratic, cubic, ... parts."""
    symbols = _symbols(n_features, variable)
    degrees = sorted({sum(exp) for exp in coef})
    zero = tuple([0] * n_features)
    c0 = float(coef.get(zero, 0.0))

    def wrap(pieces: list[tuple[str, str]]) -> list[str]:
        lines: list[str] = []
        for start in range(0, len(pieces), terms_per_line):
            chunk = pieces[start : start + terms_per_line]
            parts: list[str] = []
            for idx, (sign, piece) in enumerate(chunk):
                if start == 0 and idx == 0:
                    parts.append(f"-{piece}" if sign == "-" else piece)
                else:
                    parts.append(f" {sign} {piece}")
            lines.append("".join(parts))
        return lines

    nonconstant = [d for d in degrees if d > 0]
    head = rf"f(\mathbf{{{variable}}}) &= {_format_number(c0)}"
    if nonconstant:
        head += "".join(
            rf" + f_{{{d}}}(\mathbf{{{variable}}})" for d in nonconstant
        )

    lines = [head]
    for d in nonconstant:
        pieces = []
        for exp, c in sorted(
            [(e, c) for e, c in coef.items() if sum(e) == d],
            key=lambda kv: kv[0],
        ):
            pieces.append(("-" if c < 0 else "+", _term(exp, c, symbols)))
        wrapped = wrap(pieces)
        if not wrapped:
            continue
        lines.append(rf"f_{{{d}}}(\mathbf{{{variable}}}) &= {wrapped[0]}")
        for line in wrapped[1:]:
            lines.append(rf"&\quad {line.lstrip()}")

    return "\\begin{aligned}\n" + " \\\\\n".join(lines) + "\n\\end{aligned}"


def coefficients_table(
    coef: dict[tuple[int, ...], float],
    feature_names: list[str],
    degree: int,
    variable: str = "x",
    caption: str | None = None,
    label: str = "tab:mmpo2-coefficients",
) -> str:
    symbols = _symbols(len(feature_names), variable)
    rows = []
    for exponents, c in sorted(coef.items(), key=lambda kv: (sum(kv[0]), kv[0])):
        monomial = _monomial(exponents, symbols) or "1"
        names = []
        for j, e in enumerate(exponents):
            if e:
                names.append(
                    feature_names[j] if e == 1 else rf"{feature_names[j]}$^{{{e}}}$"
                )
        rows.append(
            " & ".join(
                [
                    str(sum(exponents)),
                    rf"${monomial}$",
                    " $\\times$ ".join(names) if names else "bias",
                    rf"${_format_number(c)}$",
                ]
            )
            + r" \\"
        )

    if caption is None:
        caption = (
            f"All monomials of the fitted degree-{degree} MMPO2 polynomial "
            "in standardised inputs."
        )
    header = (
        r"\begin{longtable}{cl p{0.40\textwidth} l}" + "\n"
        rf"\caption{{{caption}}}\label{{{label}}}\\" + "\n"
        r"\toprule" + "\n"
        r"Degree & Monomial & Features & Coefficient \\" + "\n"
        r"\midrule" + "\n"
        r"\endfirsthead" + "\n"
        r"\toprule" + "\n"
        r"Degree & Monomial & Features & Coefficient \\" + "\n"
        r"\midrule" + "\n"
        r"\endhead" + "\n"
        r"\bottomrule" + "\n"
        r"\endfoot" + "\n"
    )
    return header + "\n".join(rows) + "\n\\end{longtable}\n"


def feature_table(feature_names: list[str], scaler: StandardScaler) -> str:
    rows = []
    for j, (name, mu, sd) in enumerate(
        zip(feature_names, scaler.mean_, scaler.scale_), start=1
    ):
        rows.append(
            f"{j} & {name} & ${mu:.4g}$ & ${sd:.4g}$ \\\\"
        )
    return (
        r"\begin{table}[t]" + "\n"
        r"\centering" + "\n"
        r"\caption{Features of the Real Estate Valuation dataset and the "
        r"standardisation used for the fitted polynomial "
        r"($x_i = (\tilde{x}_i-\mu_i)/\sigma_i$, where $\tilde{x}_i$ is the "
        r"raw feature).}" + "\n"
        r"\label{tab:mmpo2-features}" + "\n"
        r"\begin{tabular}{clrr}" + "\n"
        r"\toprule" + "\n"
        r"$i$ & Feature & $\mu_i$ & $\sigma_i$ \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows)
        + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{table}" + "\n"
    )


def interaction_example(
    coef: dict[tuple[int, ...], float],
    feature_names: list[str],
    variable: str = "x",
) -> str:
    """Pick the strongest second-order interaction and explain it."""
    pairs = []
    for exponents, c in coef.items():
        if sum(e == 1 for e in exponents) == 2 and sum(exponents) == 2:
            i, j = [k for k, e in enumerate(exponents) if e == 1]
            pairs.append((abs(c), c, i, j))
    if not pairs:
        return "% No second-order interaction term was retained.\n"

    _, c, i, j = max(pairs)
    symbols = _symbols(len(feature_names), variable)
    term = rf"${_format_number(c)}\, {symbols[i]}\, {symbols[j]}$"
    sign = "positive" if c > 0 else "negative"
    direction = "raises" if c > 0 else "lowers"
    sym_i = f"${symbols[i]}$"
    sym_j = f"${symbols[j]}$"
    return (
        "% Worked second-order interaction example (auto-generated).\n"
        r"\paragraph{Reading a second-order interaction.}" + "\n"
        rf"The largest retained quadratic interaction is \textbf{{{term}}}, "
        rf"between \emph{{{feature_names[i]}}} and \emph{{{feature_names[j]}}}. "
        rf"In the standardised variables this means that, holding the other "
        rf"features fixed, the mixed partial derivative at the data mean is"
        "\n"
        r"\[" + "\n"
        rf"\left.\frac{{\partial^2 f}}{{\partial {symbols[i]}\,\partial {symbols[j]}}}\right|_{{\mathbf{{{variable}}}=0}} = {_format_number(c)} ."
        "\n"
        r"\]" + "\n"
        rf"The sign is {sign}: increasing {sym_i} {direction} the marginal "
        rf"effect of {sym_j} on the predicted price, so the two features "
        rf"are complementary rather than redundant.  Equivalently, a one-unit "
        rf"increase in both standardised features changes the prediction by "
        rf"${_format_number(c)}$ more than the sum of their separate linear "
        rf"effects would suggest.  Because the fitted model is cubic, the "
        rf"Hessian entry also contains cubic terms "
        rf"$\sum_k c_{{ijk}}{variable}_{{k}}$, which vanish at the mean but "
        rf"describe how the interaction changes away from it."
        "\n"
    )


# =============================================================================
# Plotting
# =============================================================================


def plot_slices(
    coef: dict[tuple[int, ...], float],
    feature_names: list[str],
    fill_value: float,
    outdir: Path,
    predict_fn=None,
    coef_approx: dict[tuple[int, ...], float] | None = None,
    variable: str = "x",
    suffix: str = "",
    grid_min: float = -1.0,
    grid_max: float = 1.0,
    n_grid: int = 400,
):
    n_features = len(feature_names)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.6 * n_cols, 3.7 * n_rows), squeeze=False
    )

    grid = np.linspace(grid_min, grid_max, n_grid)
    base = np.full((1, n_features), fill_value, dtype=float)
    baseline = float(evaluate_polynomial(coef, base)[0])

    for j in range(n_rows * n_cols):
        ax = axes.flat[j]
        if j >= n_features:
            ax.axis("off")
            continue

        X = np.repeat(base, n_grid, axis=0)
        X[:, j] = grid
        y = (
            predict_fn(X)
            if predict_fn is not None
            else evaluate_polynomial(coef, X)
        )

        ax.plot(grid, y, color="#1f77b4", linewidth=2.2, label="full polynomial")
        if coef_approx is not None:
            y_approx = evaluate_polynomial(coef_approx, X)
            ax.plot(
                grid,
                y_approx,
                color="#d62728",
                linewidth=1.8,
                linestyle="--",
                label="pruned polynomial",
            )
            ax.legend(fontsize=8, loc="best")
        ax.axvline(fill_value, color="0.55", linestyle="--", linewidth=1.0)
        ax.axhline(baseline, color="0.75", linestyle=":", linewidth=1.0)
        ax.set_title(
            f"${variable}_{{{j + 1}}}$: {feature_names[j]}", fontsize=10
        )
        ax.set_xlabel(f"${variable}_{{{j + 1}}}$ (standardised)")
        ax.set_ylabel("predicted price")
        ax.grid(True, alpha=0.25)

        # Univariate slice coefficients: substitute x_k = fill for k != j.
        c0 = c1 = c2 = c3 = 0.0
        for exponents, c in coef.items():
            p = exponents[j]
            others = sum(e for k, e in enumerate(exponents) if k != j)
            contribution = c * fill_value**others
            if p == 0:
                c0 += contribution
            elif p == 1:
                c1 += contribution
            elif p == 2:
                c2 += contribution
            elif p == 3:
                c3 += contribution
        ax.text(
            0.03,
            0.97,
            f"c1 = {_plain_number(c1)}\nc2 = {_plain_number(c2)}"
            f"\nc3 = {_plain_number(c3)}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.9),
        )

    title = (
        "Degree-3 MMPO2 on Real Estate Valuation: one-feature slices "
        f"(other ${variable}_k={fill_value:g}$)"
    )
    if coef_approx is not None:
        title += " --- full vs pruned polynomial"
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / f"realstate_mmpo2_slices{suffix}.pdf"
    png_path = outdir / f"realstate_mmpo2_slices{suffix}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


# =============================================================================
# CLI
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--degree", type=int, default=3, help="polynomial degree (MPO2 sites)")
    parser.add_argument("--bond-dim", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--ridge", type=float, default=0.05)
    parser.add_argument("--ridge-decay", type=float, default=0.5)
    parser.add_argument("--ridge-min", type=float, default=1e-8)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fill",
        type=float,
        default=1.0,
        help="value assigned to all non-plotted standardised features",
    )
    parser.add_argument(
        "--units",
        choices=["scaled", "raw", "both"],
        default="scaled",
        help="which units to use for the LaTeX polynomial (default: scaled)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="optional local CSV with the six features and the target",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--terms-per-line",
        type=int,
        default=6,
        help="number of polynomial terms per LaTeX line (default: 6)",
    )
    parser.add_argument(
        "--r2-floor",
        type=float,
        default=0.65,
        help="backward-elimination cutoff: keep fit R^2 >= this value",
    )
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_realstate(args.csv)
    feature_names = data["feature_names"]
    print(f"Dataset: {data['X_train'].shape[0]} train / "
          f"{data['X_val'].shape[0]} val / {data['X_test'].shape[0]} test samples, "
          f"{len(feature_names)} features")

    ntn, model, metrics = train_model(
        data,
        degree=args.degree,
        bond_dim=args.bond_dim,
        epochs=args.epochs,
        ridge=args.ridge,
        ridge_decay=args.ridge_decay,
        ridge_min=args.ridge_min,
        patience=args.patience,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=args.verbose,
    )
    print("Metrics (MSE / R^2):")
    for split, m in metrics.items():
        print(f"  {split:5s}  {m['mse']:.6g}  {m['r2']:.4f}")

    # --- exact polynomial extraction -------------------------------------
    T = dense_coefficient_tensor(ntn.tn, ntn.input_dims)
    if T.shape != (len(feature_names) + 1,) * args.degree:
        raise RuntimeError(f"Unexpected coefficient tensor shape: {T.shape}")
    coef = extract_polynomial(T, len(feature_names), args.degree)
    print(f"Extracted {len(coef)} monomials (degree <= {args.degree}).")

    # Cross-check: polynomial must reproduce the network exactly.
    rng = np.random.default_rng(args.seed)
    probe = rng.normal(size=(256, len(feature_names)))
    pred_net = predict(ntn, probe)
    pred_poly = evaluate_polynomial(coef, probe)
    max_err = float(np.max(np.abs(pred_net - pred_poly)))
    print(f"Max |network - polynomial| on 256 random inputs: {max_err:.3e}")
    if max_err > 1e-8:
        raise RuntimeError(
            "Polynomial extraction does not reproduce the network; refusing to "
            f"write misleading LaTeX (max error {max_err:.3e})."
        )

    theory_check = theory_consistency(
        T, coef, feature_names, ntn, seed=args.seed
    )

    # --- backward elimination --------------------------------------------
    X_fit = np.vstack([data["X_train"], data["X_val"]])
    y_fit = np.concatenate([data["y_train"].ravel(), data["y_val"].ravel()])
    X_test = data["X_test"]
    y_test = data["y_test"].ravel()
    total_nonconstant = len(coef) - 1

    r2_full_fit = r2_score(y_fit, evaluate_polynomial(coef, X_fit))
    r2_full_test = r2_score(y_test, evaluate_polynomial(coef, X_test))

    be_df, be_exps, be_cs, be_removed = backward_elimination(
        coef, X_fit, y_fit, X_test, y_test
    )
    be_df = be_df.copy()
    be_df["removed_monomial"] = be_df["removed"].apply(
        lambda e: ""
        if e is None
        else (
            "*".join(f"x{j + 1}^{k}" for j, k in enumerate(e) if k) or "1"
        )
    )
    be_df.to_csv(outdir / "backward_elimination.csv", index=False)

    pruned_coef, pruned_row, pruned_step = select_pruned(
        be_df, coef, be_exps, be_cs, be_removed, args.r2_floor
    )
    _, row60, _ = select_pruned(
        be_df, coef, be_exps, be_cs, be_removed, 0.60
    )
    _, row65, _ = select_pruned(
        be_df, coef, be_exps, be_cs, be_removed, 0.65
    )

    n_pruned = int(pruned_row["n_retained"])
    r2_pruned_fit = float(pruned_row["r2_fit"])
    r2_pruned_test = float(pruned_row["r2_test"])

    print("\nBackward elimination (fixed coefficients, no refit)")
    print(
        f"  full polynomial: {len(coef)} coefficients, "
        f"fit R^2={r2_full_fit:.3f}, test R^2={r2_full_test:.3f}"
    )
    for name, row in (("0.60", row60), ("0.65", row65)):
        print(
            f"  floor {name}: {int(row['n_retained'])} coefficients, "
            f"fit R^2={row['r2_fit']:.3f}, test R^2={row['r2_test']:.3f}"
        )
    print(
        f"  selected floor {args.r2_floor:.2f}: {n_pruned} coefficients, "
        f"fit R^2={r2_pruned_fit:.3f}, test R^2={r2_pruned_test:.3f}"
    )

    # --- LaTeX -----------------------------------------------------------
    scaler = data["scaler"]
    scaled_tex = (
        "% Auto-generated by paper_scripts/explainability_example/realstate_mmpo2_polynomial.py\n"
        f"% Dataset: UCI Real Estate Valuation (id {UCI_DATASET_ID}); "
        f"model: MMPO2, degree={args.degree}, bond_dim={args.bond_dim}\n"
        f"% Split R^2: train={metrics['train']['r2']:.4f}, "
        f"val={metrics['val']['r2']:.4f}, test={metrics['test']['r2']:.4f}\n"
        "% x_i denotes the standardised feature: "
        "x_i=(raw_i-mu_i)/sigma_i.\n"
        f"% Full polynomial: {total_nonconstant} non-constant terms.  "
        f"A {n_pruned}-coefficient backward-elimination pruned version "
        "is in polynomial_pruned.tex.\n\n"
        + r"\begin{equation}" + "\n"
        + r"\label{eq:mmpo2-realstate}" + "\n"
        + polynomial_latex_by_degree(
            coef,
            len(feature_names),
            variable="x",
            terms_per_line=args.terms_per_line,
        )
        + "\n"
        + r"\end{equation}" + "\n\n"
        + interaction_example(coef, feature_names, variable="x")
    )
    (outdir / "polynomial.tex").write_text(scaled_tex)
    (outdir / "features.tex").write_text(
        feature_table(feature_names, scaler)
    )
    (outdir / "coefficients.tex").write_text(
        coefficients_table(coef, feature_names, args.degree, variable="x")
    )

    pruned_tex = (
        "% Auto-generated by paper_scripts/explainability_example/realstate_mmpo2_polynomial.py\n"
        f"% Backward elimination at fit R^2 >= {args.r2_floor:.2f}; "
        f"{n_pruned} coefficients retained (no refit).\n"
        f"% Fit R^2={r2_pruned_fit:.4f}, test R^2={r2_pruned_test:.4f} "
        f"(full: fit {r2_full_fit:.4f}, test {r2_full_test:.4f}).\n"
        "% x_i denotes the standardised feature: x_i=(raw_i-mu_i)/sigma_i.\n\n"
        + r"\begin{equation}" + "\n"
        + r"\label{eq:mmpo2-realstate-pruned}" + "\n"
        + polynomial_latex_by_degree(
            pruned_coef,
            len(feature_names),
            variable="x",
            terms_per_line=args.terms_per_line,
        )
        + "\n"
        + r"\end{equation}" + "\n\n"
        + r"\paragraph{Pruned polynomial.}" + "\n"
        + r"Starting from the full polynomial, terms are removed one at a "
        + r"time; at each step the removed term is the one whose deletion "
        + r"increases the fit-split SSE the least.  Coefficients are never "
        + rf"refit.  At the $R^2\ge {args.r2_floor:.2f}$ cutoff, "
        + rf"{n_pruned} of {len(coef)} coefficients remain, with "
        + rf"fit $R^2={r2_pruned_fit:.3f}$ and test "
        + rf"$R^2={r2_pruned_test:.3f}$ (full polynomial: "
        + rf"fit $R^2={r2_full_fit:.3f}$, test $R^2={r2_full_test:.3f}$)."
        + "\n"
    )
    (outdir / "polynomial_pruned.tex").write_text(pruned_tex)
    (outdir / "pruned_coefficients.tex").write_text(
        coefficients_table(
            pruned_coef,
            feature_names,
            args.degree,
            variable="x",
            caption=(
                "Coefficients retained by backward elimination at fit "
                f"$R^2\\ge {args.r2_floor:.2f}$."
            ),
            label="tab:mmpo2-pruned",
        )
    )

    preview = (
        r"\documentclass{article}" + "\n"
        r"\usepackage{amsmath,booktabs,longtable}" + "\n"
        r"\usepackage{graphicx}" + "\n"
        r"\usepackage[margin=1in]{geometry}" + "\n"
        r"\begin{document}" + "\n\n"
        r"\section*{Degree-3 MMPO2 polynomial on the Real Estate Valuation data}"
        + "\n\n"
        + rf"This document reports the exact polynomial represented by a "
        + rf"degree-{args.degree} MMPO2 trained on the six-feature UCI Real "
        + rf"Estate Valuation dataset.  The inputs are standardised, "
        + rf"$x_i=(\tilde{{x}}_i-\mu_i)/\sigma_i$.  The full polynomial is "
        + rf"split into its constant, linear, quadratic and cubic parts.  A "
        + rf"pruned version is obtained by greedy backward elimination with "
        + rf"the coefficients held fixed: starting from the full polynomial, "
        + rf"the term whose deletion increases the fit-split SSE the least is "
        + rf"removed at each step, and pruning stops at fit "
        + rf"$R^2\ge {args.r2_floor:.2f}$.  The retained polynomial has "
        + rf"{n_pruned} of {len(coef)} coefficients, with fit "
        + rf"$R^2={r2_pruned_fit:.3f}$ and test "
        + rf"$R^2={r2_pruned_test:.3f}$ (full polynomial: fit "
        + rf"$R^2={r2_full_fit:.3f}$, test $R^2={r2_full_test:.3f}$)."
        + "\n\n"
        + r"\section*{Polynomials}" + "\n"
        + r"\subsection*{Full polynomial}" + "\n"
        + r"\input{polynomial.tex}" + "\n\n"
        + r"\subsection*{Pruned polynomial}" + "\n"
        + r"\input{polynomial_pruned.tex}" + "\n\n"
        + r"\section*{Plots}" + "\n"
        + r"\input{figures.tex}" + "\n\n"
        + r"\section*{Tables}" + "\n"
        + r"\subsection*{Feature standardisation}" + "\n"
        + r"\input{features.tex}" + "\n\n"
        + r"\subsection*{Retained coefficients}" + "\n"
        + r"\input{pruned_coefficients.tex}" + "\n\n"
        + r"% The full coefficient table is large and is therefore commented out."
        + "\n"
        + r"% \subsection*{All coefficients}" + "\n"
        + r"% \input{coefficients.tex}" + "\n"
        + r"\end{document}" + "\n"
    )
    (outdir / "preview.tex").write_text(preview)

    # Optional: re-expand in the original units.
    if args.units in {"raw", "both"}:
        raw_coef = reexpand_in_raw_units(coef, scaler)
        raw_tex = (
            "% Auto-generated by paper_scripts/explainability_example/realstate_mmpo2_polynomial.py\n"
            "% Polynomial re-expanded in the ORIGINAL feature units (u_i).\n\n"
            + r"\begin{equation}" + "\n"
            + r"\label{eq:mmpo2-realstate-raw}" + "\n"
            + polynomial_latex_by_degree(
                raw_coef,
                len(feature_names),
                variable="u",
                terms_per_line=args.terms_per_line,
            )
            + "\n"
            + r"\end{equation}" + "\n\n"
            + feature_table(feature_names, scaler)
        )
        (outdir / "polynomial_raw.tex").write_text(raw_tex)

    # Machine-readable full coefficient table.
    rows = []
    for exponents, c in sorted(coef.items(), key=lambda kv: (sum(kv[0]), kv[0])):
        rows.append(
            {
                "degree": int(sum(exponents)),
                "monomial": "*".join(
                    f"x{j + 1}^{e}" for j, e in enumerate(exponents) if e
                )
                or "1",
                "coefficient": c,
            }
        )
    pd.DataFrame(rows).to_csv(outdir / "coefficients.csv", index=False)

    # Machine-readable retained (pruned) coefficients.
    pruned_rows = []
    for exp, c in sorted(pruned_coef.items(), key=lambda kv: (sum(kv[0]), kv[0])):
        pruned_rows.append(
            {
                "degree": int(sum(exp)),
                "monomial": "*".join(
                    f"x{j + 1}^{e}" for j, e in enumerate(exp) if e
                )
                or "1",
                "coefficient": c,
                "features": "; ".join(
                    feature_names[j] for j, e in enumerate(exp) if e
                ),
            }
        )
    pd.DataFrame(pruned_rows).to_csv(
        outdir / "pruned_coefficients.csv", index=False
    )

    # --- plots -----------------------------------------------------------
    plot_paths = None
    pruned_plot_paths = None
    backward_plot_paths = None
    decade_plot_paths = None
    decade_table = None
    if not args.no_plot:
        plot_paths = plot_slices(
            coef,
            feature_names,
            args.fill,
            outdir,
            predict_fn=lambda X: predict(ntn, X),
            variable="x",
        )
        pruned_plot_paths = plot_slices(
            coef,
            feature_names,
            args.fill,
            outdir,
            predict_fn=lambda X: predict(ntn, X),
            coef_approx=pruned_coef,
            variable="x",
            suffix="_pruned",
        )
        backward_plot_paths = plot_backward_elimination(
            be_df,
            r2_full_fit,
            r2_full_test,
            args.r2_floor,
            n_pruned,
            outdir,
            floors=(0.60, 0.65),
        )
        decade_pdf, decade_png, decade_table = plot_r2_decades(
            be_df, n_pruned, total_nonconstant, outdir
        )
        decade_plot_paths = (decade_pdf, decade_png)
        print(f"Saved slices to {plot_paths[0]} and {plot_paths[1]}")
        print(f"Saved pruned comparison to {pruned_plot_paths[0]}")
        print(f"Saved backward-elimination plot to {backward_plot_paths[0]}")
        print(f"Saved R^2-by-fraction plot to {decade_plot_paths[0]}")

    # --- LaTeX figure environments ---------------------------------------
    if plot_paths is not None:
        figures_tex = (
            "% Auto-generated by paper_scripts/explainability_example/realstate_mmpo2_polynomial.py\n"
            "% Figure files live in the same directory as this file.\n\n"
            + r"\begin{figure}[htbp]" + "\n"
            + r"\centering" + "\n"
            + r"\includegraphics[width=\textwidth]{realstate_mmpo2_slices.pdf}" + "\n"
            + r"\caption{One-feature slices of the full degree-3 MMPO2 polynomial "
            r"on the Real Estate Valuation data.  Each panel varies one "
            r"standardised feature $x_i$ while holding the other five at "
            r"$x_k=1$; the vertical dashed line marks this reference value and "
            r"the horizontal dotted line marks the corresponding prediction.  "
            r"The slice is a mathematical section of the polynomial, not a "
            r"data-supported counterfactual.}" + "\n"
            + r"\label{fig:mmpo2-slices}" + "\n"
            + r"\end{figure}" + "\n\n"
            + r"\begin{figure}[htbp]" + "\n"
            + r"\centering" + "\n"
            + r"\includegraphics[width=\textwidth]{realstate_mmpo2_slices_pruned.pdf}" + "\n"
            + rf"\caption{{Full polynomial (solid) and backward-eliminated "
            rf"polynomial (dashed) on the same one-feature slices.  The pruned "
            rf"model keeps {n_pruned} of {len(coef)} coefficients while "
            rf"maintaining fit $R^2={r2_pruned_fit:.3f}$ and test "
            rf"$R^2={r2_pruned_test:.3f}$.}}" + "\n"
            + r"\label{fig:mmpo2-slices-pruned}" + "\n"
            + r"\end{figure}" + "\n\n"
            + r"\begin{figure}[htbp]" + "\n"
            + r"\centering" + "\n"
            + r"\includegraphics[width=\textwidth]{backward_elimination.pdf}" + "\n"
            + r"\caption{Backward elimination with fixed coefficients.  "
            r"Starting from the full polynomial, at each step the term whose "
            r"deletion increases the fit-split SSE the least is removed.  The "
            r"solid and dashed curves show fit and test $R^2$; the dotted "
            r"lines mark the 0.60 and 0.65 levels, and the red point is the "
            rf"selected {n_pruned}-coefficient cutoff "
            rf"(fit $R^2={r2_pruned_fit:.3f}$, test $R^2={r2_pruned_test:.3f}$).}}"
            + "\n"
            + r"\label{fig:mmpo2-backward}" + "\n"
            + r"\end{figure}" + "\n"
        )
    else:
        figures_tex = "% Plots disabled (--no-plot).\n"
    (outdir / "figures.tex").write_text(figures_tex)

    backward_summary = {
        "rule": "greedy backward elimination, fixed coefficients, no refit",
        "r2_floor_selected": args.r2_floor,
        "n_retained_selected": n_pruned,
        "r2_fit_selected": r2_pruned_fit,
        "r2_test_selected": r2_pruned_test,
        "cutoff_060": {
            "n_retained": int(row60["n_retained"]),
            "r2_fit": float(row60["r2_fit"]),
            "r2_test": float(row60["r2_test"]),
        },
        "cutoff_065": {
            "n_retained": int(row65["n_retained"]),
            "r2_fit": float(row65["r2_fit"]),
            "r2_test": float(row65["r2_test"]),
        },
        "retained": [
            {
                "degree": int(sum(exp)),
                "monomial": "*".join(
                    f"x{j + 1}^{e}" for j, e in enumerate(exp) if e
                )
                or "1",
                "coefficient": float(c),
            }
            for exp, c in sorted(
                pruned_coef.items(), key=lambda kv: (sum(kv[0]), kv[0])
            )
        ],
    }

    summary = {
        "dataset": "realstate (UCI 477)",
        "model": "MMPO2",
        "degree": args.degree,
        "bond_dim": args.bond_dim,
        "seed": args.seed,
        "metrics": metrics,
        "n_monomials": len(coef),
        "extraction_max_abs_error": max_err,
        "theory_check": theory_check,
        "backward_elimination": backward_summary,
        "fill_value_for_slices": args.fill,
        "feature_names": feature_names,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": {
            "*".join(
                f"x{j + 1}^{e}" for j, e in enumerate(exponents) if e
            )
            or "1": c
            for exponents, c in coef.items()
        },
        "outputs": {
            "preview_tex": str(outdir / "preview.tex"),
            "preview_pdf": str(outdir / "preview.pdf"),
            "polynomial_tex": str(outdir / "polynomial.tex"),
            "features_tex": str(outdir / "features.tex"),
            "figures_tex": str(outdir / "figures.tex"),
            "polynomial_pruned_tex": str(outdir / "polynomial_pruned.tex"),
            "pruned_coefficients_tex": str(outdir / "pruned_coefficients.tex"),
            "pruned_coefficients_csv": str(outdir / "pruned_coefficients.csv"),
            "backward_elimination_csv": str(outdir / "backward_elimination.csv"),
            "r2_decades_csv": str(outdir / "r2_decades.csv")
            if decade_table is not None
            else None,
            "coefficients_tex": str(outdir / "coefficients.tex"),
            "coefficients_csv": str(outdir / "coefficients.csv"),
            "slices_pdf": str(plot_paths[0]) if plot_paths else None,
            "slices_png": str(plot_paths[1]) if plot_paths else None,
            "slices_pruned_pdf": str(pruned_plot_paths[0])
            if pruned_plot_paths
            else None,
            "slices_pruned_png": str(pruned_plot_paths[1])
            if pruned_plot_paths
            else None,
            "backward_elimination_pdf": str(backward_plot_paths[0])
            if backward_plot_paths
            else None,
            "backward_elimination_png": str(backward_plot_paths[1])
            if backward_plot_paths
            else None,
            "r2_decades_pdf": str(decade_plot_paths[0])
            if decade_plot_paths
            else None,
            "r2_decades_png": str(decade_plot_paths[1])
            if decade_plot_paths
            else None,
        },
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
