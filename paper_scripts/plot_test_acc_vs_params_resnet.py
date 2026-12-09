#!/usr/bin/env python3
"""Standalone: add ResNets to the test-accuracy-vs-parameters plot.

Trains torchvision-style ResNet-18 variants (width-scaled, 28x28 grayscale
stem) on MNIST / Fashion-MNIST, then plots them together with the CMPO2 /
TeMPO / TNML-F / CNN numbers already used by
``plot_test_acc_vs_params.py``.

Nothing in the main training pipeline is touched. Results are cached in
``paper_scripts/resnet_results.json`` so re-running only retrains missing
configurations.

Examples::

    python paper_scripts/plot_test_acc_vs_params_resnet.py            # train + plot
    python paper_scripts/plot_test_acc_vs_params_resnet.py --plot-only
    python paper_scripts/plot_test_acc_vs_params_resnet.py --epochs 30 --seeds 42 10090
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms
from torchvision.models.resnet import BasicBlock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
import plot_test_acc_vs_params as base  # noqa: E402

CACHE_PATH = SCRIPT_DIR / "resnet_results.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "images" / "test_acc_vs_params.pdf"

DATASET_INFO = {
    "MNIST": dict(cls=datasets.MNIST, channels=1, image_size=28, n_classes=10),
    "FASHION_MNIST": dict(
        cls=datasets.FashionMNIST, channels=1, image_size=28, n_classes=10
    ),
}


# ---------------------------------------------------------------------------
# Model: torchvision ResNet-18 adapted to 28x28 grayscale (CIFAR-style stem)
# ---------------------------------------------------------------------------
class ResNetCNN(nn.Module):
    """ResNet with torchvision ``BasicBlock``s.

    ``base_width`` controls the parameter count; stage widths are
    ``base_width * (1, 2, 4, 8)``. ``n_blocks=2`` reproduces ResNet-18
    (at ``base_width=64``) with a small-image stem.
    """

    def __init__(self, input_channels=1, n_classes=10, base_width=64, n_blocks=2):
        super().__init__()
        widths = (base_width, base_width * 2, base_width * 4, base_width * 8)
        self.inplanes = widths[0]

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, widths[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(BasicBlock, widths[0], n_blocks, 1)
        self.layer2 = self._make_layer(BasicBlock, widths[1], n_blocks, 2)
        self.layer3 = self._make_layer(BasicBlock, widths[2], n_blocks, 2)
        self.layer4 = self._make_layer(BasicBlock, widths[3], n_blocks, 2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(widths[3], n_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [block(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_dataset(name, data_dir):
    info = DATASET_INFO[name]
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_ds = info["cls"](data_dir, train=True, download=True, transform=transform)
    test_ds = info["cls"](data_dir, train=False, download=True, transform=transform)

    total = len(train_ds)
    n_val = int(total * 0.15)
    train_sub, val_sub = random_split(
        train_ds, [total - n_val, n_val], generator=torch.Generator().manual_seed(42)
    )

    def as_tensors(subset):
        loader = DataLoader(subset, batch_size=len(subset), shuffle=False)
        x, y = next(iter(loader))
        return x.float(), y

    return {
        "train": as_tensors(train_sub),
        "val": as_tensors(val_sub),
        "test": as_tensors(test_ds),
    }, info


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, x, y, batch_size, device):
    model.eval()
    correct = 0
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / len(x)


def train_one(dataset, base_width, n_blocks, seed, epochs, patience, batch_size, lr,
              data_dir, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data, info = load_dataset(dataset, data_dir)
    model = ResNetCNN(
        input_channels=info["channels"],
        n_classes=info["n_classes"],
        base_width=base_width,
        n_blocks=n_blocks,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_loader = DataLoader(
        TensorDataset(*data["train"]), batch_size=batch_size, shuffle=True
    )
    x_val, y_val = data["val"]
    x_test, y_test = data["test"]

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    best_val, best_state, best_epoch, stale = 0.0, None, -1, 0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_acc = evaluate(model, x_val, y_val, batch_size, device)
        if val_acc > best_val + 1e-4:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(
                f"    epoch {epoch + 1:2d}/{epochs}  val={val_acc * 100:.2f}%  "
                f"best={best_val * 100:.2f}%  ({time.time() - t0:.0f}s)"
            )
        if stale >= patience:
            print(f"    early stop at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    test_acc = evaluate(model, x_test, y_test, batch_size, device) * 100

    return {
        "dataset": dataset,
        "base_width": base_width,
        "n_blocks": n_blocks,
        "seed": seed,
        "n_parameters": n_params,
        "test_accuracy": test_acc,
        "best_val_accuracy": best_val * 100,
        "best_epoch": best_epoch,
        "train_seconds": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def cache_key(record):
    return f"{record['dataset']}|w{record['base_width']}|b{record['n_blocks']}|s{record['seed']}"


def load_cache():
    if CACHE_PATH.exists():
        with open(CACHE_PATH) as f:
            entries = json.load(f)
        return {cache_key(e): e for e in entries}
    return {}


def save_cache(cache):
    entries = sorted(cache.values(), key=lambda e: (
        e["dataset"], e["base_width"], e["seed"]
    ))
    with open(CACHE_PATH, "w") as f:
        json.dump(entries, f, indent=2)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def aggregate(records, dataset, width):
    runs = [r for r in records
            if r["dataset"] == dataset and r["base_width"] == width]
    if not runs:
        return None
    accs = np.array([r["test_accuracy"] for r in runs])
    return runs[0]["n_parameters"], accs.mean(), accs.std() if len(accs) > 1 else 0.0


def plot_dataset(ax, cmpo2_data, cpd_data, tnml_data, cnn_data, resnet_data, title,
                 ntn_data=None):
    cmpo2_data = sorted(cmpo2_data)
    cpd_data = sorted(cpd_data, key=lambda d: d[2])
    tnml_data = sorted(tnml_data, key=lambda d: d[2])

    ax.errorbar(
        [d[0] for d in cmpo2_data], [d[1] for d in cmpo2_data],
        yerr=[d[2] for d in cmpo2_data], fmt="o", c="#1f77b4", markersize=4,
        alpha=0.7, label="G-CMPO2", capsize=2, elinewidth=0.8,
    )
    ax.plot(
        [d[2] for d in cpd_data], [d[3] for d in cpd_data], "s-", color="#ff7f0e",
        markersize=6, linewidth=1.5, label="TeMPO",
    )
    ax.plot(
        [d[2] for d in tnml_data], [d[3] for d in tnml_data], "^-", color="#2ca02c",
        markersize=6, linewidth=1.5, label="TNML-F",
    )

    if cnn_data:
        cnn_data = sorted(cnn_data)
        ax.errorbar(
            [d[0] for d in cnn_data], [d[1] for d in cnn_data],
            yerr=[d[2] for d in cnn_data], fmt="d", c="#d62728", markersize=4,
            alpha=0.7, label="CNN + MLP", capsize=2, elinewidth=0.8,
        )

    if resnet_data:
        resnet_data = sorted(resnet_data)
        ax.errorbar(
            [d[0] for d in resnet_data], [d[1] for d in resnet_data],
            yerr=[d[2] for d in resnet_data], fmt="o-", c="#8c564b", markersize=5,
            linewidth=1.2, alpha=0.85, label="ResNet-18", capsize=2, elinewidth=0.8,
        )

    if ntn_data:
        ntn_data = sorted(ntn_data)
        ax.errorbar(
            [d[0] for d in ntn_data], [d[1] for d in ntn_data],
            yerr=[d[2] for d in ntn_data], fmt="p", c="#9467bd", markersize=5,
            alpha=0.7, label="N-CMPO2", capsize=2, elinewidth=0.8,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of Parameters", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["MNIST", "FASHION_MNIST"],
                        choices=list(DATASET_INFO))
    parser.add_argument("--widths", nargs="+", type=int,
                        default=[2, 4, 6, 8, 16, 32, 64],
                        help="base widths (stage widths are x1,x2,x4,x8)")
    parser.add_argument("--blocks", type=int, default=2,
                        help="ResNet blocks per stage (2 = ResNet-18)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", default=str(Path.home() / "data"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="retrain cached runs")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--add-ntn", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    cache = load_cache()
    if not args.plot_only:
        for dataset in args.datasets:
            for width in args.widths:
                for seed in args.seeds:
                    record = dict(
                        dataset=dataset, base_width=width, n_blocks=args.blocks,
                        seed=seed,
                    )
                    key = cache_key(record)
                    if key in cache and not args.force:
                        print(f"[cached] {key}")
                        continue
                    print(f"[train]  {key}")
                    cache[key] = train_one(
                        dataset=dataset, base_width=width, n_blocks=args.blocks,
                        seed=seed, epochs=args.epochs, patience=args.patience,
                        batch_size=args.batch_size, lr=args.lr,
                        data_dir=args.data_dir, device=args.device,
                    )
                    print(
                        f"          params={cache[key]['n_parameters']:,}  "
                        f"test={cache[key]['test_accuracy']:.2f}%"
                    )
                    save_cache(cache)

    records = list(cache.values())
    if args.train_only:
        print(f"Training cache saved to: {CACHE_PATH}")
        return

    mnist_cmpo2 = base.load_cmpo2_results(base.MNIST_DIR)
    fashion_cmpo2 = base.load_cmpo2_results(base.FASHION_DIR)
    mnist_cnn = base.load_cnn_results(base.CNN_MNIST_DIR)
    fashion_cnn = base.load_cnn_results(base.CNN_FASHION_DIR)

    mnist_ntn = fashion_ntn = None
    if args.add_ntn:
        mnist_ntn = base.load_ntn_cmpo2_results(base.NTN_MNIST_DIR)
        fashion_ntn = base.load_ntn_cmpo2_results(base.NTN_FASHION_DIR)

    def resnet_data(dataset):
        points = [aggregate(records, dataset, w) for w in args.widths]
        return [p for p in points if p is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_dataset(ax1, mnist_cmpo2, base.cpd_mnist, base.tnml_mnist, mnist_cnn,
                 resnet_data("MNIST"), "MNIST", ntn_data=mnist_ntn)
    plot_dataset(ax2, fashion_cmpo2, base.cpd_fashion, base.tnml_fashion, fashion_cnn,
                 resnet_data("FASHION_MNIST"), "Fashion-MNIST", ntn_data=fashion_ntn)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    label_to_handle = dict(zip(labels1, handles1))
    for h, l in zip(handles2, labels2):
        label_to_handle.setdefault(l, h)
    label_order = ["G-CMPO2", "TeMPO", "TNML-F", "CNN + MLP", "ResNet-18", "N-CMPO2"]
    handles = [label_to_handle[l] for l in label_order if l in label_to_handle]
    labels = [l for l in label_order if l in label_to_handle]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Plot saved to: {args.output}")
    plt.close()


if __name__ == "__main__":
    main()
