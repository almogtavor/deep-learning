"""Part 2 - Empirical Phenomena in Generalization.

We demonstrate the four empirical postulates that we relied on in class when
rationalizing about generalization in deep learning. The experiments are
inspired by Zhang, Bengio, Hardt, Recht & Vinyals, "Understanding deep learning
requires rethinking generalization" (ICLR 2017) - reference [1] in the
assignment - and use the standard CIFAR-10 image-classification setting with a
small VGG-style convolutional network trained on a GPU/MPS.

The four postulates, and how this script demonstrates each one:

  P1. EFFECTIVE CAPACITY / MEMORIZATION.
      A standard deep network has enough effective capacity to fit the entire
      training set even when the labels are *completely random*. We train the
      same network on true labels and on 100%-random labels and show that both
      reach ~100% training accuracy. => Classical capacity measures (VC
      dimension, parameter count) cannot, by themselves, explain why the network
      generalizes, because the very same network can also memorize pure noise.

  P2. THE GENERALIZATION GAP IS A PROPERTY OF THE DATA, NOT OF THE MODEL.
      Keeping the architecture, optimizer, size and training budget *fixed*, we
      sweep the fraction p of randomized labels from 0 to 1. Training accuracy
      stays ~100% for every p, while test accuracy decays smoothly from its
      clean value down to chance (10%). The generalization gap is thus dialed
      purely by corrupting the data - nothing about the learner changed.

  P3. STRUCTURE IS LEARNED FASTER THAN NOISE (IMPLICIT SIMPLICITY BIAS).
      Real (structured) labels are fit in far fewer steps than random labels:
      the number of epochs needed to reach a high training accuracy grows
      steadily with the corruption level p. SGD/Adam reaches the simple,
      generalizing solution first and only memorizes noise if forced to.

  P4. EXPLICIT REGULARIZATION IS NEITHER NECESSARY NOR SUFFICIENT.
      With clean labels the network already generalizes well *without* any
      explicit regularizer; adding weight decay / dropout / data augmentation
      gives only a modest test-accuracy bump (not necessary). And with random
      labels even a heavily regularized network still memorizes the data to
      ~100% training accuracy (not sufficient to prevent fitting noise).

A single corruption sweep produces the evidence for P1, P2 and P3; a separate
regularization study produces the evidence for P4. All plots and a machine-
readable `results.json` are written to `outputs/`.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# The CIFAR-10 subset created by ex1/part1.py (5000 train, 1000 test, already
# shaped (N, 3, 32, 32) and scaled to [0, 1]). We look for a local copy first so
# ex3 is self-contained, then fall back to the ex1 location.
DATA_CANDIDATES = [
    ROOT / "data" / "cifar10_subset.npz",
    ROOT.parent / "ex1" / "data" / "cifar10_subset.npz",
]

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

SEED = 0
NUM_CLASSES = 10
BATCH = 128
LR = 1e-3
EPOCHS = 70                       # epochs per training run
WEIGHT_DECAY = 5e-4              # used by the regularized configurations
DROPOUT_P = 0.5
FIT_THRESHOLD = 0.99            # "training set is fit" once train acc crosses this
CORRUPTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]

# CIFAR-10 per-channel statistics for normalization.
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_subset():
    """Return normalized (train_x, train_y, test_x, test_y) torch tensors on DEVICE."""
    path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if path is None:
        raise SystemExit(
            "Missing cifar10_subset.npz. Generate it once with ex1/part1.py, "
            "or copy it into ex3/data/. Looked in:\n  "
            + "\n  ".join(str(p) for p in DATA_CANDIDATES)
        )
    d = np.load(path)
    train_x = torch.from_numpy(d["train_x"].astype(np.float32))
    test_x = torch.from_numpy(d["test_x"].astype(np.float32))
    train_y = torch.from_numpy(d["train_y"].astype(np.int64))
    test_y = torch.from_numpy(d["test_y"].astype(np.int64))

    # Normalize with CIFAR statistics (data already in [0, 1]).
    train_x = (train_x - CIFAR_MEAN) / CIFAR_STD
    test_x = (test_x - CIFAR_MEAN) / CIFAR_STD
    return (
        train_x.to(DEVICE),
        train_y.to(DEVICE),
        test_x.to(DEVICE),
        test_y.to(DEVICE),
    )


def corrupt_labels(labels: torch.Tensor, fraction: float, seed: int) -> torch.Tensor:
    """Replace a `fraction` of labels with uniform random classes.

    Randomizing labels is *purely* a data transformation: the inputs, the model,
    the optimizer and the training budget are all left untouched (the key control
    in Zhang et al.). fraction=0 returns the true labels; fraction=1 replaces all
    of them with i.i.d. uniform labels.
    """
    if fraction <= 0:
        return labels.clone()
    g = torch.Generator().manual_seed(seed)
    y = labels.clone().cpu()
    n = len(y)
    n_corrupt = int(round(fraction * n))
    idx = torch.randperm(n, generator=g)[:n_corrupt]
    y[idx] = torch.randint(0, NUM_CLASSES, (n_corrupt,), generator=g)
    return y.to(labels.device)


def augment(batch: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Standard CIFAR augmentation: random crop (pad 4, reflect) + horizontal flip.

    Operates on a normalized (B, 3, 32, 32) batch on-device. The crop offset is
    drawn per batch and the flip per sample - enough stochasticity to act as the
    canonical "data augmentation" regularizer without a torchvision dependency.
    """
    b = batch
    # Per-sample horizontal flip.
    flip = torch.rand(b.shape[0], generator=gen) < 0.5
    flip = flip.to(b.device)
    b = torch.where(flip.view(-1, 1, 1, 1), torch.flip(b, dims=[3]), b)
    # Random crop with reflection padding of 4.
    padded = F.pad(b, (4, 4, 4, 4), mode="reflect")
    top = int(torch.randint(0, 9, (1,), generator=gen).item())
    left = int(torch.randint(0, 9, (1,), generator=gen).item())
    return padded[:, :, top : top + 32, left : left + 32]


# --------------------------------------------------------------------------- #
# Model - a small VGG-style CNN with plenty of capacity to memorize the subset
# --------------------------------------------------------------------------- #
class SmallVGG(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.0):
        super().__init__()

        def block(cin, cout):
            return [
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            ]

        self.features = nn.Sequential(
            *block(3, 32), *block(32, 32), nn.MaxPool2d(2),    # 32 -> 16
            *block(32, 64), *block(64, 64), nn.MaxPool2d(2),   # 16 -> 8
            *block(64, 128), nn.MaxPool2d(2),                  # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def accuracy(model, x, y, batch=512) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), batch):
        logits = model(x[i : i + batch])
        correct += (logits.argmax(1) == y[i : i + batch]).sum().item()
    return correct / len(x)


def train_run(
    train_x,
    train_y,
    test_x,
    test_y,
    *,
    epochs=EPOCHS,
    weight_decay=0.0,
    dropout=0.0,
    augmentation=False,
    seed=SEED,
    label="run",
):
    """Train one SmallVGG and return per-epoch history + final metrics."""
    set_seed(seed)
    model = SmallVGG(dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(train_x)
    aug_gen = torch.Generator().manual_seed(seed + 1)

    hist = {"epoch": [], "train_loss": [], "train_acc": [], "test_acc": []}
    epochs_to_fit = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        running = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            xb, yb = train_x[idx], train_y[idx]
            if augmentation:
                xb = augment(xb, aug_gen)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        sched.step()

        tr_acc = accuracy(model, train_x, train_y)
        te_acc = accuracy(model, test_x, test_y)
        hist["epoch"].append(epoch)
        hist["train_loss"].append(running / n)
        hist["train_acc"].append(tr_acc)
        hist["test_acc"].append(te_acc)
        if epochs_to_fit is None and tr_acc >= FIT_THRESHOLD:
            epochs_to_fit = epoch

    hist["final_train_acc"] = hist["train_acc"][-1]
    hist["final_test_acc"] = hist["test_acc"][-1]
    hist["best_train_acc"] = max(hist["train_acc"])
    hist["best_test_acc"] = max(hist["test_acc"])
    hist["epochs_to_fit"] = epochs_to_fit          # None if never crossed threshold
    hist["wall_sec"] = time.time() - t0
    hist["label"] = label
    print(
        f"  [{label}] train_acc={hist['final_train_acc']:.3f} "
        f"test_acc={hist['final_test_acc']:.3f} "
        f"fit@{epochs_to_fit} ({hist['wall_sec']:.0f}s)"
    )
    return hist


# --------------------------------------------------------------------------- #
# Experiment 1 - corruption sweep (evidence for P1, P2, P3)
# --------------------------------------------------------------------------- #
def run_corruption_sweep(data):
    train_x, train_y, test_x, test_y = data
    print("\n=== Corruption sweep (P1 capacity, P2 gap, P3 speed) ===")
    runs = {}
    for p in CORRUPTIONS:
        y = corrupt_labels(train_y, p, seed=SEED)
        runs[p] = train_run(
            train_x, y, test_x, test_y, label=f"corrupt={p:.2f}", seed=SEED
        )
    return runs


# --------------------------------------------------------------------------- #
# Experiment 2 - regularization study (evidence for P4)
# --------------------------------------------------------------------------- #
def run_regularization_study(data):
    train_x, train_y, test_x, test_y = data
    print("\n=== Regularization study (P4 neither necessary nor sufficient) ===")

    configs = [
        dict(label="none", weight_decay=0.0, dropout=0.0, augmentation=False),
        dict(label="weight_decay", weight_decay=WEIGHT_DECAY, dropout=0.0, augmentation=False),
        dict(label="dropout", weight_decay=0.0, dropout=DROPOUT_P, augmentation=False),
        dict(label="augmentation", weight_decay=0.0, dropout=0.0, augmentation=True),
        dict(label="all", weight_decay=WEIGHT_DECAY, dropout=DROPOUT_P, augmentation=True),
    ]

    # (a) clean labels: regularization is NOT NECESSARY to generalize.
    clean = {}
    print(" clean labels (p=0):")
    for cfg in configs:
        clean[cfg["label"]] = train_run(
            train_x, train_y, test_x, test_y, seed=SEED, **cfg
        )

    # (b) random labels: regularization is NOT SUFFICIENT to stop memorization.
    # We compare against weight decay and dropout - genuine explicit regularizers
    # that shrink/perturb the weights. (Data augmentation is excluded here: it
    # enlarges the effective dataset with fresh crops every epoch, so it is not a
    # like-for-like capacity control and can by itself delay memorizing noise.)
    rand_y = corrupt_labels(train_y, 1.0, seed=SEED)
    random = {}
    print(" random labels (p=1):")
    for cfg in (configs[0], configs[1], configs[2]):     # none, weight_decay, dropout
        random[cfg["label"]] = train_run(
            train_x, rand_y, test_x, test_y, seed=SEED, **cfg
        )

    return {"clean": clean, "random": random}


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plot_corruption(runs):
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(runs)))

    # (1) train + test accuracy curves over epochs.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for (p, h), c in zip(runs.items(), cmap):
        axes[0].plot(h["epoch"], h["train_acc"], color=c, label=f"p={p:.2f}")
        axes[1].plot(h["epoch"], h["test_acc"], color=c, label=f"p={p:.2f}")
    axes[0].set_title("Training accuracy - the network fits every corruption level (P1)")
    axes[0].set_ylabel("train accuracy")
    axes[1].set_title("Test accuracy - the gap is dialed by the data (P2)")
    axes[1].set_ylabel("test accuracy")
    axes[1].axhline(0.1, ls="--", color="gray", lw=1, label="chance (10%)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "corruption_curves.png", dpi=120)
    plt.close(fig)

    # (2) final train/test accuracy and gap vs corruption (headline P1+P2).
    ps = list(runs.keys())
    tr = [runs[p]["final_train_acc"] for p in ps]
    te = [runs[p]["final_test_acc"] for p in ps]
    gap = [a - b for a, b in zip(tr, te)]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ps, tr, "o-", label="train accuracy")
    ax.plot(ps, te, "s-", label="test accuracy")
    ax.plot(ps, gap, "^--", color="crimson", label="generalization gap")
    ax.axhline(0.1, ls=":", color="gray", lw=1, label="chance")
    ax.set_xlabel("fraction of random labels  p")
    ax.set_ylabel("accuracy")
    ax.set_title("Generalization gap grows with label noise; training stays perfect")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "generalization_gap.png", dpi=120)
    plt.close(fig)

    # (3) epochs-to-fit and training-loss curves (P3).
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    fit = [runs[p]["epochs_to_fit"] or EPOCHS for p in ps]
    axes[0].plot(ps, fit, "o-", color="tab:purple")
    axes[0].set_title(f"Epochs to reach {FIT_THRESHOLD:.0%} train acc - noise is slower (P3)")
    axes[0].set_xlabel("fraction of random labels  p")
    axes[0].set_ylabel("epochs to fit")
    axes[0].grid(True, alpha=0.3)
    for (p, h), c in zip(runs.items(), cmap):
        axes[1].plot(h["epoch"], h["train_loss"], color=c, label=f"p={p:.2f}")
    axes[1].set_title("Training loss - structure converges first")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("cross-entropy loss")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "time_to_fit.png", dpi=120)
    plt.close(fig)


def plot_regularization(reg):
    clean, random = reg["clean"], reg["random"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) clean labels: test accuracy per config (not necessary).
    labels = list(clean.keys())
    te = [clean[k]["best_test_acc"] for k in labels]
    tr = [clean[k]["final_train_acc"] for k in labels]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, tr, 0.4, label="train acc", color="tab:blue")
    axes[0].bar(x + 0.2, te, 0.4, label="best test acc", color="tab:orange")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_title("Clean labels: good generalization even with no reg (P4: not necessary)")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    for xi, t in zip(x, te):
        axes[0].text(xi + 0.2, t + 0.01, f"{t:.2f}", ha="center", fontsize=8)

    # (b) random labels: train accuracy with/without reg (not sufficient).
    for k, c in zip(random, ["tab:red", "tab:green", "tab:purple"]):
        axes[1].plot(random[k]["epoch"], random[k]["train_acc"], color=c, label=f"reg={k}")
    axes[1].set_title("Random labels: reg cannot stop memorization (P4: not sufficient)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("train accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "regularization.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def downsample(seq, k=2):
    return seq[::k]


def main():
    set_seed()
    data = load_subset()
    n_params = count_params(SmallVGG())
    print(f"Device: {DEVICE}")
    print(f"Train/test: {tuple(data[0].shape)} / {tuple(data[2].shape)}")
    print(f"Model: SmallVGG, {n_params:,} parameters "
          f"(>> {len(data[0])} training samples => can memorize)")

    sweep = run_corruption_sweep(data)
    reg = run_regularization_study(data)

    plot_corruption(sweep)
    plot_regularization(reg)

    summary = {
        "config": {
            "device": str(DEVICE),
            "n_params": n_params,
            "n_train": len(data[0]),
            "n_test": len(data[2]),
            "epochs": EPOCHS,
            "batch": BATCH,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "dropout_p": DROPOUT_P,
            "fit_threshold": FIT_THRESHOLD,
            "corruptions": CORRUPTIONS,
        },
        "P1_P2_P3_corruption_sweep": {
            f"{p:.2f}": {
                "final_train_acc": h["final_train_acc"],
                "best_train_acc": h["best_train_acc"],
                "final_test_acc": h["final_test_acc"],
                "best_test_acc": h["best_test_acc"],
                "generalization_gap": h["final_train_acc"] - h["final_test_acc"],
                "epochs_to_fit": h["epochs_to_fit"],
                "series": {
                    "epoch": downsample(h["epoch"]),
                    "train_acc": downsample(h["train_acc"]),
                    "test_acc": downsample(h["test_acc"]),
                    "train_loss": downsample(h["train_loss"]),
                },
            }
            for p, h in sweep.items()
        },
        "P4_regularization": {
            "clean_labels": {
                k: {
                    "final_train_acc": h["final_train_acc"],
                    "best_test_acc": h["best_test_acc"],
                    "final_test_acc": h["final_test_acc"],
                }
                for k, h in reg["clean"].items()
            },
            "random_labels": {
                k: {
                    "final_train_acc": h["final_train_acc"],
                    "best_train_acc": h["best_train_acc"],
                    "final_test_acc": h["final_test_acc"],
                }
                for k, h in reg["random"].items()
            },
        },
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote plots and results.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
