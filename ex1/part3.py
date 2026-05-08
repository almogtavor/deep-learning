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
from sklearn.decomposition import PCA

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "cifar10_subset.npz"
OUT_DIR = ROOT / "outputs" / "part3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)
SEED = 0
NUM_CLASSES = 10
BATCH = 64

GRID_MOMENTUMS = [0.0, 0.5, 0.9]
GRID_LRS = [1e-3, 1e-2, 1e-1]
GRID_STDS = [0.001, 0.01, 0.1]
GRID_EPOCHS = 12
EPOCHS = 25


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)


def load_subset():
    if not DATA_PATH.exists():
        raise SystemExit(f"Missing {DATA_PATH}; run part1.py first.")
    d = np.load(DATA_PATH)
    return (
        d["train_x"].astype(np.float32),  # (N, 3, 32, 32)
        d["train_y"].astype(np.int64),
        d["test_x"].astype(np.float32),
        d["test_y"].astype(np.int64),
    )


def to_device(*arrays):
    return tuple(torch.from_numpy(a).to(DEVICE) for a in arrays)


class ConvBlock(nn.Module):
    """3x3 conv with optional residual skip when channels match."""

    def __init__(self, in_ch, out_ch, residual=False):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.residual = residual and in_ch == out_ch

    def forward(self, x):
        h = self.conv(x)
        if self.residual:
            h = h + x
        return F.relu(h)


class CNN(nn.Module):
    """k conv layers split across two stages with a 2x2 maxpool between.

    Stage 1: ceil(k/2) conv layers (3 -> c_first, then c_first -> c_first ...).
    Stage 2: floor(k/2) conv layers (c_first -> c_first ..., then -> c_last).
    Two 2x2 max-pools collapse 32x32 -> 16x16 -> 8x8.
    Head: Linear(8*8*c_last, fc_dim) -> ReLU -> Dropout? -> Linear(fc_dim, 10).
    """

    def __init__(self, depth=2, filters=(64, 16), fc_dim=784,
                 dropout=0.0, residual=False):
        super().__init__()
        c_first, c_last = filters
        n1 = (depth + 1) // 2
        n2 = depth - n1

        layers = [ConvBlock(3, c_first, residual=False)]
        for _ in range(n1 - 1):
            layers.append(ConvBlock(c_first, c_first, residual=residual))
        layers.append(nn.MaxPool2d(2, 2))

        if n2 > 0:
            for _ in range(n2 - 1):
                layers.append(ConvBlock(c_first, c_first, residual=residual))
            layers.append(ConvBlock(c_first, c_last, residual=False))
            feat_ch = c_last
        else:
            feat_ch = c_first
        layers.append(nn.MaxPool2d(2, 2))

        self.features = nn.Sequential(*layers)
        self.fc1 = nn.Linear(8 * 8 * feat_ch, fc_dim)
        self.fc2 = nn.Linear(fc_dim, NUM_CLASSES)
        self.dropout_p = dropout

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        if self.dropout_p > 0:
            x = F.dropout(x, p=self.dropout_p, training=self.training)
        return self.fc2(x)


def init_gaussian(model, std):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def init_xavier(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def evaluate(model, x, y, criterion):
    model.eval()
    n = len(x)
    total_loss, total_correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, n, 128):
            xx, yy = x[i : i + 128], y[i : i + 128]
            logits = model(xx)
            loss = criterion(logits, yy)
            total_loss += loss.item() * xx.size(0)
            total_correct += (logits.argmax(1) == yy).sum().item()
    return total_loss / n, total_correct / n


def train_model(model, train_x, train_y, test_x, test_y, optimizer, epochs):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    n = len(train_x)
    history = {
        "train_loss": [], "test_loss": [],
        "train_acc": [], "test_acc": [],
        "epoch_wall_s": [],
    }
    t0 = time.time()
    for _ in range(epochs):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        running_loss, running_correct = 0.0, 0
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            x, y = train_x[idx], train_y[idx]
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
            running_correct += (logits.argmax(1) == y).sum().item()
        history["train_loss"].append(running_loss / n)
        history["train_acc"].append(running_correct / n)
        test_loss, test_acc = evaluate(model, test_x, test_y, criterion)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["epoch_wall_s"].append(time.time() - ep_t0)
    history["wall_time_s"] = time.time() - t0
    return history


def serialize_history(h):
    return {
        "train_loss": [float(v) for v in h["train_loss"]],
        "test_loss": [float(v) for v in h["test_loss"]],
        "train_acc": [float(v) for v in h["train_acc"]],
        "test_acc": [float(v) for v in h["test_acc"]],
        "epoch_wall_s": [float(v) for v in h["epoch_wall_s"]],
        "wall_time_s": float(h["wall_time_s"]),
    }


def summarize(h):
    return {
        "final_train_loss": float(h["train_loss"][-1]),
        "final_test_loss": float(h["test_loss"][-1]),
        "final_train_acc": float(h["train_acc"][-1]),
        "final_test_acc": float(h["test_acc"][-1]),
        "wall_time_s": float(h["wall_time_s"]),
    }


def plot_two(histories, labels, item_name):
    epochs = range(1, len(histories[0]["train_loss"]) + 1)

    def lab(l, h, kind):
        spe = h["wall_time_s"] / len(h["train_loss"])
        return f"{l} {kind} ({spe:.2f}s/ep)"

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for h, l in zip(histories, labels):
        line, = ax.plot(epochs, h["train_loss"], label=lab(l, h, "train"))
        ax.plot(epochs, h["test_loss"], "--", color=line.get_color(),
                label=lab(l, h, "test"))
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"{item_name} - loss")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_DIR / f"{item_name}_loss.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for h, l in zip(histories, labels):
        line, = ax.plot(epochs, h["train_acc"], label=lab(l, h, "train"))
        ax.plot(epochs, h["test_acc"], "--", color=line.get_color(),
                label=lab(l, h, "test"))
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy")
    ax.set_title(f"{item_name} - accuracy")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_DIR / f"{item_name}_acc.png", dpi=120)
    plt.close(fig)


def grid_search(train_x, train_y, test_x, test_y):
    grid = []
    best = None
    for momentum in GRID_MOMENTUMS:
        for lr in GRID_LRS:
            for std in GRID_STDS:
                set_seed()
                model = CNN()
                init_gaussian(model, std)
                opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
                h = train_model(model, train_x, train_y, test_x, test_y, opt, GRID_EPOCHS)
                row = {
                    "momentum": momentum, "lr": lr, "init_std": std,
                    "final_test_acc": float(h["test_acc"][-1]),
                    "final_train_acc": float(h["train_acc"][-1]),
                    "final_test_loss": float(h["test_loss"][-1]),
                    "final_train_loss": float(h["train_loss"][-1]),
                }
                grid.append(row)
                print(
                    f"  m={momentum} lr={lr} std={std}: "
                    f"test={row['final_test_acc']:.3f} train={row['final_train_acc']:.3f}"
                )
                if best is None or row["final_test_acc"] > best["final_test_acc"]:
                    best = row
    return best, grid


def run_baseline_full(train_x, train_y, test_x, test_y, best):
    set_seed()
    model = CNN()
    init_gaussian(model, best["init_std"])
    opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
    return train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)


def main():
    print(f"Device: {DEVICE}")
    train_x_np, train_y_np, test_x_np, test_y_np = load_subset()
    train_x, train_y, test_x, test_y = to_device(train_x_np, train_y_np, test_x_np, test_y_np)

    results = {
        "device": str(DEVICE),
        "grid_values": {
            "momentum": GRID_MOMENTUMS, "lr": GRID_LRS, "init_std": GRID_STDS,
            "epochs_per_grid_run": GRID_EPOCHS,
        },
        "epochs_per_full_run": EPOCHS,
        "batch_size": BATCH,
        "histories": {},
    }

    print("\n=== Item 1 - Baseline grid search ===")
    best, grid = grid_search(train_x, train_y, test_x, test_y)
    print(f"Best: {best}")
    results["item1_grid"] = grid
    results["item1_best_config"] = best

    print("\n=== Item 1 - Best baseline full run ===")
    baseline_hist = run_baseline_full(train_x, train_y, test_x, test_y, best)
    results["item1_baseline_final"] = summarize(baseline_hist)
    results["histories"]["item1_baseline"] = serialize_history(baseline_hist)
    plot_two([baseline_hist], ["SGD baseline"], "item1_baseline")
    print(f"Baseline: {summarize(baseline_hist)}")

    print("\n=== Item 2 - Adam ===")
    set_seed()
    model = CNN()
    init_gaussian(model, best["init_std"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    adam_hist = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
    results["item2_adam_final"] = summarize(adam_hist)
    results["histories"]["item2_adam"] = serialize_history(adam_hist)
    plot_two([baseline_hist, adam_hist], ["SGD+momentum", "Adam (lr=1e-3)"], "item2_adam_vs_sgd")
    print(f"Adam: {summarize(adam_hist)}")

    print("\n=== Item 3 - Xavier ===")
    set_seed()
    model = CNN()
    init_xavier(model)
    opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
    xavier_hist = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
    results["item3_xavier_final"] = summarize(xavier_hist)
    results["histories"]["item3_xavier"] = serialize_history(xavier_hist)
    plot_two([baseline_hist, xavier_hist], ["Gaussian init", "Xavier init"], "item3_xavier")
    print(f"Xavier: {summarize(xavier_hist)}")

    print("\n=== Item 4 - Regularization ===")
    set_seed()
    model = CNN()
    init_gaussian(model, best["init_std"])
    opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"], weight_decay=1e-3)
    wd_hist = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
    set_seed()
    model = CNN(dropout=0.5)
    init_gaussian(model, best["init_std"])
    opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
    drop_hist = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
    results["item4_wd_final"] = summarize(wd_hist)
    results["item4_dropout_final"] = summarize(drop_hist)
    results["histories"]["item4_wd"] = serialize_history(wd_hist)
    results["histories"]["item4_dropout"] = serialize_history(drop_hist)
    plot_two(
        [baseline_hist, wd_hist, drop_hist],
        ["baseline", "weight_decay=1e-3", "dropout=0.5"],
        "item4_regularization",
    )
    print(f"WD: {summarize(wd_hist)}")
    print(f"Drop: {summarize(drop_hist)}")

    print("\n=== Item 5 - PCA whitening ===")
    pca = PCA(whiten=True, random_state=SEED)
    train_flat = train_x_np.reshape(len(train_x_np), -1)
    test_flat = test_x_np.reshape(len(test_x_np), -1)
    train_x_pca = pca.fit_transform(train_flat).astype(np.float32)
    test_x_pca = pca.transform(test_flat).astype(np.float32)
    train_x_p = torch.from_numpy(train_x_pca.reshape(-1, 3, 32, 32)).to(DEVICE)
    test_x_p = torch.from_numpy(test_x_pca.reshape(-1, 3, 32, 32)).to(DEVICE)
    set_seed()
    model = CNN()
    init_gaussian(model, best["init_std"])
    opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
    pca_hist = train_model(model, train_x_p, train_y, test_x_p, test_y, opt, EPOCHS)
    results["item5_pca_final"] = summarize(pca_hist)
    results["item5_pca_components"] = int(train_x_pca.shape[1])
    results["histories"]["item5_pca"] = serialize_history(pca_hist)
    plot_two([baseline_hist, pca_hist], ["raw [0,1]", "PCA whitened"], "item5_pca")
    print(f"PCA: {summarize(pca_hist)}")

    print("\n=== Item 6 - Network width ===")
    width_hists, width_labels = [], []
    for filters in [(64, 16), (256, 64), (512, 256)]:
        print(f"  filters={filters}")
        set_seed()
        model = CNN(filters=filters)
        init_gaussian(model, best["init_std"])
        opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
        h = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
        key = f"item6_filters_{filters[0]}_{filters[1]}"
        results[f"{key}_final"] = summarize(h)
        results["histories"][key] = serialize_history(h)
        width_hists.append(h)
        width_labels.append(f"filters={filters}")
    plot_two(width_hists, width_labels, "item6_width")

    print("\n=== Item 7 - Network depth ===")
    depth_hists, depth_labels = [], []
    for k in [3, 4, 5]:
        print(f"  depth={k}")
        set_seed()
        model = CNN(depth=k)
        init_gaussian(model, best["init_std"])
        opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
        h = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
        results[f"item7_depth_{k}_final"] = summarize(h)
        results["histories"][f"item7_depth_{k}"] = serialize_history(h)
        depth_hists.append(h)
        depth_labels.append(f"depth={k}")
    plot_two(depth_hists, depth_labels, "item7_depth")

    print("\n=== Item 8 (Bonus) - Residual connections ===")
    res_hists, res_labels = [], []
    for k in [3, 4, 5]:
        print(f"  depth={k} (with skip connections)")
        set_seed()
        model = CNN(depth=k, residual=True)
        init_gaussian(model, best["init_std"])
        opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
        h = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
        results[f"item8_depth_{k}_resid_final"] = summarize(h)
        results["histories"][f"item8_depth_{k}_resid"] = serialize_history(h)
        res_hists.append(h)
        res_labels.append(f"depth={k} +skip")
    plot_two(res_hists, res_labels, "item8_residual")

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote results to {OUT_DIR / 'results.json'}")
    print(f"Wrote plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
