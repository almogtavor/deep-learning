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
OUT_DIR = ROOT / "outputs" / "part2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

SEED = 0
INPUT_DIM = 3072
NUM_CLASSES = 10
BATCH = 64

GRID_MOMENTUMS = [0.0, 0.5, 0.9]
GRID_LRS = [1e-3, 1e-2, 1e-1]
GRID_STDS = [0.001, 0.01, 0.1]
GRID_EPOCHS = 15
EPOCHS = 30


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_subset():
    if not DATA_PATH.exists():
        raise SystemExit(f"Missing {DATA_PATH}; run part1.py first to generate it.")
    d = np.load(DATA_PATH)
    train_x = d["train_x"].reshape(len(d["train_x"]), -1).astype(np.float32)
    test_x = d["test_x"].reshape(len(d["test_x"]), -1).astype(np.float32)
    train_y = d["train_y"].astype(np.int64)
    test_y = d["test_y"].astype(np.int64)
    return train_x, train_y, test_x, test_y


def to_device(*arrays):
    return tuple(torch.from_numpy(a).to(DEVICE) for a in arrays)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_widths, num_classes, dropout=0.0):
        super().__init__()
        dims = [input_dim, *hidden_widths, num_classes]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )
        self.dropout_p = dropout

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                if self.dropout_p > 0:
                    x = F.dropout(x, p=self.dropout_p, training=self.training)
        return x


def init_gaussian(model, std):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            nn.init.zeros_(m.bias)


def init_xavier(model):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


def evaluate(model, x, y, criterion):
    model.eval()
    n = len(x)
    total_loss, total_correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, n, 512):
            xx, yy = x[i : i + 512], y[i : i + 512]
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
        "train_loss": [],
        "test_loss": [],
        "train_acc": [],
        "test_acc": [],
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

    def label_with_speed(lab, h, kind):
        spe = h["wall_time_s"] / len(h["train_loss"])
        return f"{lab} {kind} ({spe:.2f}s/ep)"

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for h, lab in zip(histories, labels):
        line, = ax.plot(epochs, h["train_loss"], label=label_with_speed(lab, h, "train"))
        ax.plot(epochs, h["test_loss"], "--", color=line.get_color(),
                label=label_with_speed(lab, h, "test"))
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"{item_name} - loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{item_name}_loss.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for h, lab in zip(histories, labels):
        line, = ax.plot(epochs, h["train_acc"], label=label_with_speed(lab, h, "train"))
        ax.plot(epochs, h["test_acc"], "--", color=line.get_color(),
                label=label_with_speed(lab, h, "test"))
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{item_name} - accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{item_name}_acc.png", dpi=120)
    plt.close(fig)


def grid_search(train_x, train_y, test_x, test_y):
    grid = []
    best = None
    for momentum in GRID_MOMENTUMS:
        for lr in GRID_LRS:
            for std in GRID_STDS:
                set_seed()
                model = MLP(INPUT_DIM, [256], NUM_CLASSES)
                init_gaussian(model, std)
                opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
                h = train_model(model, train_x, train_y, test_x, test_y, opt, GRID_EPOCHS)
                row = {
                    "momentum": momentum,
                    "lr": lr,
                    "init_std": std,
                    "final_test_acc": float(h["test_acc"][-1]),
                    "final_train_acc": float(h["train_acc"][-1]),
                    "final_test_loss": float(h["test_loss"][-1]),
                    "final_train_loss": float(h["train_loss"][-1]),
                }
                grid.append(row)
                print(
                    f"  momentum={momentum} lr={lr} std={std}: "
                    f"test_acc={row['final_test_acc']:.4f} train_acc={row['final_train_acc']:.4f}"
                )
                if best is None or row["final_test_acc"] > best["final_test_acc"]:
                    best = row
    return best, grid


def run_baseline(train_x, train_y, test_x, test_y, best):
    set_seed()
    model = MLP(INPUT_DIM, [256], NUM_CLASSES)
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
            "momentum": GRID_MOMENTUMS,
            "lr": GRID_LRS,
            "init_std": GRID_STDS,
            "epochs_per_grid_run": GRID_EPOCHS,
        },
        "epochs_per_full_run": EPOCHS,
        "batch_size": BATCH,
        "histories": {},
    }

    print("\n=== Item 1 - Baseline grid search ===")
    best, grid = grid_search(train_x, train_y, test_x, test_y)
    print(f"Best config: {best}")
    results["item1_grid"] = grid
    results["item1_best_config"] = best

    print("\n=== Item 1 - Re-train best baseline for full run ===")
    baseline_hist = run_baseline(train_x, train_y, test_x, test_y, best)
    results["item1_baseline_final"] = summarize(baseline_hist)
    results["histories"]["item1_baseline"] = serialize_history(baseline_hist)
    plot_two([baseline_hist], ["SGD baseline"], "item1_baseline")
    print(f"Baseline final: {results['item1_baseline_final']}")

    print("\n=== Item 2 - Adam optimizer ===")
    set_seed()
    model = MLP(INPUT_DIM, [256], NUM_CLASSES)
    init_gaussian(model, best["init_std"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    adam_hist = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
    results["item2_adam_final"] = summarize(adam_hist)
    results["histories"]["item2_adam"] = serialize_history(adam_hist)
    plot_two([baseline_hist, adam_hist], ["SGD+momentum", "Adam (lr=1e-3)"], "item2_adam_vs_sgd")
    print(f"Adam final: {results['item2_adam_final']}")

    print("\n=== Item 3 - Xavier initialization ===")
    set_seed()
    model = MLP(INPUT_DIM, [256], NUM_CLASSES)
    init_xavier(model)
    opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
    xavier_hist = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
    results["item3_xavier_final"] = summarize(xavier_hist)
    results["histories"]["item3_xavier"] = serialize_history(xavier_hist)
    plot_two([baseline_hist, xavier_hist], ["Gaussian init", "Xavier init"], "item3_xavier")
    print(f"Xavier final: {results['item3_xavier_final']}")

    print("\n=== Item 4 - Regularization ===")
    set_seed()
    model = MLP(INPUT_DIM, [256], NUM_CLASSES)
    init_gaussian(model, best["init_std"])
    opt = torch.optim.SGD(
        model.parameters(), lr=best["lr"], momentum=best["momentum"], weight_decay=1e-3
    )
    wd_hist = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)

    set_seed()
    model = MLP(INPUT_DIM, [256], NUM_CLASSES, dropout=0.5)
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
    print(f"Weight decay final: {results['item4_wd_final']}")
    print(f"Dropout final:     {results['item4_dropout_final']}")

    print("\n=== Item 5 - PCA whitening ===")
    pca = PCA(whiten=True, random_state=SEED)
    train_x_pca = pca.fit_transform(train_x_np).astype(np.float32)
    test_x_pca = pca.transform(test_x_np).astype(np.float32)
    train_x_p, test_x_p = to_device(train_x_pca, test_x_pca)
    set_seed()
    model = MLP(train_x_pca.shape[1], [256], NUM_CLASSES)
    init_gaussian(model, best["init_std"])
    opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
    pca_hist = train_model(model, train_x_p, train_y, test_x_p, test_y, opt, EPOCHS)
    results["item5_pca_final"] = summarize(pca_hist)
    results["item5_pca_components"] = int(train_x_pca.shape[1])
    results["histories"]["item5_pca"] = serialize_history(pca_hist)
    plot_two([baseline_hist, pca_hist], ["raw [0,1]", "PCA whitened"], "item5_pca")
    print(f"PCA final: {results['item5_pca_final']}")

    print("\n=== Item 6 - Network width ===")
    width_hists, width_labels = [], []
    for i in (6, 10, 12):
        w = 2 ** i
        print(f"  width=2^{i}={w}")
        set_seed()
        model = MLP(INPUT_DIM, [w], NUM_CLASSES)
        init_gaussian(model, best["init_std"])
        opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
        h = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
        results[f"item6_width_2^{i}_final"] = summarize(h)
        results["histories"][f"item6_width_2^{i}"] = serialize_history(h)
        width_hists.append(h)
        width_labels.append(f"width=2^{i}={w}")
    plot_two(width_hists, width_labels, "item6_width")

    print("\n=== Item 7 - Network depth ===")
    depth_hists, depth_labels = [], []
    for k in (3, 4, 10):
        print(f"  depth={k} (hidden_layers={k - 1}, width=64)")
        hidden = [64] * (k - 1)
        set_seed()
        model = MLP(INPUT_DIM, hidden, NUM_CLASSES)
        init_gaussian(model, best["init_std"])
        opt = torch.optim.SGD(model.parameters(), lr=best["lr"], momentum=best["momentum"])
        h = train_model(model, train_x, train_y, test_x, test_y, opt, EPOCHS)
        results[f"item7_depth_{k}_final"] = summarize(h)
        results["histories"][f"item7_depth_{k}"] = serialize_history(h)
        depth_hists.append(h)
        depth_labels.append(f"depth={k}")
    plot_two(depth_hists, depth_labels, "item7_depth")

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote results to {OUT_DIR / 'results.json'}")
    print(f"Wrote plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
