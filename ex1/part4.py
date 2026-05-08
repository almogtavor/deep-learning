import json
import math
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
OUT_DIR = ROOT / "outputs" / "part4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

SEED = 0
HIDDEN = 100  # the requested hidden state size for all 3 architectures
N_TRAIN = 5000
N_TEST = 1000
EPOCHS = 35
BATCH = 64
LR = 2e-3
GRAD_CLIP = 1.0

SEQ_LENGTHS = (50, 200)


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)


def make_adding_problem(n, T, rng):
    x = np.zeros((n, T, 2), dtype=np.float32)
    x[..., 0] = rng.random((n, T)).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    half = T // 2
    for i in range(n):
        i1 = int(rng.integers(0, half))
        i2 = int(rng.integers(half, T))
        x[i, i1, 1] = 1.0
        x[i, i2, 1] = 1.0
        y[i] = x[i, i1, 0] + x[i, i2, 0]
    return x, y


class RNNModel(nn.Module):
    def __init__(self, input_dim=2, hidden=HIDDEN):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden, batch_first=True, nonlinearity="tanh")
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class GRUModel(nn.Module):
    def __init__(self, input_dim=2, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class S4DLayer(nn.Module):
    """S4D: diagonal SSM. State dim N per channel.

    Continuous-time SSM: x'(t) = A x(t) + B u(t); y(t) = C x(t) + D u(t).
    Diagonal A is parameterized as A = -exp(log_A) so it's stable (negative
    real). Discretized with zero-order hold:
        A_d[n] = exp(A[n] * dt),  B_d[n] = (A_d[n] - 1) / A[n] * B[n]
    The convolution kernel for output channel d at lag l is
        K[d, l] = sum_n C[d, n] * A_d[d, n]^l * B_d[d, n].
    Output: y = causal_conv1d(u, K) + D * u, computed by zero-pad + conv1d.
    """

    def __init__(self, d_model, N, dt_min=0.001, dt_max=0.1):
        super().__init__()
        self.d_model = d_model
        self.N = N
        log_A_init = torch.linspace(-3.0, 0.0, N).unsqueeze(0).expand(d_model, N).clone()
        self.log_A = nn.Parameter(log_A_init)
        # Normalize by sqrt(N) so the kernel K[d,0] = sum_n C*B has O(1) variance.
        scale = N ** -0.5
        self.B = nn.Parameter(torch.randn(d_model, N) * scale)
        self.C = nn.Parameter(torch.randn(d_model, N) * scale)
        self.D = nn.Parameter(torch.zeros(d_model))
        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)

    def kernel(self, T):
        A = -torch.exp(self.log_A)            # (D, N) negative real
        dt = torch.exp(self.log_dt)           # (D,)
        Adt = A * dt.unsqueeze(-1)            # (D, N)
        l = torch.arange(T, device=A.device, dtype=A.dtype)  # (T,)
        # exp(A * dt * l) for all (D, N, T)
        factor = torch.exp(Adt.unsqueeze(-1) * l)  # (D, N, T)
        K = (self.C.unsqueeze(-1) * factor * self.B.unsqueeze(-1)).sum(dim=1)  # (D, T)
        return K

    def forward(self, x):
        T = x.shape[1]
        K = self.kernel(T)                  # (D, T)
        x_t = x.transpose(1, 2)             # (B, D, T)
        x_pad = F.pad(x_t, (T - 1, 0))      # left-pad for causal conv
        K_flipped = K.flip(-1).unsqueeze(1)  # (D, 1, T)
        y = F.conv1d(x_pad, K_flipped, groups=self.d_model)  # (B, D, T)
        y = y + self.D.view(1, -1, 1) * x_t
        return y.transpose(1, 2)


class SSMModel(nn.Module):
    """Diagonal SSM wrapped in a small position-wise MLP block.

    A pure linear SSM cannot compute multiplicative interactions across
    channels (e.g. value * indicator on the adding problem). Standard S4
    blocks therefore wrap the SSM in a nonlinear position-wise layer; here
    we use a 2-layer MLP with GELU before the SSM and a GELU + Linear after,
    with a residual around the SSM. The SSM state size is N = 100.
    """

    def __init__(self, input_dim=2, d_model=64, N=HIDDEN):
        super().__init__()
        self.in1 = nn.Linear(input_dim, d_model)
        self.in2 = nn.Linear(d_model, d_model)
        self.ssm = S4DLayer(d_model, N)
        self.out_proj = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        h = F.gelu(self.in1(x))
        h = self.in2(h)               # multiplicative-capable features
        h = h + self.ssm(h)           # residual SSM
        h = F.gelu(self.out_proj(h))
        return self.fc(h[:, -1, :]).squeeze(-1)


def evaluate(model, x, y):
    model.eval()
    n = len(x)
    total = 0.0
    with torch.no_grad():
        for i in range(0, n, 256):
            pred = model(x[i : i + 256])
            total += ((pred - y[i : i + 256]) ** 2).sum().item()
    return total / n


def gradient_per_timestep(model, x, y):
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    pred = model(x)
    loss = ((pred - y) ** 2).mean()
    loss.backward()
    # ||d loss / d x[t]||_2 across batch and channels, per time step
    return x.grad.norm(dim=(0, 2)).detach().cpu().numpy()


def train_one(model, train_x, train_y, test_x, test_y, epochs=EPOCHS):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n = len(train_x)
    history = {"train_loss": [], "test_loss": [], "epoch_wall_s": []}
    t0 = time.time()
    for _ in range(epochs):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        running = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            x, y = train_x[idx], train_y[idx]
            opt.zero_grad()
            pred = model(x)
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            running += loss.item() * len(x)
        history["train_loss"].append(running / n)
        history["test_loss"].append(evaluate(model, test_x, test_y))
        history["epoch_wall_s"].append(time.time() - ep_t0)
    history["wall_s"] = time.time() - t0
    return history


def main():
    print(f"Device: {DEVICE}")
    set_seed()
    rng = np.random.default_rng(SEED)

    results = {
        "device": str(DEVICE),
        "hidden_state_size": HIDDEN,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "lr": LR,
        "grad_clip": GRAD_CLIP,
    }

    for T in SEQ_LENGTHS:
        print(f"\n=== Adding problem T={T} ===")
        train_x_np, train_y_np = make_adding_problem(N_TRAIN, T, rng)
        test_x_np, test_y_np = make_adding_problem(N_TEST, T, rng)
        train_x = torch.from_numpy(train_x_np).to(DEVICE)
        train_y = torch.from_numpy(train_y_np).to(DEVICE)
        test_x = torch.from_numpy(test_x_np).to(DEVICE)
        test_y = torch.from_numpy(test_y_np).to(DEVICE)
        var_target = float(np.var(test_y_np))
        results[f"T{T}_var_target"] = var_target

        for name, factory in [
            ("RNN", lambda: RNNModel()),
            ("GRU", lambda: GRUModel()),
            ("SSM", lambda: SSMModel()),
        ]:
            print(f"  Training {name} ...")
            set_seed()
            model = factory()
            h = train_one(model, train_x, train_y, test_x, test_y)
            grad_per_t = gradient_per_timestep(model, test_x[:64], test_y[:64])
            results[f"T{T}_{name}"] = {
                "train_loss": [float(v) for v in h["train_loss"]],
                "test_loss": [float(v) for v in h["test_loss"]],
                "epoch_wall_s": [float(v) for v in h["epoch_wall_s"]],
                "wall_s": float(h["wall_s"]),
                "final_test_loss": float(h["test_loss"][-1]),
                "grad_per_t": [float(v) for v in grad_per_t],
                "n_params": int(sum(p.numel() for p in model.parameters())),
            }
            print(
                f"    final test MSE: {h['test_loss'][-1]:.5f}  "
                f"(var(target)={var_target:.4f}, wall={h['wall_s']:.1f}s, "
                f"params={results[f'T{T}_{name}']['n_params']})"
            )

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Loss plots: train + test on log scale, with var(target) as a baseline.
    for T in SEQ_LENGTHS:
        var = results[f"T{T}_var_target"]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for name in ("RNN", "GRU", "SSM"):
            r = results[f"T{T}_{name}"]
            ep = range(1, len(r["train_loss"]) + 1)
            line, = ax.plot(ep, r["train_loss"], label=f"{name} train")
            ax.plot(ep, r["test_loss"], "--", color=line.get_color(), label=f"{name} test")
        ax.axhline(var, color="gray", linestyle=":",
                   label=f"var(target) = {var:.3f}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE")
        ax.set_yscale("log")
        ax.set_title(f"Adding problem T={T} - loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"T{T}_loss.png", dpi=120)
        plt.close(fig)

    # Per-time-step input gradient norms (vanishing-gradient evidence).
    for T in SEQ_LENGTHS:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for name in ("RNN", "GRU", "SSM"):
            r = results[f"T{T}_{name}"]
            ax.plot(range(T), r["grad_per_t"], label=name)
        ax.set_xlabel("input time step t (0 = oldest, T-1 = newest)")
        ax.set_ylabel("||d loss / d x[t]||  (log scale)")
        ax.set_yscale("log")
        ax.set_title(f"Per-time-step input gradient norm after training, T={T}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"T{T}_grad.png", dpi=120)
        plt.close(fig)

    print(f"\nWrote results to {OUT_DIR / 'results.json'}")
    print(f"Wrote plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
