"""Part 3.2: Length extrapolation with a small linear state-space model (SSM).

Data comes from a fixed random *stable* teacher SSM

    s_{t+1} = A* s_t + B x_t ,   y_t = C* s_t ,

with x_t ~ N(0, 1) i.i.d., A* in R^{d*,d*} with ||A*||_F <= 1 (guarantees stability),
B in R^{d*,1}, C* in R^{1,d*}. Note y_t depends on s_t (before the x_t update), so y_1 = 0.

We train a *student* linear SSM (state dim d_student > d* and > H) to predict y_t from
x_1..x_t for all t in [H] using MSE. We then evaluate on longer sequences H' > H and report
the test MSE on the extrapolated positions y_{H+1..H'} -- the length-extrapolation phenomenon.

The student is a plain linear recurrence with learnable A, B, C (A parametrized to stay stable
via a spectral-radius contraction), matching the teacher's functional form but with a larger
state, so any extrapolation gap is about *generalization to longer horizons*, not capacity.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

D_TEACHER = 4            # d*
D_STUDENT = 16          # > d* and > H
H_TRAIN = 12            # train length
H_EVAL = 64             # longest eval length (H' up to here)
EVAL_LENGTHS = [12, 16, 24, 32, 48, 64]
STEPS = 3000
BATCH = 128
LR = 3e-3
SEED = 0
OUT = Path(__file__).parent / "outputs"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_teacher(device, seed=SEED):
    """Random stable teacher. We scale A* so ||A*||_F <= 1 (<= 1 => spectral radius < 1)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(D_TEACHER, D_TEACHER, generator=g)
    fro = A.norm(p="fro")
    A = A / fro * 0.95            # ||A||_F = 0.95 <= 1  -> stable
    B = torch.randn(D_TEACHER, 1, generator=g)
    C = torch.randn(1, D_TEACHER, generator=g)
    return A.to(device), B.to(device), C.to(device)


@torch.no_grad()
def teacher_rollout(A, B, C, x):
    """x: (batch, H). Return y: (batch, H) with y_t = C s_t, s_{t+1} = A s_t + B x_t, s_1 = 0."""
    b, H = x.shape
    s = torch.zeros(b, D_TEACHER, device=x.device)
    ys = []
    for t in range(H):
        ys.append((s @ C.t()).squeeze(-1))              # y_t = C s_t
        s = s @ A.t() + x[:, t:t + 1] @ B.t()           # s_{t+1} = A s_t + B x_t
    return torch.stack(ys, dim=1)                        # (b, H)


def sample_batch(A, B, C, batch, H, device, gen):
    x = torch.randn(batch, H, device=device, generator=gen)
    y = teacher_rollout(A, B, C, x)
    return x, y


class StudentSSM(nn.Module):
    """Linear SSM with a larger state. A kept stable by scaling its Frobenius norm below 1."""

    def __init__(self, d=D_STUDENT):
        super().__init__()
        self.d = d
        self.A_raw = nn.Parameter(torch.randn(d, d) * 0.1)
        self.B = nn.Parameter(torch.randn(d, 1) * 0.1)
        self.C = nn.Parameter(torch.randn(1, d) * 0.1)

    def stable_A(self):
        fro = self.A_raw.norm(p="fro")
        scale = torch.clamp(0.99 / (fro + 1e-6), max=1.0)  # contract only if fro > 0.99
        return self.A_raw * scale

    def forward(self, x):
        b, H = x.shape
        A = self.stable_A()
        s = torch.zeros(b, self.d, device=x.device)
        ys = []
        for t in range(H):
            ys.append((s @ self.C.t()).squeeze(-1))
            s = s @ A.t() + x[:, t:t + 1] @ self.B.t()
        return torch.stack(ys, dim=1)


def train():
    torch.manual_seed(SEED)
    device = get_device()
    print(f"device: {device}")
    gen = torch.Generator(device=device).manual_seed(SEED)
    A, B, C = make_teacher(device)
    print(f"teacher ||A*||_F = {A.norm(p='fro'):.3f}, spectral radius = "
          f"{np.max(np.abs(np.linalg.eigvals(A.cpu().numpy()))):.3f}")

    model = StudentSSM().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    loss_fn = nn.MSELoss()

    curve = []
    model.train()
    for step in range(1, STEPS + 1):
        x, y = sample_batch(A, B, C, BATCH, H_TRAIN, device, gen)
        pred = model(x)
        loss = loss_fn(pred, y)          # all t in [H_TRAIN]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == 1:
            curve.append((step, float(loss.item())))
            print(f"step {step:4d}/{STEPS}  train MSE {loss.item():.6f}")
    return model, (A, B, C), device, gen, curve


@torch.no_grad()
def evaluate(model, teacher, device, gen):
    A, B, C = teacher
    model.eval()
    n_eval = 2000
    per_len = []
    # Per-position MSE on the longest sequence, to see error growth past H_TRAIN.
    x, y = sample_batch(A, B, C, n_eval, H_EVAL, device, gen)
    pred = model(x)
    per_pos = ((pred - y) ** 2).mean(0).cpu().numpy()  # (H_EVAL,)

    for H in EVAL_LENGTHS:
        # MSE over the "new" positions relative to training: y_{H_TRAIN+1..H} when H > H_TRAIN,
        # else over all positions of the shorter sequence.
        xh, yh = sample_batch(A, B, C, n_eval, H, device, gen)
        ph = model(xh)
        if H > H_TRAIN:
            mse_new = float(((ph[:, H_TRAIN:] - yh[:, H_TRAIN:]) ** 2).mean().item())
        else:
            mse_new = float(((ph - yh) ** 2).mean().item())
        mse_all = float(((ph - yh) ** 2).mean().item())
        per_len.append({"H": H, "mse_all": mse_all, "mse_extrapolated": mse_new})
        tag = "(train len)" if H == H_TRAIN else ("(extrapolation)" if H > H_TRAIN else "")
        print(f"H={H:3d}  MSE(all) {mse_all:.6f}   MSE(new positions) {mse_new:.6f}  {tag}")
    return per_len, per_pos


def plot(per_len, per_pos, curve):
    OUT.mkdir(exist_ok=True)
    # 1) per-position error on the long sequence
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(np.arange(1, len(per_pos) + 1), per_pos, "-")
    ax.axvline(H_TRAIN, color="k", ls=":", alpha=0.5)
    ax.text(H_TRAIN, ax.get_ylim()[1], " train length H", va="top", fontsize=8, alpha=0.6)
    ax.set_xlabel("position t")
    ax.set_ylabel("MSE at position t")
    ax.set_yscale("log")
    ax.set_title("Per-position error: length extrapolation")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ssm_per_position.png", dpi=150)

    # 2) MSE vs eval length
    Hs = [r["H"] for r in per_len]
    mse_all = [r["mse_all"] for r in per_len]
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(Hs, mse_all, "o-")
    ax2.axvline(H_TRAIN, color="k", ls=":", alpha=0.5)
    ax2.text(H_TRAIN, ax2.get_ylim()[1], " train length H", va="top", fontsize=8, alpha=0.6)
    ax2.set_xlabel("evaluation length H'")
    ax2.set_ylabel("test MSE (all positions)")
    ax2.set_yscale("log")
    ax2.set_title("Test MSE vs sequence length")
    ax2.grid(True, which="both", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT / "ssm_mse_vs_length.png", dpi=150)

    if curve:
        fig3, ax3 = plt.subplots(figsize=(7, 4))
        steps, losses = zip(*curve)
        ax3.plot(steps, losses)
        ax3.set_xlabel("training step")
        ax3.set_ylabel("train MSE")
        ax3.set_yscale("log")
        ax3.set_title("Training loss")
        ax3.grid(True, which="both", alpha=0.3)
        fig3.tight_layout()
        fig3.savefig(OUT / "ssm_training_loss.png", dpi=150)
    print(f"saved plots to {OUT}")


def main():
    model, teacher, device, gen, curve = train()
    per_len, per_pos = evaluate(model, teacher, device, gen)
    plot(per_len, per_pos, curve)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "ssm_results.json", "w") as f:
        json.dump({"config": {"d_teacher": D_TEACHER, "d_student": D_STUDENT,
                              "H_train": H_TRAIN, "H_eval": H_EVAL, "steps": STEPS},
                   "eval": per_len,
                   "per_position_mse": per_pos.tolist()}, f, indent=2)
    print(f"saved results to {OUT / 'ssm_results.json'}")


if __name__ == "__main__":
    main()
