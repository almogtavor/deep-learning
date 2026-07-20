"""Part 3.1: In-context learning of linear regression with a small causal transformer.

For each example we sample a fresh weight vector w* in R^d, build m demonstrations
(u_i, v_i) with u_i ~ N(0, I_d) and v_i = <w*, u_i> (+ optional noise), append a query
u_{m+1}, and train the model to predict v_{m+1} = <w*, u_{m+1}> with an MSE objective.

The model sees a single sequence of continuous vectors (no tokenization). Each demo pair
(u_i, v_i) is one token; the query u_{m+1} is the final token (with a placeholder value 0).
Because w* changes every example, the only way to reduce loss on the query is to infer w*
in-context from the demonstrations -- i.e. to perform linear regression on the fly.

We measure test MSE on the query as a function of the number of demonstrations m and compare
against the ordinary-least-squares (OLS) baseline computed from the same demonstrations.
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

D = 5                    # dimension of w* and u_i
M_TRAIN_MAX = 20         # during training m is sampled uniformly from 1..M_TRAIN_MAX
M_EVAL = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40]  # test values of m (incl. > M_TRAIN_MAX)
NOISE_STD = 0.0          # optional observation noise on v_i
D_MODEL = 64
N_HEAD = 4
N_LAYER = 3
STEPS = 4000
BATCH = 64
LR = 3e-4
SEED = 0
OUT = Path(__file__).parent / "outputs"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_batch(batch, m, device, generator):
    """Return (tokens, target).

    tokens: (batch, m+1, D+1). Each demo token is [u_i (D dims), v_i (1 dim)].
            The query token is [u_{m+1}, 0].
    target: (batch,) the true v_{m+1} = <w*, u_{m+1}>.
    """
    w = torch.randn(batch, D, device=device, generator=generator)          # (B, D)
    u = torch.randn(batch, m + 1, D, device=device, generator=generator)   # (B, m+1, D)
    v = (u * w.unsqueeze(1)).sum(-1)                                        # (B, m+1)
    if NOISE_STD > 0:
        noise = torch.randn(batch, m + 1, device=device, generator=generator) * NOISE_STD
        v = v + noise

    target = v[:, -1].clone()                                              # true query value

    value_channel = v.clone()
    value_channel[:, -1] = 0.0                                             # mask query answer
    tokens = torch.cat([u, value_channel.unsqueeze(-1)], dim=-1)          # (B, m+1, D+1)
    return tokens, target


class ICLTransformer(nn.Module):
    """Small causal (decoder-only) transformer with a learned readout on the last token."""

    def __init__(self, d_in=D + 1, d_model=D_MODEL, n_head=N_HEAD, n_layer=N_LAYER, max_len=64):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=4 * d_model,
            dropout=0.0, batch_first=True, activation="gelu", norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, 1)

    def forward(self, tokens):
        b, t, _ = tokens.shape
        x = self.embed(tokens) + self.pos[:, :t]
        mask = torch.triu(torch.ones(t, t, device=tokens.device, dtype=torch.bool), diagonal=1)
        x = self.blocks(x, mask=mask)
        x = self.norm(x)
        return self.readout(x[:, -1, :]).squeeze(-1)  # predict from the query token


def ols_baseline(tokens, target):
    """Least-squares fit on the demonstrations, evaluated on the query. Returns MSE."""
    u = tokens[..., :D].cpu().numpy()
    v = tokens[..., D].cpu().numpy()
    demo_u, demo_v = u[:, :-1, :], v[:, :-1]     # (B, m, D), (B, m)
    query_u = u[:, -1, :]                          # (B, D)
    tgt = target.cpu().numpy()
    preds = np.empty(len(tgt))
    for i in range(len(tgt)):
        # min ||demo_u w - demo_v||^2 ; underdetermined when m < D -> min-norm solution
        w_hat, *_ = np.linalg.lstsq(demo_u[i], demo_v[i], rcond=None)
        preds[i] = query_u[i] @ w_hat
    return float(np.mean((preds - tgt) ** 2))


def train():
    torch.manual_seed(SEED)
    device = get_device()
    print(f"device: {device}")
    gen = torch.Generator(device=device).manual_seed(SEED)

    model = ICLTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    loss_fn = nn.MSELoss()

    model.train()
    curve = []
    for step in range(1, STEPS + 1):
        m = int(torch.randint(1, M_TRAIN_MAX + 1, (1,), generator=gen, device=device).item())
        tokens, target = sample_batch(BATCH, m, device, gen)
        pred = model(tokens)
        loss = loss_fn(pred, target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == 1:
            curve.append((step, float(loss.item())))
            print(f"step {step:4d}/{STEPS}  m={m:2d}  train MSE {loss.item():.4f}")

    return model, device, gen, curve


@torch.no_grad()
def evaluate(model, device, gen):
    model.eval()
    n_eval = 2000
    rows = []
    for m in M_EVAL:
        tokens, target = sample_batch(n_eval, m, device, gen)
        pred = model(tokens)
        model_mse = float(nn.functional.mse_loss(pred, target).item())
        ols_mse = ols_baseline(tokens, target)
        var = float(target.var(unbiased=False).item())  # trivial predict-zero baseline ~ Var(v)
        rows.append({"m": m, "model_mse": model_mse, "ols_mse": ols_mse, "target_var": var})
        print(f"m={m:2d}  model MSE {model_mse:.4f}   OLS MSE {ols_mse:.4f}   Var {var:.3f}")
    return rows


def plot(rows, curve):
    OUT.mkdir(exist_ok=True)
    ms = [r["m"] for r in rows]
    model_mse = [r["model_mse"] for r in rows]
    ols_mse = [r["ols_mse"] for r in rows]
    var = [r["target_var"] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ms, model_mse, "o-", label="Transformer (in-context)")
    ax.plot(ms, ols_mse, "s--", label="OLS on demonstrations")
    ax.plot(ms, var, ":", color="gray", label="predict-zero (Var v)")
    ax.axvline(M_TRAIN_MAX, color="k", alpha=0.3, ls=":")
    ax.text(M_TRAIN_MAX, ax.get_ylim()[1], " train m max", va="top", fontsize=8, alpha=0.6)
    ax.set_xlabel("number of demonstrations m")
    ax.set_ylabel("test MSE on query")
    ax.set_yscale("log")
    ax.set_title(f"In-context linear regression (d={D})")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "icl_mse_vs_m.png", dpi=150)

    if curve:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        steps, losses = zip(*curve)
        ax2.plot(steps, losses)
        ax2.set_xlabel("training step")
        ax2.set_ylabel("train MSE")
        ax2.set_yscale("log")
        ax2.set_title("Training loss")
        ax2.grid(True, which="both", alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(OUT / "icl_training_loss.png", dpi=150)
    print(f"saved plots to {OUT}")


def main():
    model, device, gen, curve = train()
    rows = evaluate(model, device, gen)
    plot(rows, curve)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "icl_results.json", "w") as f:
        json.dump({"config": {"D": D, "M_TRAIN_MAX": M_TRAIN_MAX, "d_model": D_MODEL,
                              "n_head": N_HEAD, "n_layer": N_LAYER, "steps": STEPS,
                              "noise_std": NOISE_STD}, "eval": rows}, f, indent=2)
    print(f"saved results to {OUT / 'icl_results.json'}")


if __name__ == "__main__":
    main()
