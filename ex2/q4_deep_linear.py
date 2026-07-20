"""Question 4 - Optimization landscape of deep linear networks.

We train a depth-N *linear* neural network (a product of weight matrices, no
biases and no nonlinearities) on a scalar-regression dataset by minimizing the
l2 (squared-error) loss with full-batch gradient descent, a small learning rate
and a small initialization. Throughout the run we record three things:

  1. the objective value (the l2 loss),
  2. the magnitude (l2 norm) of the loss gradient w.r.t. all weights,
  3. the maximal and minimal eigenvalues of the loss Hessian w.r.t. all weights.

The experiment is repeated for depths N = 2, 3, 4 with the *same* learning rate
and initialization so the effect of depth is isolated.

Dataset: scikit-learn's bundled `diabetes` regression set (442 samples, 10
features, a single scalar target). Features and target are standardized.

Network: dims = [d, h, ..., h, 1] with N weight matrices, where the hidden width
h is no smaller than min(input_dim, output_dim) = min(10, 1) = 1 as required by
the question (we use h = 10). The end-to-end map W_N ... W_1 is just a row
vector, but keeping the matrices separate is what makes the loss non-convex and
gives the interesting Hessian / saddle structure that the question asks about.

All math is done on CPU in float64 so the eigenvalues are accurate.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_diabetes
from torch.func import grad as func_grad
from torch.func import hessian as func_hessian

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs" / "q4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
DTYPE = torch.float64

SEED = 0
HIDDEN_WIDTH = 10          # >= min(input_dim, output_dim) = 1, as required
DEPTHS = [2, 3, 4]

LR = 0.02                  # small learning rate, shared across depths
INIT_STD = 0.02            # small initialization, shared across depths
MAX_ITERS = 70000          # full-batch GD steps
GRAD_TOL = 1e-7            # stop early once the gradient is essentially zero


def sample_hessian_here(it: int) -> bool:
    """Dense Hessian sampling early (the saddle escape) and sparser later."""
    if it < 2000:
        return it % 20 == 0
    return it % 250 == 0


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    """Standardized diabetes regression set as float64 tensors."""
    raw = load_diabetes()
    x = raw.data.astype(np.float64)
    y = raw.target.astype(np.float64).reshape(-1, 1)
    x = (x - x.mean(0)) / x.std(0)
    y = (y - y.mean()) / y.std()
    return (
        torch.tensor(x, dtype=DTYPE, device=DEVICE),
        torch.tensor(y, dtype=DTYPE, device=DEVICE),
    )


def layer_dims(depth: int, input_dim: int, hidden: int, output_dim: int):
    """[d, h, ..., h, out] with `depth` weight matrices in between."""
    return [input_dim, *([hidden] * (depth - 1)), output_dim]


def matrix_shapes(dims):
    """Shape (out, in) of each weight matrix so that h_i = h_{i-1} @ W_i^T."""
    return [(dims[i + 1], dims[i]) for i in range(len(dims) - 1)]


def unflatten(theta, shapes):
    """Split the flat parameter vector into the list of weight matrices."""
    mats, off = [], 0
    for r, c in shapes:
        n = r * c
        mats.append(theta[off : off + n].reshape(r, c))
        off += n
    return mats


def end_to_end_weight(mats):
    """Collapse the product W_N @ ... @ W_1 into the (out x in) effective map."""
    w = mats[0]
    for m in mats[1:]:
        w = m @ w
    return w


def make_loss_fn(x, y, shapes):
    """Return loss_of_theta(theta) = 0.5 * mean((X w^T - y)^2), w the product."""

    def loss_of_theta(theta):
        w = end_to_end_weight(unflatten(theta, shapes))
        pred = x @ w.t()
        return 0.5 * torch.mean((pred - y) ** 2)

    return loss_of_theta


def init_theta(shapes, std, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    parts = [
        torch.randn(r * c, generator=g, dtype=DTYPE, device=DEVICE) * std
        for r, c in shapes
    ]
    return torch.cat(parts)


def ols_loss(x, y):
    """Loss of the optimal linear predictor (reference floor)."""
    w, *_ = torch.linalg.lstsq(x, y)
    pred = x @ w
    return float(0.5 * torch.mean((pred - y) ** 2))


def train_depth(depth, x, y):
    dims = layer_dims(depth, x.shape[1], HIDDEN_WIDTH, 1)
    shapes = matrix_shapes(dims)
    n_params = sum(r * c for r, c in shapes)
    loss_fn = make_loss_fn(x, y, shapes)
    grad_fn = func_grad(loss_fn)
    hess_fn = func_hessian(loss_fn)

    theta = init_theta(shapes, INIT_STD, SEED)

    hist = {
        "iter": [],
        "loss": [],
        "grad_norm": [],
        "hess_iter": [],
        "lambda_max": [],
        "lambda_min": [],
        "n_params": int(n_params),
        "dims": dims,
    }

    for it in range(MAX_ITERS + 1):
        loss = float(loss_fn(theta))
        g = grad_fn(theta)
        gnorm = float(torch.linalg.vector_norm(g))

        hist["iter"].append(it)
        hist["loss"].append(loss)
        hist["grad_norm"].append(gnorm)

        if sample_hessian_here(it) or it == MAX_ITERS:
            h = hess_fn(theta)
            evals = torch.linalg.eigvalsh(h)
            hist["hess_iter"].append(it)
            hist["lambda_max"].append(float(evals[-1]))
            hist["lambda_min"].append(float(evals[0]))

        if gnorm < GRAD_TOL:
            # converged - take a final Hessian sample if we did not just take one
            if hist["hess_iter"][-1] != it:
                h = hess_fn(theta)
                evals = torch.linalg.eigvalsh(h)
                hist["hess_iter"].append(it)
                hist["lambda_max"].append(float(evals[-1]))
                hist["lambda_min"].append(float(evals[0]))
            break

        theta = theta - LR * g

    hist["final_iter"] = hist["iter"][-1]
    hist["final_loss"] = hist["loss"][-1]
    hist["final_grad_norm"] = hist["grad_norm"][-1]
    return hist


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
COLORS = {2: "tab:blue", 3: "tab:orange", 4: "tab:green"}


def lx(iters):
    """Clamp iteration 0 to 1 so it is visible on a log x-axis."""
    return np.maximum(np.asarray(iters), 1)


def plot_per_depth(depth, hist, ols):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    c = COLORS[depth]

    axes[0].loglog(lx(hist["iter"]), hist["loss"], color=c)
    axes[0].axhline(ols, ls="--", color="gray", lw=1, label=f"OLS optimum = {ols:.3f}")
    axes[0].set_title(f"N={depth}: objective (l2 loss)")
    axes[0].set_ylabel("loss")
    axes[0].legend(fontsize=8)

    axes[1].loglog(lx(hist["iter"]), hist["grad_norm"], color=c)
    axes[1].set_title(f"N={depth}: gradient magnitude")
    axes[1].set_ylabel(r"$\|\nabla L\|_2$")

    axes[2].plot(lx(hist["hess_iter"]), hist["lambda_max"], color=c, label=r"$\lambda_{max}$")
    axes[2].plot(lx(hist["hess_iter"]), hist["lambda_min"], color=c, ls="--", label=r"$\lambda_{min}$")
    axes[2].axhline(0, color="gray", lw=0.8)
    axes[2].set_xscale("log")
    axes[2].set_title(f"N={depth}: Hessian eigenvalues")
    axes[2].set_ylabel("eigenvalue")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.set_xlabel("GD iteration")
        ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / f"depth_{depth}.png", dpi=120)
    plt.close(fig)


def plot_comparison(histories, ols):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for depth, h in histories.items():
        c = COLORS[depth]
        axes[0, 0].loglog(lx(h["iter"]), h["loss"], color=c, label=f"N={depth}")
        axes[0, 1].loglog(lx(h["iter"]), h["grad_norm"], color=c, label=f"N={depth}")
        axes[1, 0].plot(lx(h["hess_iter"]), h["lambda_max"], color=c, label=f"N={depth}")
        axes[1, 1].plot(lx(h["hess_iter"]), h["lambda_min"], color=c, label=f"N={depth}")

    axes[0, 0].axhline(ols, ls="--", color="gray", lw=1, label="OLS optimum")
    axes[0, 0].set_title("objective (l2 loss)")
    axes[0, 0].set_ylabel("loss")

    axes[0, 1].set_title("gradient magnitude")
    axes[0, 1].set_ylabel(r"$\|\nabla L\|_2$")

    axes[1, 0].set_title(r"max Hessian eigenvalue $\lambda_{max}$ (sharpness)")
    axes[1, 0].set_ylabel(r"$\lambda_{max}$")
    axes[1, 0].set_xscale("log")

    axes[1, 1].set_title(r"min Hessian eigenvalue $\lambda_{min}$")
    axes[1, 1].set_ylabel(r"$\lambda_{min}$")
    axes[1, 1].set_xscale("log")
    axes[1, 1].axhline(0, color="gray", lw=0.8)

    for ax in axes.ravel():
        ax.set_xlabel("GD iteration")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Deep linear networks: effect of depth N on the optimization landscape")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "comparison.png", dpi=120)
    plt.close(fig)


def main():
    set_seed()
    x, y = load_data()
    ols = ols_loss(x, y)
    print(f"Dataset: diabetes, X={tuple(x.shape)}, y={tuple(y.shape)}")
    print(f"OLS optimum loss = {ols:.6f}\n")

    histories = {}
    summary = {
        "config": {
            "hidden_width": HIDDEN_WIDTH,
            "lr": LR,
            "init_std": INIT_STD,
            "max_iters": MAX_ITERS,
            "grad_tol": GRAD_TOL,
            "ols_loss": ols,
        },
        "depths": {},
    }

    for depth in DEPTHS:
        print(f"=== Depth N={depth} ===")
        hist = train_depth(depth, x, y)
        histories[depth] = hist
        plot_per_depth(depth, hist, ols)
        summary["depths"][str(depth)] = {
            "n_params": hist["n_params"],
            "dims": hist["dims"],
            "final_iter": hist["final_iter"],
            "final_loss": hist["final_loss"],
            "final_grad_norm": hist["final_grad_norm"],
            "final_lambda_max": hist["lambda_max"][-1],
            "final_lambda_min": hist["lambda_min"][-1],
            "init_lambda_max": hist["lambda_max"][0],
            "init_lambda_min": hist["lambda_min"][0],
            "series": {
                # per-iteration loss/grad downsampled to keep the file small;
                # the Hessian spectrum is already sparsely sampled.
                "iter": hist["iter"][::50],
                "loss": hist["loss"][::50],
                "grad_norm": hist["grad_norm"][::50],
                "hess_iter": hist["hess_iter"],
                "lambda_max": hist["lambda_max"],
                "lambda_min": hist["lambda_min"],
            },
        }
        print(
            f"  params={hist['n_params']}  stopped@{hist['final_iter']}  "
            f"loss={hist['final_loss']:.6f}  grad={hist['final_grad_norm']:.2e}\n"
            f"  lambda_max: {hist['lambda_max'][0]:.4f} -> {hist['lambda_max'][-1]:.4f}   "
            f"lambda_min: {hist['lambda_min'][0]:.4f} -> {hist['lambda_min'][-1]:.4f}\n"
        )

    plot_comparison(histories, ols)

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote plots and results.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
