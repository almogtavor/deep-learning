# Assignment 2

## Question 4 - Optimization landscape of a deep linear network (7 pts)

Run:

```bash
# reuse the ex1 virtualenv, or create a new one from requirements.txt
../ex1/.venv/bin/python q4_deep_linear.py
```

Plots (`depth_{2,3,4}.png`, `comparison.png`) and `results.json` are written to
`outputs/q4/`.

### Setup

- **Dataset.** scikit-learn's bundled `diabetes` regression set: 442 samples, 10
  features, a single scalar target. Features and target are standardized
  (zero mean, unit variance), which also removes the need for a bias term.
- **Model.** A depth-`N` *linear* network: a plain product of weight matrices
  `W_N W_{N-1} ... W_1` with **no biases and no nonlinearities**. The layer
  dimensions are `[10, h, ..., h, 1]` with hidden width `h = 10`, which satisfies
  the requirement that hidden widths be no smaller than
  `min(input_dim, output_dim) = min(10, 1) = 1`, so there is no rank bottleneck.
  The end-to-end map is a single row vector `w = W_N ... W_1`, but keeping the
  factors separate is exactly what turns an otherwise trivial convex problem into
  the non-convex landscape the question is about.
- **Objective.** `L = (1/2) * mean( (X w^T - y)^2 )`, the l2 (squared-error) loss.
- **Optimizer.** Full-batch gradient descent, `theta <- theta - lr * grad`, with
  a small learning rate `lr = 0.02` and a small Gaussian initialization
  `std = 0.02`, identical across depths so depth is the only variable.
- **Measurements.** Every iteration we record the loss and the gradient norm
  `||grad L||_2`. Periodically (dense early, sparse late) we form the full Hessian
  of `L` w.r.t. all weights and take its largest and smallest eigenvalues. All
  computation is on CPU in float64 for accurate eigenvalues; gradients and
  Hessians come from `torch.func.grad` / `torch.func.hessian`.

The parameter counts are 110 (`N=2`), 210 (`N=3`), 310 (`N=4`), so the full
Hessian (up to 310x310) is cheap to diagonalize exactly.

### Results

`comparison.png` overlays the three depths; `depth_N.png` shows one depth at a
time. Key numbers from `results.json`:

| N | params | plateau escape (approx.) | converged at | final loss | init lambda_max | init lambda_min | final lambda_max | final lambda_min |
|---|--------|--------------------------|--------------|-----------|-----------------|-----------------|------------------|------------------|
| 2 | 110    | ~10^2 iters              | ~58.5k       | 0.2411    | 1.21            | -1.20           | 3.83             | ~0               |
| 3 | 210    | ~10^3 iters              | ~57.0k       | 0.2411    | 0.16            | -0.17           | 4.06             | ~0               |
| 4 | 310    | ~5x10^3 iters            | ~60.3k       | 0.2411    | 0.02            | -0.02           | 4.42             | ~0               |

All three depths reach the same final loss `0.241126`, which is exactly the
ordinary-least-squares optimum. This makes sense: a linear network can only
realize a linear predictor, and because the hidden widths are wide enough to
avoid any rank bottleneck, its global minimum coincides with unconstrained linear
regression. Depth changes *how* GD gets there, not *where* it ends up.

### Explanation

**1. Objective value.** The loss decreases monotonically but in two regimes: a
long flat plateau near the initial value (~0.5), followed by a rapid drop to the
OLS floor. The plateau is GD sitting near the **saddle point at the origin**
(all weights ~0), which is a critical point of the product loss for every `N>=2`.
The plateau **lengthens steeply with depth** (~10^2, 10^3, 5x10^3 iterations for
`N=2,3,4`). This is the *implicit-acceleration-by-depth / slow-saddle* phenomenon
of deep linear networks: near the origin the gradient w.r.t. each factor must
pass through all the other (tiny) factors, so progress is throttled more the
deeper the network.

**2. Gradient magnitude.** Non-monotone. It stays small on the plateau (a
**vanishing-gradient** effect: the gradient is a product of small matrices), then
**spikes** exactly when the network escapes the saddle and the loss falls, then
decays smoothly toward zero (~1e-7) as GD settles into the global-minimum
manifold. The plateau gradient is dramatically smaller for deeper nets
(`N=4` sits around 6e-4 versus ~0.1 for `N=2`), which is the quantitative reason
the deeper plateaus last longer.

**3. Hessian eigenvalues.**
- *Near initialization.* Both `lambda_max` and `lambda_min` shrink sharply with
  depth: `+-1.2` at `N=2`, `+-0.17` at `N=3`, `+-0.02` at `N=4`. The reason is
  structural: at the exact origin every second derivative of the product
  vanishes for `N>=3` (each one still carries leftover weight factors), so the
  Hessian goes to zero with the initialization scale, and faster for larger `N`.
  For `N=2` the cross term `d^2L/dW_1 dW_2` is a constant (proportional to
  `X^T y`), so the origin Hessian is an `O(1)` indefinite block with symmetric
  eigenvalues `+-1.2`. In every case `lambda_min < 0`: the origin is a **strict
  saddle**, and that negative curvature is the escape direction GD follows.
- *During the escape.* `lambda_min` dips (more) negative while `lambda_max`
  jumps up by an order of magnitude. This is **progressive sharpening**: the
  landscape near the solution is far more curved than near the origin.
- *At the minimum.* `lambda_min` returns to **exactly 0**, not to a positive
  value. The global minimizer is **not isolated** - the over-parameterized loss
  has a continuous manifold of minima (rescale `W_i -> c W_i`, `W_{i+1} -> W_{i+1}/c`,
  and more, all leaving the product fixed). The Hessian at the minimum is
  therefore positive **semi**-definite and singular, with many exact zero
  eigenvalues along the flat directions of that manifold. Meanwhile `lambda_max`
  stays large and **grows with depth** (3.83 -> 4.06 -> 4.42). So the reachable
  minimum is a flat valley with steep walls: highly **ill-conditioned**, and more
  so the deeper the network.

**Putting it together.** Even though the represented function class is just linear
regression (a convex problem in `w`), over-parameterizing it by depth makes the
*landscape in the weights* non-convex: a flat saddle at the origin, an
indefinite Hessian along the way, and a degenerate (rank-deficient) global-minimum
manifold. Depth amplifies all three effects - flatter/longer saddle plateau,
smaller plateau gradients, larger final sharpness, more zero modes - while never
changing the optimum that GD eventually reaches. Because `lr * lambda_max ~ 0.02 * 4.4 ~ 0.09 << 2`
throughout, GD stays in the stable (gradient-flow-like) regime, so these curves
reflect the geometry of the landscape rather than any step-size instability.
