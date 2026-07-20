# Assignment 4 - Part 3: Sequence Models

Two experiments demonstrating phenomena observed in sequence models:

1. **In-context learning** - a small causal transformer learns linear regression from the prompt.
2. **Length extrapolation** - a small linear SSM trained on short sequences generalizes to longer ones.

## How to run

```bash
# reuse the ex1 virtualenv, or create a fresh one from requirements.txt
../ex1/.venv/bin/python q1_icl_regression.py
../ex1/.venv/bin/python q2_ssm_extrapolation.py
```

Both scripts auto-detect CUDA -> MPS -> CPU, need no downloaded data (everything is synthetic),
and write plots plus a machine-readable `*_results.json` to `outputs/`. Each run takes ~1-3 minutes
on an Apple M-series GPU (MPS).

---

## 3.1 In-context linear regression (`q1_icl_regression.py`)

### Setup

- **Data.** For each example we sample a fresh weight vector `w* ~ N(0, I_d)` with `d = 5`. We draw
  `m` demonstrations `(u_i, v_i)` with `u_i ~ N(0, I_d)` and `v_i = <w*, u_i>` (noiseless by default,
  `NOISE_STD` configurable), then append a query `u_{m+1}` and ask the model to predict
  `v_{m+1} = <w*, u_{m+1}>`. Because `w*` is resampled every example, the loss can only be reduced by
  **inferring `w*` from the demonstrations in-context** - the model has to do regression on the fly.
- **Input format.** A single sequence of continuous vectors, no tokenization. Each demo pair is one
  token `[u_i (d dims), v_i (1 dim)]` of width `d+1`; the query is the final token `[u_{m+1}, 0]` with
  its answer masked to 0. The model reads out its prediction from the query token.
- **Model.** Decoder-only (causal) transformer: `d_model = 64`, 4 heads, 3 layers, GELU, pre-norm, a
  learned positional embedding, and a linear readout on the last token. A causal mask enforces that the
  query attends only to the demonstrations before it.
- **Training.** MSE objective, AdamW (`lr = 3e-4`, cosine decay), 4000 steps, batch 64. `m` is sampled
  uniformly from `1..20` each step so the model must handle a range of prompt lengths.

### Baseline

For each query we also compute the **ordinary least-squares (OLS)** predictor fit on that example's
demonstrations (`numpy.linalg.lstsq`, which returns the min-norm solution when `m < d`) and evaluate it
on the query. This is the optimal thing a classical learner can do given only the demonstrations, so it
tells us how close the transformer gets to explicit regression. We also plot the trivial
"predict-zero" MSE, which equals `Var(v) ~ 5`.

### Results

`outputs/icl_mse_vs_m.png` - test MSE vs number of demonstrations `m`:

| m  | Transformer MSE | OLS MSE | Var(v) |
|----|-----------------|---------|--------|
| 1  | 4.61            | 4.10    | 5.00   |
| 2  | 4.03            | 3.08    | 5.36   |
| 3  | 2.92            | 2.01    | 4.87   |
| 5  | 1.83            | 0.00    | 5.11   |
| 8  | 0.70            | 0.00    | 5.12   |
| 12 | 0.31            | 0.00    | 4.99   |
| 16 | 0.17            | 0.00    | 4.89   |
| 20 | 0.12            | 0.00    | 5.37   |
| 25 | 0.20            | 0.00    | 4.91   |
| 40 | 0.29            | 0.00    | 4.87   |

**More demonstrations -> better generalization.** The transformer's query MSE drops by more than an
order of magnitude as `m` grows (4.6 -> 0.12), which is the in-context-learning phenomenon: the model
uses the prompt to solve a fresh regression problem it was never trained on.

Because the task is noiseless and `d = 5`, OLS becomes exact (MSE `~0`) as soon as `m >= d`. The
transformer approaches but does not reach this - it implements an approximate, amortized regressor. It
is also trained only up to `m = 20`, so beyond that the MSE ticks back up slightly (0.12 at `m = 20`
-> 0.29 at `m = 40`): mild degradation once the prompt is longer than anything seen in training.

---

## 3.2 SSM length extrapolation (`q2_ssm_extrapolation.py`)

### Setup

- **Teacher.** A fixed random **stable** linear SSM
  `s_{t+1} = A* s_t + B x_t`, `y_t = C* s_t`, with `x_t ~ N(0,1)` i.i.d., state dim `d* = 4`,
  `B in R^{d*,1}`, `C* in R^{1,d*}`. We scale `A*` so that `||A*||_F = 0.95 <= 1`, which guarantees a
  spectral radius `< 1` and hence stability (the measured radius is ~0.50). Note `y_t = C* s_t` uses the
  state *before* the `x_t` update, so `y_1 = 0`.
- **Student.** A linear SSM of the same functional form with a **larger** state dim `d_student = 16`
  (which is `> d* = 4` and `> H = 12`, as required). `A` is kept stable by contracting its Frobenius
  norm below 1 whenever it would exceed it. Making the student strictly larger than the teacher means any
  extrapolation gap is about generalization to longer horizons, not lack of capacity.
- **Training.** Train on sequences of length `H = 12`, predicting `y_t` from `x_1..x_t` for all `t in [H]`
  with an MSE objective. AdamW (`lr = 3e-3`, cosine decay), 3000 steps, batch 128.
- **Evaluation.** Roll the trained student out to lengths `H' > H` (up to 64) and measure test MSE on the
  extrapolated positions `y_{H+1..H'}`.

### Results

`outputs/ssm_mse_vs_length.png` and `outputs/ssm_per_position.png`:

| H'  | MSE (all positions) | MSE (positions > H) |            |
|-----|---------------------|---------------------|------------|
| 12  | 3e-6                | 3e-6                | train len  |
| 16  | 4e-6                | 7e-6                | extrapolation |
| 24  | 5e-6                | 7e-6                | extrapolation |
| 32  | 5e-6                | 7e-6                | extrapolation |
| 48  | 6e-6                | 7e-6                | extrapolation |
| 64  | 6e-6                | 7e-6                | extrapolation |

**Strong length extrapolation.** Trained only on length 12, the student's error on positions far beyond
training (up to length 64) stays within ~2x of the training-length error and does *not* grow with `H'`.
This is expected for a *stable* linear recurrence: the student recovers the teacher's transfer function,
and because `A` is a contraction the hidden state stays bounded, so the same recurrence keeps producing
accurate outputs at any horizon. The per-position plot shows the error flattening out well before the
training length and staying flat past it - no blow-up, which is the length-extrapolation phenomenon a
well-conditioned SSM exhibits (in contrast to positional-encoding-bound transformers).

## Files

- `q1_icl_regression.py` - in-context linear regression experiment (3.1)
- `q2_ssm_extrapolation.py` - SSM length extrapolation experiment (3.2)
- `outputs/` - plots and `*_results.json` from the reference runs
- `requirements.txt` - `numpy`, `torch`, `matplotlib`
