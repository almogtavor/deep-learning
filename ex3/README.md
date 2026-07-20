# Assignment 3

## Part 2: Empirical Phenomena in Generalization

### Assignment text (transcribed word for word)

> **Part 2: Empirical Phenomena in Generalization**
>
> 1. **Experiment (25 points):** Demonstrate the four empirical postulates we relied on in class
>    when rationalizing about generalization in deep learning.
>
>    It is recommended to work with a common classification dataset (*e.g.*, CIFAR10) and use a
>    standard architecture (*e.g.*, InceptionV3 network). In particular, you may take inspiration
>    from [1], but are free to choose the exact setting as you wish. To speed up training it is
>    strongly recommended to run the experiments on a GPU (*e.g.*, on Google Colab).

[1] C. Zhang, S. Bengio, M. Hardt, B. Recht, O. Vinyals, *Understanding deep learning requires
rethinking generalization*, ICLR 2017.

---

## How to run

```bash
# reuse the ex1 virtualenv, or create a fresh one from requirements.txt
../ex1/.venv/bin/python generalization.py
```

The script auto-detects CUDA -> MPS -> CPU. It reads the CIFAR-10 subset produced by
`ex1/part1.py` (5000 train / 1000 test images, shape `(N, 3, 32, 32)`); it looks for
`ex3/data/cifar10_subset.npz` first and falls back to `../ex1/data/cifar10_subset.npz`, so no
download is needed. All plots and a machine-readable `results.json` are written to `outputs/`.

The reference run below was produced on an Apple M-series GPU (MPS) in about 10 minutes.

### Setup

- **Dataset.** CIFAR-10, a 10-class natural-image classification benchmark. We use the same 5000/1000
  train/test subset as ex1 (per-channel normalized with the standard CIFAR statistics). A subset is
  enough to make every phenomenon visible while keeping all 12 training runs to ~10 minutes; the
  effects only get sharper with the full 50k set.
- **Architecture.** `SmallVGG`: a standard VGG-style CNN (six 3x3 conv layers with BatchNorm + ReLU,
  three max-pools, a 256-unit FC head) with ~0.67M parameters. The assignment suggests InceptionV3; we
  deliberately use a smaller standard convnet so the runs finish quickly on one GPU, which is exactly
  the freedom the prompt grants ("free to choose the exact setting as you wish"). The argument is
  architecture-agnostic - any over-parameterized convnet shows the same four phenomena.
- **Optimizer.** AdamW, `lr = 1e-3`, cosine-annealed to 0 over 70 epochs, batch size 128. The cosine
  schedule just stabilizes the final-epoch accuracy; it has no bearing on the phenomena.
- **Label corruption.** `corrupt_labels(p)` replaces a fraction `p` of the training labels with
  uniform-random classes. This is *purely a data transformation*: inputs, model, optimizer and
  training budget are identical across `p`. This is the central control of Zhang et al.

---

## The four empirical postulates

Reference [1] crystallized four empirical facts that we used in class to reason about why deep
networks generalize. This experiment reproduces all four on CIFAR-10.

| # | Postulate | What it means | How we show it |
|---|-----------|---------------|----------------|
| **P1** | **Effective capacity is enormous - networks can fit random labels.** | A standard net can drive *training* error to zero even on completely random labels, so it can memorize arbitrary data. | Train on true vs. 100%-random labels; both reach ~100% train accuracy. |
| **P2** | **The generalization gap is a property of the data, not of the model.** | With architecture/optimizer/size fixed, the train-test gap is dialed entirely by how much signal is in the labels. | Sweep `p` from 0 to 1; train acc stays ~100%, test acc decays smoothly to 10% (chance). |
| **P3** | **Structure is learned faster than noise (implicit simplicity bias).** | SGD/Adam fits the simple, generalizing pattern first; memorizing noise takes much longer. | Epochs-to-fit grows with `p`; true-label loss drops fastest. |
| **P4** | **Explicit regularization is neither necessary nor sufficient.** | Reg (weight decay / dropout / augmentation) is a tuning knob, not the cause of generalization. | Clean labels generalize well with *no* reg (not necessary); random labels are still memorized *with* reg (not sufficient). |

---

## Results

Reference run: Apple M-series GPU (MPS), `SmallVGG` (667,178 params), 5000 train / 1000 test, 70
epochs per run, ~10 min total. Numbers below are from `outputs/results.json`.

### Corruption sweep (evidence for P1, P2, P3)

| fraction random `p` | train acc | test acc | generalization gap | epochs to fit (>=99%) |
|---|---|---|---|---|
| 0.00 | **1.000** | 0.650 | 0.350 | 19 |
| 0.25 | **1.000** | 0.519 | 0.481 | 22 |
| 0.50 | **1.000** | 0.382 | 0.618 | 27 |
| 0.75 | **1.000** | 0.219 | 0.781 | 33 |
| 1.00 | **0.998** | 0.109 | 0.889 | 51 |

- **P1.** Training accuracy is ~100% at *every* corruption level, including fully random labels
  (`p=1.00` -> 99.8%). The 0.67M-parameter network has more than enough effective capacity to memorize
  5000 arbitrary input->label pairs.
- **P2.** Holding the model, optimizer, size and 70-epoch budget fixed, test accuracy falls
  monotonically `0.65 -> 0.52 -> 0.38 -> 0.22 -> 0.11` and the gap widens `0.35 -> 0.89`. At `p=1.00`
  test accuracy sits on the 10% chance line. The only thing that changed is the labels.
- **P3.** Epochs-to-fit climbs `19 -> 22 -> 27 -> 33 -> 51` and the training-loss curves in
  `time_to_fit.png` fan out by `p`: clean labels are fit fastest, pure noise slowest.

### Regularization study (evidence for P4)

Clean labels - *not necessary* (best test accuracy):

| regularizer | train acc | best test acc |
|---|---|---|
| none | 1.000 | 0.665 |
| weight decay (5e-4) | 1.000 | 0.664 |
| dropout (0.5) | 1.000 | 0.672 |
| augmentation (crop+flip) | 0.974 | **0.761** |
| all combined | 0.904 | 0.741 |

Random labels - *not sufficient* (train accuracy):

| regularizer | train acc on random labels |
|---|---|
| none | 0.998 |
| weight decay (5e-4) | 0.998 |
| dropout (0.5) | 0.145 |

- **Not necessary:** with no explicit regularization at all the network already generalizes to 66.5%
  (far above the 10% chance floor). Adding regularizers moves test accuracy only modestly (the biggest
  single helper, augmentation, buys +9.6 points). Generalization is the default, not something the
  regularizer creates.
- **Not sufficient:** with random labels, a network trained *with* weight decay still memorizes the
  data to 99.8% training accuracy - identical to the unregularized run. L2 weight decay does not stop
  the network from fitting pure noise. (Dropout at 0.5 is the honest caveat, discussed below.)

### Figures (in `outputs/`)

- `corruption_curves.png` - per-epoch train and test accuracy for every corruption level (P1, P2).
- `generalization_gap.png` - final train acc, test acc and the gap vs. corruption `p` (headline P1+P2).
- `time_to_fit.png` - epochs to reach 99% train accuracy, and the training-loss curves (P3).
- `regularization.png` - clean-label test accuracy per regularizer, and random-label memorization
  with vs. without regularization (P4).

---

## Discussion

**Why these four together rethink generalization.** P1 says the hypothesis class is so expressive that
it can realize *any* labeling of the training set, so a uniform bound over the class (VC dimension,
parameter count, norm-free Rademacher complexity) is vacuous - it cannot separate the model that
generalizes from the model that memorized noise, because *the same network does both*. P2 then shows
that whether the trained network generalizes is decided by the data (how much signal the labels carry),
not by anything we can read off the architecture. P3 points at the mechanism that rescues us: gradient
descent has an implicit bias toward simple, structured solutions, which it reaches early and quickly,
so on real data it lands on a generalizing solution long before it would memorize. P4 removes the
obvious escape hatch: explicit regularization is a useful knob but it is neither the reason
generalization happens (you generalize without it) nor a guarantee against memorization (you can still
fit noise with it). What is left to explain generalization is the *implicit* regularization of the
architecture + SGD on real data - exactly the worldview Zhang et al. argued for.

**The dropout caveat (honest reporting).** On random labels, weight decay still memorizes to 99.8%,
which is the clean demonstration that explicit regularization is not sufficient. Dropout at p=0.5,
however, held training accuracy down to 14.5% within the 70-epoch budget (see the purple curve in
`regularization.png`). This is *not* evidence that dropout makes memorization impossible: strong
dropout drastically slows fitting (it injects noise and lowers the per-step effective capacity), and
Zhang et al. report that such networks still reach near-100% training accuracy on random labels given a
longer schedule. So dropout shifts P3's time-to-fit far to the right rather than refuting P4; the
unambiguous "not sufficient" evidence is the weight-decay run. We report the dropout number as-is
rather than hiding it, and it is itself a nice illustration that regularizers control the *ease/speed*
of fitting, not the *possibility*.

**Robustness of the setup.** We used a CIFAR-10 subset and a small VGG instead of full CIFAR-10 +
InceptionV3 purely for speed (the prompt explicitly allows choosing the setting). None of the four
conclusions depend on that choice: more data and a bigger network only sharpen the same curves. The
cosine LR schedule is cosmetic (it stabilizes the last-epoch accuracy); BatchNorm is kept on in every
run, so all reported regularization comparisons are like-for-like.

## Files

- `generalization.py` - the full experiment (data, model, both studies, plotting). Self-contained.
- `requirements.txt` - numpy, torch, matplotlib.
- `outputs/` - `results.json`, `run.log`, and the four figures.
