# Assignment 1

Setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run Part 1 (downloads CIFAR-10 on first run, saves the 10% subset, trains linear and RBF SVMs):

```bash
python part1.py
```

Run Part 2 (FCN baseline grid search and 7 sub-items; reads the subset saved by Part 1):

```bash
python part2.py
```

Plots and `results.json` are written to `outputs/part2/`.

Run Part 4 (bonus, sequence models on the adding problem; standalone, no Part 1/2 dependency):

```bash
python part4.py
```

Plots and `results.json` are written to `outputs/part4/`.
