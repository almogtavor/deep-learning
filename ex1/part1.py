"""Part 1 - Setup and Baseline.

Downloads CIFAR-10, subsamples 10% (5000 train / 1000 test), normalizes to
[0,1], and trains linear and RBF SVM baselines.

Tries the official Toronto URL first; falls back to the HuggingFace
parquet mirror (uoft-cs/cifar10) when Toronto is unavailable.
"""

import io
import pickle
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

DATA_DIR = Path(__file__).parent / "data"
TORONTO_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
HF_BASE = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text"

ARCHIVE = DATA_DIR / "cifar-10-python.tar.gz"
EXTRACTED = DATA_DIR / "cifar-10-batches-py"
HF_TRAIN = DATA_DIR / "train.parquet"
HF_TEST = DATA_DIR / "test.parquet"

TRAIN_SIZE = 5000
TEST_SIZE = 1000
SEED = 0


def _download(url: str, dest: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)


def _load_batch(path: Path):
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.float32)
    labels = np.array(batch[b"labels"], dtype=np.int64)
    return images, labels


def _load_from_toronto():
    if not EXTRACTED.exists():
        if not ARCHIVE.exists():
            print(f"Downloading CIFAR-10 from Toronto to {ARCHIVE} ...")
            _download(TORONTO_URL, ARCHIVE)
        print("Extracting ...")
        with tarfile.open(ARCHIVE, "r:gz") as tar:
            tar.extractall(DATA_DIR)
    train_x, train_y = [], []
    for i in range(1, 6):
        x, y = _load_batch(EXTRACTED / f"data_batch_{i}")
        train_x.append(x)
        train_y.append(y)
    train_x = np.concatenate(train_x, axis=0)
    train_y = np.concatenate(train_y, axis=0)
    test_x, test_y = _load_batch(EXTRACTED / "test_batch")
    return train_x, train_y, test_x, test_y


def _decode_parquet(path: Path):
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path)
    img_col = table.column("img").to_pylist()
    labels = np.array(table.column("label").to_pylist(), dtype=np.int64)
    images = np.empty((len(img_col), 3, 32, 32), dtype=np.float32)
    for i, item in enumerate(img_col):
        with Image.open(io.BytesIO(item["bytes"])) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)  # H,W,C
        images[i] = arr.transpose(2, 0, 1)
    return images, labels


def _load_from_hf():
    if not HF_TRAIN.exists():
        print(f"Downloading CIFAR-10 train parquet from HuggingFace to {HF_TRAIN} ...")
        _download(f"{HF_BASE}/train-00000-of-00001.parquet", HF_TRAIN)
    if not HF_TEST.exists():
        print(f"Downloading CIFAR-10 test parquet from HuggingFace to {HF_TEST} ...")
        _download(f"{HF_BASE}/test-00000-of-00001.parquet", HF_TEST)
    print("Decoding parquet ...")
    train_x, train_y = _decode_parquet(HF_TRAIN)
    test_x, test_y = _decode_parquet(HF_TEST)
    return train_x, train_y, test_x, test_y


def load_cifar10():
    DATA_DIR.mkdir(exist_ok=True)
    if EXTRACTED.exists() or ARCHIVE.exists():
        return _load_from_toronto()
    if HF_TRAIN.exists() and HF_TEST.exists():
        return _load_from_hf()
    try:
        return _load_from_toronto()
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        print(f"Toronto mirror unavailable ({e}); falling back to HuggingFace.")
        # Clean up any partial archive so a future run can retry Toronto.
        if ARCHIVE.exists():
            ARCHIVE.unlink()
        return _load_from_hf()


def subsample(x, y, n, rng):
    idx = rng.choice(len(x), size=n, replace=False)
    return x[idx], y[idx]


def main():
    train_x, train_y, test_x, test_y = load_cifar10()

    rng = np.random.default_rng(SEED)
    train_x, train_y = subsample(train_x, train_y, TRAIN_SIZE, rng)
    test_x, test_y = subsample(test_x, test_y, TEST_SIZE, rng)

    # Normalize to [0,1]: pixel range is 0..255.
    train_x = train_x / 255.0
    test_x = test_x / 255.0

    train_flat = train_x.reshape(len(train_x), -1)
    test_flat = test_x.reshape(len(test_x), -1)

    print(f"Train shape: {train_flat.shape}, Test shape: {test_flat.shape}")
    print(f"Pixel range: [{train_flat.min():.3f}, {train_flat.max():.3f}]")

    # Save the prepared subset for reuse in later parts.
    np.savez(
        DATA_DIR / "cifar10_subset.npz",
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
    )

    for kernel in ("linear", "rbf"):
        clf = SVC(kernel=kernel)
        print(f"\nTraining SVM with {kernel} kernel ...")
        clf.fit(train_flat, train_y)
        train_acc = clf.score(train_flat, train_y)
        test_acc = clf.score(test_flat, test_y)
        print(f"  train accuracy: {train_acc:.4f}")
        print(f"  test  accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
