"""MNIST loader for IDX format (gzip)."""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        shape = struct.unpack(f">{ndim}I", f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(shape)


def load_mnist(
    binarize: bool = False,
    flatten: bool = True,
    threshold: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_train, y_train, X_test, y_test).

    X shape: (N, 784) if flatten else (N, 28, 28).
    dtype: float32 in [0,1], or {-1,+1} int8 when binarize=True (B/W mode).
    """
    X_train = _read_idx(DATA_DIR / "train-images-idx3-ubyte.gz")
    y_train = _read_idx(DATA_DIR / "train-labels-idx1-ubyte.gz")
    X_test = _read_idx(DATA_DIR / "t10k-images-idx3-ubyte.gz")
    y_test = _read_idx(DATA_DIR / "t10k-labels-idx1-ubyte.gz")

    if binarize:
        X_train = np.where(X_train >= threshold, np.int8(1), np.int8(-1))
        X_test = np.where(X_test >= threshold, np.int8(1), np.int8(-1))
    else:
        X_train = X_train.astype(np.float32) / 255.0
        X_test = X_test.astype(np.float32) / 255.0

    if flatten:
        X_train = X_train.reshape(len(X_train), -1)
        X_test = X_test.reshape(len(X_test), -1)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_mnist()
    print(f"train: X {Xtr.shape} {Xtr.dtype}, y {ytr.shape}")
    print(f"test : X {Xte.shape} {Xte.dtype}, y {yte.shape}")
    print(f"label counts (train): {np.bincount(ytr).tolist()}")
