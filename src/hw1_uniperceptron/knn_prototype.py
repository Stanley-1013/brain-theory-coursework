"""k-NN + SVD hyperplane prototype on a 3k MNIST subset.

Goal: produce real numbers for the progress report. For every anchor,
find the 784 nearest cross-class points (Step 1 of HW1), verify they are
all cross-class, and for one anchor also solve the defining hyperplane
via SVD null-space and confirm sign(w * p_n - b) > 0 after flipping.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# make src/ importable
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.mnist_loader import load_mnist  # noqa: E402

RNG = np.random.default_rng(0)
PER_CLASS = 300          # 300 * 10 = 3000 anchors
N_NEIGHBOURS = 784       # |{p_n1}|


def stratified_subset(X: np.ndarray, y: np.ndarray, per_class: int):
    idx = []
    for c in range(10):
        cls_idx = np.flatnonzero(y == c)
        idx.extend(RNG.choice(cls_idx, size=per_class, replace=False))
    idx = np.array(idx)
    RNG.shuffle(idx)
    return X[idx], y[idx]


def main() -> None:
    Xtr, ytr, _, _ = load_mnist()
    X, y = stratified_subset(Xtr, ytr, PER_CLASS)
    N, D = X.shape
    print(f"[subset] N={N}, D={D}, per-class={PER_CLASS}")

    # pairwise squared distances: (N,N)
    t0 = time.perf_counter()
    sq = np.sum(X * X, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(D2, np.inf)
    t_dist = time.perf_counter() - t0
    print(f"[dist ] 3000x3000 squared-distance matrix in {t_dist:6.2f}s")

    # for each anchor, pick 784 nearest cross-class indices
    t0 = time.perf_counter()
    pn1_all = np.empty((N, N_NEIGHBOURS), dtype=np.int32)
    purity_ok = 0
    for i in range(N):
        d = D2[i].copy()
        d[y == y[i]] = np.inf            # mask out same-class
        nn = np.argpartition(d, N_NEIGHBOURS)[:N_NEIGHBOURS]
        pn1_all[i] = nn
        if np.all(y[nn] != y[i]):
            purity_ok += 1
    t_knn = time.perf_counter() - t0
    print(f"[knn  ] per-anchor cross-class 784-NN in   {t_knn:6.2f}s")
    print(f"[knn  ] cross-class purity: {purity_ok}/{N} = "
          f"{100.0 * purity_ok / N:.2f}%")

    # SVD null-space hyperplane for one anchor (first class-0 anchor)
    anchor = int(np.flatnonzero(y == 0)[0])
    P = X[pn1_all[anchor]]                      # (784, 784)
    A = np.concatenate([P, np.ones((N_NEIGHBOURS, 1))], axis=1)  # (784, 785)
    t0 = time.perf_counter()
    _, s, Vt = np.linalg.svd(A, full_matrices=False)
    wb = Vt[-1]                                 # (785,)
    t_svd = time.perf_counter() - t0
    w, nb = wb[:-1], wb[-1]                     # A @ [w; nb] = 0  =>  w.x + nb = 0
    margin = w @ X[anchor] + nb
    if margin < 0:
        w, nb, margin = -w, -nb, -margin
    residual = float(np.linalg.norm(A @ wb))
    print(f"[svd  ] one hyperplane solve in           {t_svd:6.3f}s")
    print(f"[svd  ] smallest singular value (residual) = {s[-1]:.3e}")
    print(f"[svd  ] ||A wb||2 = {residual:.3e} (should be tiny)")
    # also count how many class-0 points fall on the + side (= |{p_n2}|)
    pos_same = int(np.sum((X[y == 0] @ w + nb) > 0))
    pos_other = int(np.sum((X[y != 0] @ w + nb) > 0))
    print(f"[svd  ] signed margin of anchor after flip = {margin:+.6f}")
    print(f"[svd  ] |{{p_n2}}| for this anchor (class-0 on + side) = "
          f"{pos_same}/{(y==0).sum()} ; other-class on + side = "
          f"{pos_other}/{(y!=0).sum()}")

    total = t_dist + t_knn + t_svd
    print(f"[time ] total {total:.2f}s")


if __name__ == "__main__":
    main()
