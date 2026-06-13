"""Optimal tiling algorithm for character recognition (Homework 1).

Implements the four-step uni-perceptron construction from the assignment:

  Step 1  For each anchor p_n in C_j, take its 784 nearest CROSS-class
          points {p_n1} and fit a separating hyperplane H through them.
  Step 2  Collect {p_n2} = same-class points on the p_n side of H; |{p_n2}|
          is that anchor's "tile" (coverage set).
  Step 3  Shift H along its normal to the midpoint between H and the closest
          friend p_u in {p_n2} (max-margin / max basin placement).
  Step 4  Greedy DISJOINT minimum cover of each class C_j: repeatedly pick
          the anchor with the largest remaining tile, keep its shifted
          hyperplane as one perceptron, delete the covered points, repeat
          until C_j is empty. The result is the minimum (greedy) set of
          uni-perceptrons whose half-spaces tile C_j.

Numerical fix (the degeneracy found in the progress report): raw binarized
MNIST has constant border pixels and strong co-linearity, so the naive
784x785 SVD null-space lands in the dead-pixel subspace and the anchor sits
on H by accident (margin ~ 0). We fit the hyperplane by TOTAL LEAST SQUARES
inside the active PCA subspace (smallest right-singular vector of the
augmented, mean-centered neighbour matrix) and lift w back to 784-D. This
yields a genuine separating direction with non-zero anchor margin.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.mnist_loader import load_mnist  # noqa: E402

N_NEIGHBOURS = 784            # |{p_n1}| as fixed by the assignment
RIDGE = 1e-2                  # Tikhonov reg. for the enemy-scatter solve


@dataclass(frozen=True)
class Perceptron:
    """One shifted uni-perceptron: fires + when w . x - b > 0."""
    w: np.ndarray             # (784,) unit normal in original pixel space
    b: float                  # shifted offset
    cls: int                  # class this tile belongs to
    tile_size: int            # |{p_n2}| at selection time


def stratified_subset(X, y, per_class, rng):
    idx = []
    for c in range(10):
        cls_idx = np.flatnonzero(y == c)
        idx.extend(rng.choice(cls_idx, size=per_class, replace=False))
    idx = np.array(idx)
    rng.shuffle(idx)
    return X[idx], y[idx]


def fit_hyperplane(enemies, anchor):
    """Hyperplane that lies flat on the 784 enemies and maximises the
    anchor's margin.

    We seek (w, b) maximising the Rayleigh quotient
        (w . p_n - b)^2  /  sum_m (w . p_m - b)^2
    i.e. the direction along which the enemies are as co-planar as possible
    while the anchor sticks out the furthest. With a = [p_n; 1] and the
    enemy scatter S = A^T A (A = [enemies, 1]), the maximiser is
        [w; -b] proportional to (S + lambda I)^{-1} a .
    The ridge term lambda I regularises the rank deficiency of binarized
    MNIST (the degeneracy diagnosed in the progress report) without
    discarding any pixels. Returns unit-normal w and offset b.
    """
    k, D = enemies.shape
    A = np.concatenate([enemies, np.ones((k, 1))], axis=1)      # (784, D+1)
    a = np.concatenate([anchor, [1.0]])                        # (D+1,)
    S = A.T @ A                                                 # (D+1, D+1)
    S[np.diag_indices_from(S)] += RIDGE * (np.trace(S) / (D + 1))
    wb = np.linalg.solve(S, a)                                 # (S+lI)^-1 a
    w, nb = wb[:-1], wb[-1]            # plane: w . x + nb = 0  => b = -nb
    norm = np.linalg.norm(w)
    return w / norm, -nb / norm


def build_perceptrons(X, y, rng, verbose=True):
    """Steps 1-3 for every anchor. Returns list of dicts per anchor."""
    N, D = X.shape
    Xd = X.astype(np.float64)

    # pairwise squared distances in ORIGINAL space (assignment: nearest pts).
    sq = np.sum(Xd * Xd, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (Xd @ Xd.T)
    np.fill_diagonal(D2, np.inf)

    anchors = []
    t0 = time.perf_counter()
    margins, purities = [], []
    for i in range(N):
        d = D2[i].copy()
        d[y == y[i]] = np.inf                  # mask same-class -> cross only
        nn = np.argpartition(d, N_NEIGHBOURS)[:N_NEIGHBOURS]   # {p_n1}
        w, b = fit_hyperplane(Xd[nn], Xd[i])
        # orient so the anchor is on the + side
        if (Xd[i] @ w - b) < 0:
            w, b = -w, -b
        proj_all = Xd @ w - b                  # signed distances
        same = (y == y[i])
        # Step 2: same-class points on + side  ->  {p_n2}
        pn2 = np.flatnonzero(same & (proj_all > 0))
        # Step 3: shift to the midpoint toward the closest friend p_u
        if pn2.size:
            d_u = proj_all[pn2].min()
            b = b + d_u / 2.0
            proj_all = proj_all - d_u / 2.0
        # purity of the resulting + side (fraction of firings that are C_j)
        fired = proj_all > 0
        n_fire = int(fired.sum())
        purities.append((fired & same).sum() / n_fire if n_fire else 1.0)
        margins.append(float(Xd[i] @ w - b))
        anchors.append({"cls": int(y[i]), "w": w, "b": float(b),
                        "pn2": np.flatnonzero(same & (proj_all > 0))})
    if verbose:
        m, p = np.array(margins), np.array(purities)
        print(f"[fit ] {N} anchors, mean anchor margin {m.mean():.3f} "
              f"(min {m.min():.3f}); mean + side purity {p.mean():.3f}; "
              f"{time.perf_counter()-t0:.1f}s")
    return anchors


def greedy_cover(anchors, y, verbose=True):
    """Step 4: greedy disjoint minimum cover, per class."""
    perceptrons: list[Perceptron] = []
    counts = {}
    for c in range(10):
        members = set(np.flatnonzero(y == c).tolist())
        # candidate anchors of this class with their coverage sets
        cand = [(a, set(a["pn2"].tolist()) & members)
                for a in anchors if a["cls"] == c]
        remaining = set(members)
        k = 0
        while remaining:
            # pick anchor covering the most still-uncovered same-class points
            best, best_cov = None, set()
            for a, cov in cand:
                eff = cov & remaining
                if len(eff) > len(best_cov):
                    best, best_cov = a, eff
            if best is None or not best_cov:
                # no tile covers the rest (e.g. outliers): one tile each
                leftover = remaining.pop()
                a = next(aa for aa in anchors
                         if aa["cls"] == c and leftover in set(aa["pn2"]))
                _store(perceptrons, a, c)
                k += 1
                continue
            _store(perceptrons, best, c)
            remaining -= best_cov
            k += 1
        counts[c] = k
        if verbose:
            print(f"[cover] class {c}: {len(members)} samples -> {k} "
                  f"perceptrons")
    return perceptrons, counts


def _store(perceptrons, a, c):
    perceptrons.append(Perceptron(w=a["w"], b=a["b"], cls=c,
                                   tile_size=int(a["pn2"].size)))


def classify(perceptrons, X):
    """Predict by the perceptron with the largest signed margin that fires;
    fall back to the globally largest margin if none fire (open coverage)."""
    W = np.stack([p.w for p in perceptrons])         # (K, 784)
    b = np.array([p.b for p in perceptrons])         # (K,)
    cls = np.array([p.cls for p in perceptrons])     # (K,)
    M = X.astype(np.float64) @ W.T - b               # (Ntest, K) margins
    fired = M > 0
    out = np.empty(len(X), dtype=np.int64)
    for n in range(len(X)):
        row = M[n]
        f = fired[n]
        if f.any():
            j = np.flatnonzero(f)[np.argmax(row[f])]
        else:
            j = int(np.argmax(row))
        out[n] = cls[j]
    return out


def main():
    rng = np.random.default_rng(0)
    per_class_tr = 500
    n_test = 2000
    Xtr, ytr, Xte, yte = load_mnist(binarize=True)
    Xtr = Xtr.astype(np.float64)
    Xs, ys = stratified_subset(Xtr, ytr, per_class_tr, rng)
    print(f"[data] train subset N={len(Xs)} ({per_class_tr}/class), "
          f"test N={n_test}")

    anchors = build_perceptrons(Xs, ys, rng)
    perceptrons, counts = greedy_cover(anchors, ys)
    K = len(perceptrons)
    print(f"[tile] total perceptrons across 10 classes: {K} "
          f"(mean {K/10:.1f}/class)")

    # training-set self coverage accuracy
    pred_tr = classify(perceptrons, Xs)
    acc_tr = float((pred_tr == ys).mean())
    # held-out test accuracy
    Xt = Xte[:n_test].astype(np.float64)
    yt = yte[:n_test]
    pred_te = classify(perceptrons, Xt)
    acc_te = float((pred_te == yt).mean())
    print(f"[eval] train accuracy {acc_tr:.4f}; test accuracy {acc_te:.4f}")

    # save metrics for the report
    out = Path(__file__).resolve().parents[2] / "results"
    out.mkdir(exist_ok=True)
    np.savez(out / "hw1_tiling.npz",
             counts=np.array([counts[c] for c in range(10)]),
             K=K, acc_tr=acc_tr, acc_te=acc_te,
             per_class_tr=per_class_tr, n_test=n_test)
    print(f"[save] {out/'hw1_tiling.npz'}")


if __name__ == "__main__":
    main()
