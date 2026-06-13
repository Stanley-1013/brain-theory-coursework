"""GPU (PyTorch) version of the optimal-tiling construction (Steps 1-3).

Identical math to tiling.py (enemy-scatter ridge separator + midpoint shift),
but the O(N^2) distance matrix, the 784-NN search, the batched
(S + lambda I) wb = a solves, and the coverage projections all run on the GPU,
so the construction scales to ~10k+ anchors. The greedy disjoint cover
(Step 4) and the classifier reuse the CPU code in tiling.py unchanged.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.mnist_loader import load_mnist                       # noqa: E402
sys.path.append(str(Path(__file__).resolve().parent))
from tiling import (N_NEIGHBOURS, RIDGE, greedy_cover,         # noqa: E402
                    classify)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).resolve().parents[2]


def build_perceptrons_gpu(X, y, chunk=256, verbose=True):
    N, D = X.shape
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    yt = torch.tensor(y, device=DEV)

    sq = (Xt * Xt).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (Xt @ Xt.T)
    D2.fill_diagonal_(float("inf"))
    same = yt[:, None] == yt[None, :]
    D2 = D2.masked_fill(same, float("inf"))          # cross-class only
    nn = torch.topk(D2, N_NEIGHBOURS, dim=1, largest=False).indices  # (N,784)
    del D2

    ones = torch.ones(N_NEIGHBOURS, 1, device=DEV)
    W = torch.empty(N, D, device=DEV)
    B = torch.empty(N, device=DEV)
    t0 = time.perf_counter()
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        idx = nn[s:e]                                 # (b,784)
        E = Xt[idx]                                   # (b,784,784)
        A = torch.cat([E, ones.expand(e - s, -1, -1)], dim=2)  # (b,784,785)
        Sm = A.transpose(1, 2) @ A                    # (b,785,785)
        tr = torch.diagonal(Sm, dim1=1, dim2=2).sum(1) / (D + 1)
        Sm += (RIDGE * tr)[:, None, None] * torch.eye(D + 1, device=DEV)
        a = torch.cat([Xt[s:e], torch.ones(e - s, 1, device=DEV)], dim=1)
        wb = torch.linalg.solve(Sm, a)               # (b,785)
        w, nb = wb[:, :D], wb[:, D]
        nrm = w.norm(dim=1, keepdim=True).clamp_min(1e-9)
        W[s:e] = w / nrm
        B[s:e] = -nb / nrm.squeeze(1)
    # orient so each anchor is on the + side
    margin_anchor = (Xt * W).sum(1) - B
    flip = margin_anchor < 0
    W[flip] *= -1
    B[flip] *= -1
    if verbose:
        print(f"[gpu fit] {N} anchors in {time.perf_counter()-t0:.1f}s",
              flush=True)

    # coverage + midpoint shift, in row chunks of the (N x N) projection
    anchors = []
    margins = []
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        proj = Xt[s:e] @ Xt.T - B[s:e, None]          # (b, N) signed dist
        for r in range(e - s):
            i = s + r
            same_i = (yt == yt[i])
            pr = proj[r]
            pos_same = same_i & (pr > 0)
            if pos_same.any():
                d_u = pr[pos_same].min().item()
                b_i = B[i].item() + d_u / 2.0
                pr2 = pr - d_u / 2.0
            else:
                b_i = B[i].item()
                pr2 = pr
            pn2 = torch.flatnonzero(same_i & (pr2 > 0)).cpu().numpy()
            anchors.append({"cls": int(y[i]), "w": W[i].cpu().numpy(),
                            "b": float(b_i), "pn2": pn2})
            margins.append(float((Xt[i] @ W[i]).item() - b_i))
    if verbose:
        m = np.array(margins)
        print(f"[gpu cov] mean anchor margin {m.mean():.3f} "
              f"(min {m.min():.3f})", flush=True)
    return anchors


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=5000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    Xtr, ytr, Xte, yte = load_mnist(binarize=True)
    Xtr = Xtr.astype(np.float32)
    # stratified subset
    idx = []
    for c in range(10):
        idx.extend(rng.choice(np.flatnonzero(ytr == c), a.per_class, False))
    idx = np.array(idx); rng.shuffle(idx)
    Xs, ys = Xtr[idx], ytr[idx]
    print(f"[data] device={DEV} train N={len(Xs)} ({a.per_class}/class) "
          f"test={a.n_test}", flush=True)

    anchors = build_perceptrons_gpu(Xs, ys)
    perceptrons, counts = greedy_cover(anchors, ys)
    K = len(perceptrons)
    acc_tr = float((classify(perceptrons, Xs) == ys).mean())
    Xt = Xte[:a.n_test].astype(np.float64)
    yt = yte[:a.n_test]
    acc_te = float((classify(perceptrons, Xt) == yt).mean())
    print(f"[tile] K={K} (mean {K/10:.1f}/class)  "
          f"train {acc_tr:.4f}  test {acc_te:.4f}", flush=True)
    out = ROOT / "results" / "hw1_tiling_gpu.npz"
    np.savez(out, counts=np.array([counts[c] for c in range(10)]),
             K=K, acc_tr=acc_tr, acc_te=acc_te,
             per_class_tr=a.per_class, n_test=a.n_test)
    print("[save]", out, flush=True)


if __name__ == "__main__":
    main()
