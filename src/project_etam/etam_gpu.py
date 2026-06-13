"""GPU (PyTorch) ETAM' for the Part II recogniser at larger scale.

The 96 standard-digit neurons all share full connectivity, so their per-neuron
max-margin training (Eq. 7-12) vectorises into batched matrix ops: one
(P x 96) net-input matrix, per-neuron critical-pair selection by masked
min/max, and a gathered rank-1 weight update -- all 96 neurons in lockstep.
This makes thousands of training patterns and the full 10k test set tractable.
The math is identical to the CPU `etam.train_neuron`; only the execution is
batched. The standard block is zeroed in the training INPUT (test-time
observation model / leakage fix), exactly as in the CPU experiments.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))
from data.mnist_loader import load_mnist                  # noqa: E402
from data.standard_digits import get_standard_digits      # noqa: E402

H, S = 784, 96
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def stratified(X, y, per_class, rng):
    idx = []
    for c in range(10):
        cls = np.flatnonzero(y == c)
        idx.extend(rng.choice(cls, size=per_class, replace=False))
    idx = np.array(idx)
    rng.shuffle(idx)
    return X[idx], y[idx]


def train_std_block(Xtgt, Y, alpha=0.02, max_iter=1500, device=DEV):
    """Batched ETAM' training of all S standard neurons.

    Xtgt : (P, H+S) float bipolar stored patterns (handwritten | template).
    Y    : (P, S) bipolar targets (the template bits).
    Returns Ws (S, H+S), theta (S,) as torch tensors on `device`.
    """
    P = Xtgt.shape[0]
    Xtgt = Xtgt.to(device)
    Y = Y.to(device)
    # input under the test-time observation model: standard block zeroed
    Xin = Xtgt.clone()
    Xin[:, H:] = 0.0

    # Hebbian init from the true stored patterns, row-normalised
    Ws = (Xtgt.T @ Xtgt)[H:].clone()                 # (S, H+S)
    Ws = Ws / Ws.norm(dim=1, keepdim=True).clamp_min(1e-9)
    theta = torch.zeros(S, device=device)

    pos = Y > 0                                       # (P, S)
    neg = Y < 0
    haspos = pos.any(0)                                # (S,)
    hasneg = neg.any(0)
    active = haspos & hasneg                           # trainable neurons
    BIG = 100.0
    # constant-target neurons saturate (always -1 if no +, always +1 if no -)
    theta = torch.where(haspos, theta, torch.full_like(theta, BIG))
    theta = torch.where(hasneg, theta, torch.full_like(theta, -BIG))

    best_W = Ws.clone()
    best_th = theta.clone()
    best_err = torch.full((S,), P + 1, device=device, dtype=torch.float32)
    best_margin = torch.full((S,), -1e9, device=device)

    NEG_INF, POS_INF = -1e30, 1e30
    for _ in range(max_iter):
        net = Xin @ Ws.T - theta                      # (P, S)
        netpos = torch.where(pos, net, torch.full_like(net, POS_INF))
        netneg = torch.where(neg, net, torch.full_like(net, NEG_INF))
        pmin, pid = netpos.min(dim=0)                 # (S,)
        nmin, nid = netneg.max(dim=0)
        err = (((net < 0) & pos).sum(0) +
               ((net >= 0) & neg).sum(0)).float()     # (S,)
        margin = (pmin - nmin) / 2.0
        # keep best snapshot per active neuron (fewest errors, then margin)
        better = active & ((err < best_err) |
                           ((err == best_err) & (margin > best_margin)))
        if better.any():
            best_W[better] = Ws[better]
            best_th[better] = theta[better]
            best_err[better] = err[better]
            best_margin[better] = margin[better]
        # (11) threshold midpoint  +  (12) rank-1 rotation toward crit. pair
        upd = active.float()
        theta = theta + upd * (pmin + nmin) / 2.0
        Ws = Ws + alpha * upd[:, None] * (Xin[pid] - Xin[nid])
        Ws = Ws / Ws.norm(dim=1, keepdim=True).clamp_min(1e-9)

    return best_W, best_th


def recall_classify(Ws, theta, Xt, steps=5, device=DEV):
    """Clamp handwritten, release standard from 0, iterate, match template."""
    Ntest = Xt.shape[0]
    Xt = Xt.to(device)
    state = torch.cat([Xt, torch.zeros(Ntest, S, device=device)], dim=1)
    for _ in range(steps):
        net = state @ Ws.T - theta                    # (Ntest, S)
        std = torch.where(net >= 0, 1.0, -1.0)
        state[:, H:] = std
    templ = torch.tensor(get_standard_digits(bipolar=True),
                         dtype=torch.float32, device=device)   # (10, S)
    sim = state[:, H:] @ templ.T                      # (Ntest, 10)
    return sim.argmax(dim=1).cpu().numpy()


def run(per_class_tr=550, n_test=10000, alpha=0.02, max_iter=1500, seed=0):
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte = load_mnist(binarize=True)
    Xs, ys = stratified(Xtr, ytr, per_class_tr, rng)
    templ = get_standard_digits(bipolar=True).astype(np.float32)
    states = np.concatenate([Xs, templ[ys]], axis=1).astype(np.float32)
    Xtgt = torch.tensor(states)
    Y = torch.tensor(templ[ys])
    print(f"[gpu PartII] device={DEV} P={len(states)} "
          f"(per-class {per_class_tr}) test={n_test} max_iter={max_iter}",
          flush=True)

    t0 = time.perf_counter()
    Ws, theta = train_std_block(Xtgt, Y, alpha=alpha, max_iter=max_iter)
    torch.cuda.synchronize() if DEV == "cuda" else None
    t_train = time.perf_counter() - t0

    Xt = torch.tensor(Xte[:n_test].astype(np.float32))
    yt = yte[:n_test]
    pred = recall_classify(Ws, theta, Xt)
    acc = float((pred == yt).mean())
    conf = np.zeros((10, 10), np.int64)
    for a, b in zip(yt, pred):
        conf[a, b] += 1
    print(f"            train {t_train:.1f}s  test acc {acc:.4f}", flush=True)
    np.savez(RESULTS / "part2_gpu.npz", acc=acc, conf=conf,
             per_class_tr=per_class_tr, n_test=n_test, P=len(states),
             max_iter=max_iter, alpha=alpha, device=DEV)
    return acc


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=550)
    ap.add_argument("--n_test", type=int, default=10000)
    ap.add_argument("--max_iter", type=int, default=1500)
    ap.add_argument("--alpha", type=float, default=0.02)
    a = ap.parse_args()
    run(a.per_class, a.n_test, a.alpha, a.max_iter)
