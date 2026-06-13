"""Capacity / basin validation: Hebbian vs ETAM' on random bipolar memories.
Saves results/validation.npz used by the project report (Table: capacity)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))
from project_etam.etam import etam_train, recall  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def basin(W, theta, X, flips, rng, trials=20, steps=40):
    P, N = X.shape
    fixed = sum(np.array_equal(recall(W, theta, X[k], steps=1), X[k])
                for k in range(P))
    rec = tot = 0
    for k in range(P):
        for _ in range(trials):
            v = X[k].copy()
            idx = rng.choice(N, size=flips, replace=False)
            v[idx] = -v[idx]
            tot += 1
            rec += np.array_equal(recall(W, theta, v, steps=steps), X[k])
    return fixed, rec / tot


def main():
    N = 20
    Ps = [3, 5, 8, 12]
    rows = []
    for P in Ps:
        rng = np.random.default_rng(1)
        X = rng.choice([-1, 1], size=(P, N)).astype(np.int8)
        # Hebbian (classic Hopfield: zero diagonal, no threshold)
        Wh = (X.T @ X).astype(np.float64) / N
        np.fill_diagonal(Wh, 0.0)
        th0 = np.zeros(N)
        fh1, rh1 = basin(Wh, th0, X, 1, np.random.default_rng(2))
        fh3, rh3 = basin(Wh, th0, X, 3, np.random.default_rng(3))
        # ETAM'
        We, the = etam_train(X)
        fe1, re1 = basin(We, the, X, 1, np.random.default_rng(2))
        fe3, re3 = basin(We, the, X, 3, np.random.default_rng(3))
        rows.append([P, fh1, rh1, rh3, fe1, re1, re3])
        print(f"P={P:2d}  Hebbian fixed {fh1}/{P} basin1 {rh1:.2f} "
              f"basin3 {rh3:.2f}  |  ETAM' fixed {fe1}/{P} "
              f"basin1 {re1:.2f} basin3 {re3:.2f}", flush=True)
    arr = np.array(rows, dtype=float)
    np.savez(RESULTS / "validation.npz", N=N, rows=arr,
             cols=["P", "heb_fixed", "heb_b1", "heb_b3",
                   "etam_fixed", "etam_b1", "etam_b3"])
    print("saved", RESULTS / "validation.npz")


if __name__ == "__main__":
    main()
