"""Run the Part I / Part II ETAM' experiments on MNIST and save metrics.

Everything reported in the paper comes from this driver. No number is
hand-entered; results are written to results/*.npz.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))
from data.mnist_loader import load_mnist                       # noqa: E402
from data.standard_digits import get_standard_digits           # noqa: E402
from project_etam.etam import etam_train, recall, hebbian_init  # noqa: E402
from project_etam.networks import (build_mask_part1,            # noqa: E402
                                    build_mask_part2, match_template)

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


# ---------------------------------------------------------------- Part I ----
def part1(n_store=30, noise_bits=(20, 60, 100), seed=0):
    """Local-window auto-associator: fixed-point rate + noisy recall, with a
    fully-connected ETAM' control on the same patterns."""
    rng = np.random.default_rng(seed)
    Xtr, ytr, _, _ = load_mnist(binarize=True)
    X, y = stratified(Xtr, ytr, n_store // 10, rng)
    X = X.astype(np.int8)
    N = X.shape[1]
    mask = build_mask_part1()

    t0 = time.perf_counter()
    Wl, thl = etam_train(X, mask=mask)
    t_local = time.perf_counter() - t0
    Wf, thf = etam_train(X, mask=None)          # full-connectivity control

    def metrics(W, th):
        fixed = sum(np.array_equal(recall(W, th, X[k], steps=1), X[k])
                    for k in range(len(X)))
        recov = {}
        for nb in noise_bits:
            ok = 0
            for k in range(len(X)):
                v = X[k].copy()
                flip = rng.choice(N, size=nb, replace=False)
                v[flip] = -v[flip]
                out = recall(W, th, v, steps=30)
                ok += np.mean(out == X[k])      # pixel-level recall accuracy
            recov[nb] = ok / len(X)
        return fixed, recov

    fl, rl = metrics(Wl, thl)
    ff, rf = metrics(Wf, thf)
    print(f"[PartI] store {len(X)} digits, N={N}")
    print(f"        local 5x5 : fixed {fl}/{len(X)}, "
          f"pixel-recall {{ {', '.join(f'{k}b:{v:.3f}' for k,v in rl.items())} }} "
          f"({t_local:.1f}s train)")
    print(f"        full conn : fixed {ff}/{len(X)}, "
          f"pixel-recall {{ {', '.join(f'{k}b:{v:.3f}' for k,v in rf.items())} }}")
    np.savez(RESULTS / "part1.npz", n_store=len(X), N=N,
             fixed_local=fl, fixed_full=ff,
             noise_bits=np.array(noise_bits),
             recall_local=np.array([rl[b] for b in noise_bits]),
             recall_full=np.array([rf[b] for b in noise_bits]),
             active_weights=int(mask.sum()), budget=784 * 25 + 784)
    return fl, rl


# --------------------------------------------------------------- Part II ----
def augment(X28, rng, k=8):
    """4x2 = 8 rotation x scale replications (assignment note). Returns the
    augmented bipolar set (P*k, 784) with labels tiled by the caller."""
    from scipy.ndimage import rotate, zoom
    angles = [-10, 0, 10, 0]            # 4 rotations
    scales = [0.9, 1.1]                 # 2 scales
    combos = [(a, s) for a in angles for s in scales][:k]
    out = []
    for img in X28:
        for (a, s) in combos:
            im = rotate(img, a, reshape=False, order=1, mode="nearest")
            zh = zoom(im, s, order=1)
            # center-crop / pad back to 28x28
            canvas = np.zeros((28, 28))
            h, w = zh.shape
            r0 = (28 - h) // 2
            c0 = (28 - w) // 2
            rs, cs = max(r0, 0), max(c0, 0)
            hr, wr = min(h, 28), min(w, 28)
            canvas[rs:rs + hr, cs:cs + wr] = zh[:hr, :wr]
            out.append(canvas.reshape(-1))
    A = np.stack(out)
    return np.where(A >= 0.5, np.int8(1), np.int8(-1))


def part2(per_class_tr=150, n_test=1000, seed=0, do_augment=False):
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte = load_mnist(binarize=True)
    Xs, ys = stratified(Xtr, ytr, per_class_tr, rng)
    H, S = 784, 96
    templates = get_standard_digits(bipolar=True).astype(np.int8)

    if do_augment:
        X28 = ((Xs + 1) // 2).reshape(-1, 28, 28)    # back to {0,1}
        Xaug = augment(X28, rng, k=8)
        yaug = np.repeat(ys, 8)
        Xs = np.concatenate([Xs, Xaug])
        ys = np.concatenate([ys, yaug])
        idx = rng.permutation(len(Xs))
        Xs, ys = Xs[idx], ys[idx]

    # build augmented training states [handwritten(784) | template(96)]
    states = np.concatenate([Xs, templates[ys]], axis=1).astype(np.int8)
    # test-time observation model: the 96 standard bits are unobserved (0)
    # while the network produces them, so we train every neuron with the
    # standard block zeroed in its INPUT (targets stay the true templates).
    states_in = np.concatenate(
        [Xs, np.zeros((len(Xs), 96), np.int8)], axis=1).astype(np.int8)
    mask = build_mask_part2()
    print(f"[PartII] train P={len(states)} (per-class {per_class_tr}, "
          f"augment={do_augment}), test {n_test}", flush=True)

    t0 = time.perf_counter()
    W, th = etam_train(states, mask=mask, alpha=0.02, max_iter=400,
                       verbose=True, X_input=states_in)
    print(f"         trained 880 neurons in {time.perf_counter()-t0:.1f}s",
          flush=True)

    # test: clamp handwritten, release 96 standard bits from 0, iterate
    Xt = Xte[:n_test].astype(np.int8)
    yt = yte[:n_test]
    clamp = np.arange(H)
    pred = np.empty(n_test, dtype=np.int64)
    for n in range(n_test):
        state = np.concatenate([Xt[n], np.zeros(S, dtype=np.int8)])
        out = recall(W, th, state, steps=20, clamp=clamp, order="sync")
        pred[n] = match_template(out[H:].astype(np.float64))
    acc = float((pred == yt).mean())
    print(f"         test classification accuracy {acc:.4f}")

    # confusion matrix
    conf = np.zeros((10, 10), dtype=np.int64)
    for t_, p_ in zip(yt, pred):
        conf[t_, p_] += 1
    np.savez(RESULTS / f"part2{'_aug' if do_augment else ''}.npz",
             acc=acc, conf=conf, per_class_tr=per_class_tr,
             n_test=n_test, P=len(states),
             active_weights=int(mask.sum()), budget=104960)
    return acc


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "part2"):
        part2()
    if which in ("all", "part1"):
        part1()
