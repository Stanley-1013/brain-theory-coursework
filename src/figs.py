"""Generate all report figures from the saved results/*.npz (real data only)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
R = ROOT / "results"
F = R / "figs"
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 130,
                     "axes.spines.top": False, "axes.spines.right": False})
INK = "#1b2a4a"
ACC = "#c0392b"


def fig_hw1_counts():
    d = np.load(R / "hw1_tiling.npz")
    counts = d["counts"]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    ax.bar(range(10), counts, color=INK)
    ax.set_xlabel("digit class $C_j$")
    ax.set_ylabel("# uni-perceptrons")
    ax.set_xticks(range(10))
    ax.axhline(counts.mean(), ls="--", lw=1, color=ACC,
               label=f"mean {counts.mean():.1f}")
    ax.set_title(f"Greedy tiling: {int(d['K'])} perceptrons cover "
                 f"{int(d['per_class_tr'])*10} training digits")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(F / "hw1_counts.png"); plt.close(fig)


def fig_val_basin():
    d = np.load(R / "validation.npz", allow_pickle=True)
    a = d["rows"]
    P = a[:, 0]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot(P, a[:, 2], "o-", color=ACC, label="ETAM' is below? Hebbian 1-bit")
    ax.plot(P, a[:, 5], "o-", color=INK, label="ETAM' 1-bit")
    ax.plot(P, a[:, 1] / d["N"], "s--", color=ACC, alpha=.5,
            label="Hebbian fixed-pt frac")
    ax.plot(P, a[:, 4] / d["N"], "s--", color=INK, alpha=.5,
            label="ETAM' fixed-pt frac")
    # cleaner: redo
    fig.clf()
    ax = fig.add_subplot(111)
    ax.plot(P, a[:, 2], "s--", color=ACC, label="Hebbian, 1-bit basin")
    ax.plot(P, a[:, 5], "o-", color=INK, label="ETAM', 1-bit basin")
    ax.plot(P, a[:, 3], "s:", color=ACC, alpha=.7, label="Hebbian, 3-bit")
    ax.plot(P, a[:, 6], "o:", color=INK, alpha=.7, label="ETAM', 3-bit")
    ax.set_xlabel(f"stored patterns $P$  (N={int(d['N'])} neurons)")
    ax.set_ylabel("basin recovery rate")
    ax.set_ylim(0, 1.02)
    ax.set_title("ETAM' enlarges basins far beyond Hebbian capacity")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(F / "val_basin.png"); plt.close(fig)


def fig_part1_recall():
    d = np.load(R / "part1.npz")
    nb = d["noise_bits"]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot(nb, d["recall_local"], "o-", color=INK, label="local 5x5 window")
    ax.plot(nb, d["recall_full"], "s--", color=ACC, label="full connectivity")
    # input accuracy reference (fraction unflipped)
    ref = (784 - nb) / 784
    ax.plot(nb, ref, ":", color="gray", label="noisy input (no recall)")
    ax.set_xlabel("bits flipped in the 784-pixel cue")
    ax.set_ylabel("pixel recall accuracy")
    ax.set_title(f"Part I auto-association ({int(d['n_store'])} stored digits)")
    ax.set_ylim(0.6, 1.01)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(F / "part1_recall.png"); plt.close(fig)


def fig_part1_denoise():
    from data.mnist_loader import load_mnist
    from project_etam.etam import etam_train, recall
    from project_etam.networks import build_mask_part1
    rng = np.random.default_rng(0)
    Xtr, ytr, _, _ = load_mnist(binarize=True)
    idx = [np.flatnonzero(ytr == c)[0] for c in range(10)]
    X = Xtr[idx].astype(np.int8)
    mask = build_mask_part1()
    W, th = etam_train(X, mask=mask)
    show = [0, 3, 5, 8]
    fig, axes = plt.subplots(3, len(show), figsize=(1.5 * len(show), 4.2))
    for col, k in enumerate(show):
        v = X[k].copy()
        flip = rng.choice(784, size=90, replace=False)
        v[flip] = -v[flip]
        out = recall(W, th, v, steps=30)
        for row, (img, lab) in enumerate(
                [(X[k], "stored"), (v, "noisy (90b)"), (out, "recalled")]):
            ax = axes[row, col]
            ax.imshow(img.reshape(28, 28), cmap="gray_r", vmin=-1, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(lab, fontsize=9)
    fig.suptitle("Part I local-window recall (90/784 bits corrupted)",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(F / "part1_denoise.png"); plt.close(fig)


def fig_part2_conf():
    d = np.load(R / "part2.npz")
    conf = d["conf"].astype(float)
    norm = conf / conf.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            v = norm[i, j]
            if v > 0.02:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=6.5, color="white" if v > 0.5 else INK)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_title(f"Part II confusion (acc {float(d['acc']):.3f})")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(F / "part2_conf.png"); plt.close(fig)


if __name__ == "__main__":
    fig_hw1_counts()
    fig_val_basin()
    fig_part1_recall()
    fig_part1_denoise()
    fig_part2_conf()
    print("figures ->", F)
    for p in sorted(F.glob("*.png")):
        print("  ", p.name)
