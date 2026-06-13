"""Part I and Part II ETAM' networks for character recognition.

Part I  : 784 neurons on a 28x28 grid, each connected only inside its own
          5x5 window (self-feedback kept).  Weight budget
              784*25 (windows) + 784 (thresholds) = 20,384.

Part II : 784 handwritten + 96 standard-digit neurons.  Connectivity chosen
          to reproduce the assignment's budget exactly:
              784*25            handwritten 5x5 windows
            + 784               handwritten thresholds
            + 96*784  (=784*96) cross: each standard neuron reads all 784 hw
            + 96*96             standard block fully connected (self kept)
            + 96                standard thresholds
            = 104,960 weights.
          Information flows handwritten -> standard (one-directional cross),
          so at test time the 784 handwritten pixels are clamped, the 96
          standard bits are released from 0, the net is iterated, and the
          recalled 96-bit block is matched to the 10 templates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.standard_digits import HEIGHT, WIDTH, get_standard_digits  # noqa

GRID = 28
WIN = 2                       # 5x5 window radius


def build_mask_part1():
    """(784,784) bool: neuron (r,c) reads pixels within its 5x5 window."""
    M = np.zeros((GRID * GRID, GRID * GRID), dtype=bool)
    for r in range(GRID):
        for c in range(GRID):
            i = r * GRID + c
            for dr in range(-WIN, WIN + 1):
                for dc in range(-WIN, WIN + 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < GRID and 0 <= cc < GRID:
                        M[i, rr * GRID + cc] = True   # self included (dr=dc=0)
    return M


def build_mask_part2():
    """(880,880) bool connectivity for the augmented network."""
    H = GRID * GRID                      # 784
    S = HEIGHT * WIDTH                   # 96
    M = np.zeros((H + S, H + S), dtype=bool)
    M[:H, :H] = build_mask_part1()       # handwritten 5x5 windows
    M[H:, :H] = True                     # standard <- all handwritten (cross)
    M[H:, H:] = True                     # standard fully connected (self kept)
    return M


def weight_budget(mask, n_threshold):
    """Count structural weights + thresholds for reporting."""
    return int(mask.sum()), int(n_threshold)


def match_template(block96, bipolar=True):
    """Nearest standard digit (min Hamming distance) to a 96-bit block."""
    templates = get_standard_digits(bipolar=bipolar).astype(np.float64)
    d = np.sum(templates != block96[None, :], axis=1)
    return int(np.argmin(d))
