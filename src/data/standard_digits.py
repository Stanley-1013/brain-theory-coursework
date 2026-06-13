"""Standard 8x12 (width x height = 8 cols x 12 rows = 96 pixels) bitmap digits.

Used by Project Part II (ETAM'). Each digit is drawn as a simple 7-segment
style bitmap. '#' = 1 (ink), '.' = 0 (background).

If you have the exact Chapter 6 reference bitmaps, drop them here — the array
shape is the contract the rest of the code relies on.
"""
from __future__ import annotations

import numpy as np

_RAW: dict[int, list[str]] = {
    0: [
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
    ],
    1: [
        "...##...",
        "..###...",
        ".####...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        ".######.",
    ],
    2: [
        ".######.",
        "##....##",
        "##....##",
        "......##",
        ".....##.",
        "....##..",
        "...##...",
        "..##....",
        ".##.....",
        "##......",
        "##....##",
        "########",
    ],
    3: [
        ".######.",
        "##....##",
        "......##",
        "......##",
        ".....##.",
        "...###..",
        ".....##.",
        "......##",
        "......##",
        "......##",
        "##....##",
        ".######.",
    ],
    4: [
        "....##..",
        "...###..",
        "..####..",
        ".##.##..",
        "##..##..",
        "##..##..",
        "##..##..",
        "########",
        "....##..",
        "....##..",
        "....##..",
        "....##..",
    ],
    5: [
        "########",
        "##......",
        "##......",
        "##......",
        "##......",
        "#######.",
        "......##",
        "......##",
        "......##",
        "......##",
        "##....##",
        ".######.",
    ],
    6: [
        "..#####.",
        ".##...##",
        "##......",
        "##......",
        "##......",
        "##.####.",
        "###...##",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
    ],
    7: [
        "########",
        "##....##",
        "......##",
        ".....##.",
        "....##..",
        "....##..",
        "...##...",
        "...##...",
        "..##....",
        "..##....",
        "..##....",
        "..##....",
    ],
    8: [
        ".######.",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".######.",
    ],
    9: [
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        "##...###",
        ".####.##",
        "......##",
        "......##",
        "......##",
        ".##..##.",
        "..####..",
    ],
}

HEIGHT = 12
WIDTH = 8
SIZE = HEIGHT * WIDTH  # 96


def _to_array(rows: list[str]) -> np.ndarray:
    assert len(rows) == HEIGHT
    assert all(len(r) == WIDTH for r in rows)
    arr = np.array(
        [[1 if c == "#" else 0 for c in r] for r in rows],
        dtype=np.int8,
    )
    return arr


def get_standard_digits(bipolar: bool = False) -> np.ndarray:
    """Return (10, 96) array; row j is digit j flattened (row-major)."""
    out = np.zeros((10, SIZE), dtype=np.int8)
    for d, rows in _RAW.items():
        img = _to_array(rows).reshape(-1)
        if bipolar:
            img = np.where(img == 1, np.int8(1), np.int8(-1))
        out[d] = img
    return out


if __name__ == "__main__":
    digits = get_standard_digits()
    print(f"shape: {digits.shape}, dtype: {digits.dtype}")
    print(f"ink per digit: {digits.sum(axis=1).tolist()}")
    for d in range(10):
        print(f"\n--- {d} ---")
        img = digits[d].reshape(HEIGHT, WIDTH)
        for row in img:
            print("".join("#" if v else "." for v in row))
