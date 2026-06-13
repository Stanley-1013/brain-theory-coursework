# Brain Theory (CSIE7434) — Assignment 1 + Project

Chuan-Han Li · B11611027 · Dept. of Biomechatronics Engineering, NTU
Instructor: Prof. Cheng-Yuan Liou · June 2026

Two **separate** deliverables, each with its own report and reproducible code.

## Deliverables (final reports)
| | Topic | Report | Code |
|---|---|---|---|
| **Assignment 1** | Optimal tiling algorithm for character recognition | [`docs/assignment1_tiling.pdf`](docs/assignment1_tiling.pdf) | `src/hw1_uniperceptron/` |
| **Project** | ETAM′ for characters (Part I + Part II) | [`docs/project_etam.pdf`](docs/project_etam.pdf) | `src/project_etam/` |

## Headline results (all from committed code, fixed seed 0)
- **Assignment 1 — tiling.** Greedy disjoint minimum cover compresses 5,000
  training digits into **54 uni-perceptrons** (5.4/class); **76.6 % train /
  63.8 % test** accuracy. Fixes the rank-deficiency degeneracy of the naive
  hyperplane fit with a ridge-regularised enemy-scatter separator.
- **Project — ETAM′.** Re-implements Liou & Yuan (1999) Eq. (7–12) from the
  reference code; validated to store P=12 memories in N=20 neurons (60 %
  single-bit basins) where Hebbian collapses (2/12). Part I (5×5 local window,
  20,384-weight budget): 30/30 perfect fixed points, **97 % pixel recall** from
  100/784 corrupted bits, beating full connectivity. Part II (784+96 augmented,
  104,960-weight budget): **68.3 %** test recognition after removing a
  teacher-forcing leak in the standard-digit block.

## Run it
```bash
source .venv/bin/activate
python src/hw1_uniperceptron/tiling.py      # Assignment 1  -> results/hw1_tiling.npz
python src/project_etam/validate.py         # ETAM' vs Hebbian -> results/validation.npz
python src/project_etam/experiments.py all  # Part I + II   -> results/part1.npz, part2.npz
python src/figs.py                          # all figures   -> results/figs/
cd docs && latexmk -pdf assignment1_tiling.tex project_etam.tex
```

## Layout
```
src/data/            MNIST IDX loader, 8x12 standard digits
src/hw1_uniperceptron/tiling.py        Assignment 1 (4-step uni-perceptron tiling)
src/project_etam/etam.py               ETAM' trainer + recall (Eq. 7-12)
src/project_etam/networks.py           Part I / Part II connectivity masks
src/project_etam/experiments.py        MNIST experiments
src/project_etam/validate.py           capacity/basin validation
results/             *.npz metrics + figs/*.png
docs/                *.tex / *.pdf reports  (docs/02_explanation.md = derivation notes)
```
Every reported number is emitted by the code and saved under `results/`; nothing
is hand-entered. AI-assistance disclosure is in each report.
