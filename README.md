# Multiview SfM: camera poses and 3D points from photos

[![tests](https://github.com/devloperdevesh/multiview-sfm-devloperdevesh/actions/workflows/test.yml/badge.svg)](https://github.com/devloperdevesh/multiview-sfm-devloperdevesh/actions/workflows/test.yml)

Incremental Structure-from-Motion with **two bundle adjustment solvers**: a SciPy baseline, and a
Levenberg-Marquardt solver written in PyTorch with analytic Jacobians and a Schur complement.

```mermaid
flowchart LR
    A[Ordered photos + K] --> B[SIFT + ratio test]
    B --> C[Essential matrix<br/>two-view init]
    C --> D[PnP + RANSAC<br/>add camera]
    D --> E[Triangulate + filter<br/>depth, error, parallax]
    E --> D
    E --> F[Bundle adjustment<br/>SciPy or PyTorch]
    F --> G[Poses + coloured PLY]
```

## The maths

Bundle adjustment minimises robust reprojection error over poses (R, t) and points X:

$$\min_{\{R_i,t_i\},\{X_j\}} \sum_{(i,j)} \rho\left(\lVert \pi(K(R_iX_j+t_i)) - x_{ij} \rVert\right)$$

- **Update on SO(3):** R ← exp([ω]×) R, so the Jacobian of the camera point is [−[RX]× | I] for (ω, δt).
- **Robust loss:** Huber, solved by iteratively reweighted least squares.
- **Schur complement:** the normal equations are [[U, W], [Wᵀ, V]] [δc, δp] = −[g_c, g_p].
  V is block diagonal (3×3 per point), so solve (U − W V⁻¹ Wᵀ) δc = −(g_c − W V⁻¹ g_p),
  then back-substitute δp = −V⁻¹ (g_p + Wᵀ δc). The dense solve scales with cameras, not points.
- **Gauge:** camera 0 is fixed. Global scale is unobservable and is left to LM damping.

Code: [`mvrecon/bundle_torch.py`](mvrecon/bundle_torch.py). Jacobians are tested against finite differences.

## Results on real image sets (SciPy solver)

SIFT at half resolution, 4000 features per image, 1 CPU core.

| dataset | cameras | points | RMSE before BA (px) | RMSE after BA (px) | time (s) |
|---|---|---|---|---|---|
| GustavIIAdolf | 57/57 | 18781 | 0.858 | 0.444 | 69 |
| Herz-Jesus-P8 | 8/8 | 3755 | 0.633 | 0.358 | 9 |
| castle-P19 | 19/19 | 6861 | 0.566 | 0.353 | 25 |
| castle-P30 | 30/30 | 13015 | 0.562 | 0.335 | 35 |
| entry-P10 | 10/10 | 5193 | 0.500 | 0.271 | 14 |
| fountain-P11 | 11/11 | 6331 | 0.569 | 0.259 | 13 |

Reprojection RMSE measures self-consistency, **not** 3D accuracy. These numbers are not comparable
with the error printed by the upstream script, which uses a different formula.

## Accuracy against ground truth (synthetic)

8 cameras, 200 points, median of 5 seeds. Centre error is in scene units.

| noise (px) | outliers | method | rotation err (deg) | centre err |
|---|---|---|---|---|
| 0.5 | 0% | initial guess | 0.824 | 0.0771 |
| 0.5 | 0% | SciPy (L2) | 0.020 | 0.0026 |
| 1.0 | 0% | SciPy (L2) | 0.040 | 0.0052 |
| 0.5 | 5% | SciPy (L2) | 0.163 | 0.0251 |

Doubling pixel noise roughly doubles pose error. With 5% wrong matches, plain least squares gets
about 8× worse in rotation and 10× in position, which is why the PyTorch solver has a Huber option.
Run `python -m experiments.synthetic` to reproduce and to compare both solvers.

One detail: alignment to ground truth takes its rotation from camera orientations, because camera
centres alone cannot fix the roll of a straight camera path.

## Run

```bash
pip install -r requirements.txt pytest torch
pytest -q
python -m experiments.synthetic
```

For real data, copy the image folders from the upstream repo's `Datasets/` into `data/`
(the `K.txt` files are already there):

```bash
python run.py data/fountain-P11 --ba torch   # writes results/fountain-P11.ply
python benchmark.py                          # SciPy table above
```

## Layout

| path | contents |
|---|---|
| `mvrecon/geometry.py` | projection, triangulation, point filtering |
| `mvrecon/pipeline.py` | matching, incremental registration, PLY export |
| `mvrecon/bundle.py` | SciPy sparse bundle adjustment |
| `mvrecon/bundle_torch.py` | PyTorch LM + Schur complement |
| `mvrecon/evaluate.py` | similarity alignment and pose errors |
| `experiments/`, `tests/` | ground-truth study and tests |

## Limitations and next steps

- Only neighbouring images are matched, so there is no loop closure.
- The Schur solver stores the camera-point block densely; large scenes need a sparse version.
- No lens distortion, no dense reconstruction.
- Ground-truth accuracy is measured on synthetic data only, not yet on surveyed scans.

## Attribution

Builds on [Abhishek-Aditya-bs/MultiView-3D-Reconstruction](https://github.com/Abhishek-Aditya-bs/MultiView-3D-Reconstruction)
(MIT, © 2022 Abhishek Aditya BS); the original script is kept unchanged in `upstream/sfm.py`.
The rewrite, solvers, tests and experiments are by Devesh Chauhan (devloperdevesh) with AI assistance.
