
# Multiview Structure-from-Motion (SfM) with PyTorch Bundle Adjustment

**A research-oriented 3D Computer Vision project for estimating camera poses and reconstructing sparse 3D scene geometry from multiple images.**

[![Tests](https://github.com/devloperdevesh/sfm-bundle-adjustment-pytorch/actions/workflows/test.yml/badge.svg)](https://github.com/devloperdevesh/sfm-bundle-adjustment-pytorch/actions/workflows/test.yml)

This project implements an incremental **Structure-from-Motion (SfM)** pipeline with two bundle adjustment solvers:

- **SciPy:** Sparse nonlinear least-squares optimization baseline.
- **PyTorch:** Custom Levenberg–Marquardt optimizer with analytical Jacobians, robust Huber loss, and Schur complement reduction.

The primary objective is to understand, implement, and evaluate the mathematical foundations of multi-view geometry and nonlinear optimization through practical 3D reconstruction experiments.

**Core Technologies:** Python · PyTorch · SciPy · NumPy · OpenCV · Multi-view Geometry · 3D Reconstruction

---

## 1. Project Overview

Recovering 3D scene structure from multiple 2D images requires estimating camera positions, orientations, and corresponding 3D landmarks.

This project addresses that problem through an incremental reconstruction pipeline that combines feature extraction, geometric correspondence estimation, camera registration, triangulation, and bundle adjustment.

A central contribution is the implementation of a custom PyTorch bundle adjustment solver, translating the underlying optimization mathematics into working code.

## 2. Reconstruction Pipeline

```mermaid
flowchart TD
    A["Input Images + Camera Intrinsics"] --> B["SIFT Feature Extraction"]
    B --> C["Feature Matching + Ratio Test"]
    C --> D["Essential Matrix Estimation"]
    D --> E["Two-View Initialization"]
    E --> F["PnP + RANSAC Camera Registration"]
    F --> G["3D Point Triangulation"]
    G --> H["Geometric Filtering"]
    H --> I["Bundle Adjustment"]
    I --> J["Optimized Camera Poses"]
    I --> K["Sparse 3D Point Cloud"]
    H --> F
```

## 3. Technical Implementation

### 3.1 Incremental Structure-from-Motion

Implemented an incremental multi-view reconstruction pipeline with:

- SIFT-based feature extraction and descriptor matching.
- Ratio-test filtering for feature correspondence selection.
- Essential Matrix estimation for relative camera geometry.
- Two-view initialization for recovering initial camera poses.
- Perspective-n-Point (PnP) with RANSAC for incremental camera registration.
- Triangulation of corresponding image features into 3D landmarks.
- Geometric filtering based on depth, reprojection error, and parallax.
- Export of reconstructed sparse point clouds in PLY format.

### 3.2 Custom PyTorch Bundle Adjustment

Implemented a custom Levenberg–Marquardt (LM) bundle adjustment solver using PyTorch.

Unlike simply calling an existing optimization routine, the implementation focuses on the mathematical structure of the optimization problem.

**Key implementation details:**

- Analytical Jacobians for camera poses and 3D landmarks.
- Rotation updates on SO(3) using the exponential map.
- Levenberg–Marquardt damping for nonlinear optimization.
- Robust Huber loss with iteratively reweighted least squares.
- Block-structured normal equation construction.
- Schur complement reduction for camera and landmark optimization.
- Finite-difference validation of analytical Jacobians.

**Implementation:** `mvrecon/bundle_torch.py`

### 3.3 SciPy Optimization Baseline

Developed a separate SciPy-based sparse bundle adjustment implementation to establish a comparison baseline.

Both implementations optimize camera parameters and 3D landmarks by minimizing reprojection error.

---

## 4. Mathematical Foundations

Bundle adjustment jointly optimizes camera poses and 3D landmarks by minimizing image-space reprojection error.

### 4.1 Reprojection Error

\[
\min_{\{R_i,t_i\},\{X_j\}}
\sum_{(i,j)}
\rho\left(
\left\|
\pi(K(R_iX_j+t_i))-x_{ij}
\right\|
\right)
\]

Where:

- \(R_i\): Camera rotation matrix.
- \(t_i\): Camera translation vector.
- \(X_j\): 3D landmark coordinates.
- \(K\): Camera intrinsic matrix.
- \(x_{ij}\): Observed image coordinates.
- \(\pi\): Perspective projection function.
- \(\rho\): Robust loss function.

### 4.2 Rotation Optimization on SO(3)

Camera rotations are updated using the exponential map:

\[
R_{\text{new}}=\exp([\omega]_\times)R
\]

This provides a locally valid rotation update without directly optimizing unconstrained rotation matrix entries.

### 4.3 Robust Huber Loss

Incorrect feature correspondences can introduce large reprojection errors.

The PyTorch implementation supports Huber loss to reduce the influence of outlier observations during optimization.

### 4.4 Schur Complement Optimization

The normal equations are partitioned into camera and landmark variables:

\[
\begin{bmatrix}
U&W\\
W^T&V
\end{bmatrix}
\begin{bmatrix}
\delta_c\\
\delta_p
\end{bmatrix}
=
-\begin{bmatrix}
g_c\\
g_p
\end{bmatrix}
\]

Here, \(U\), \(V\), and \(W\) represent the camera, landmark, and camera-landmark blocks.

Eliminating the landmark updates gives the reduced camera system:

\[
(U-WV^{-1}W^T)\delta_c
=
-g_c+WV^{-1}g_p
\]

The landmark updates are subsequently recovered through back-substitution.

This exploits the block structure of bundle adjustment and reduces the dimensionality of the primary linear system.

### 4.5 Gauge Fixing

The first camera is fixed to remove the global rigid transformation ambiguity.

---

## 5. Experimental Results

### 5.1 Real-World Multi-view Reconstruction

Evaluated the SciPy bundle adjustment implementation on six real image datasets.

**Experimental configuration:**

- SIFT feature extraction at half image resolution.
- Up to 4,000 features per image.
- Single CPU core.
- Reprojection RMSE measured before and after bundle adjustment.

| Dataset | Cameras | 3D Points | RMSE Before (px) | RMSE After (px) | Time (s) |
|---|---:|---:|---:|---:|---:|
| GustavIIAdolf | 57 | 18,781 | 0.858 | 0.444 | 69 |
| Herz-Jesus-P8 | 8 | 3,755 | 0.633 | 0.358 | 9 |
| castle-P19 | 19 | 6,861 | 0.566 | 0.353 | 25 |
| castle-P30 | 30 | 13,015 | 0.562 | 0.335 | 35 |
| entry-P10 | 10 | 5,193 | 0.500 | 0.271 | 14 |
| fountain-P11 | 11 | 6,331 | 0.569 | 0.259 | 13 |

Bundle adjustment reduced reprojection RMSE across all six evaluated datasets.

**Evaluation note:** Reprojection RMSE measures image-space consistency and should not be interpreted as absolute 3D reconstruction accuracy. The benchmark values use the evaluation implementation included in this repository.

### 5.2 Synthetic Ground-Truth Evaluation

Evaluated camera pose estimation using synthetic scenes containing:

- 8 cameras.
- 200 3D landmarks.
- Multiple image noise levels.
- Controlled outlier observations.
- Median results across five random seeds.

| Noise (px) | Outliers | Method | Rotation Error (°) | Centre Error |
|---|---:|---|---:|---:|
| 0.5 | 0% | Initial Estimate | 0.824 | 0.0771 |
| 0.5 | 0% | SciPy (L2) | 0.020 | 0.0026 |
| 1.0 | 0% | SciPy (L2) | 0.040 | 0.0052 |
| 0.5 | 5% | SciPy (L2) | 0.163 | 0.0251 |

The experiments demonstrate how measurement noise and incorrect correspondences affect camera pose estimation.

The custom PyTorch solver additionally supports Huber robust loss to improve resistance to outlier observations.

Run the synthetic experiment to reproduce the results and compare both optimization implementations.

---

## 6. Installation and Setup

### Prerequisites

- Python 3.10+
- NumPy
- SciPy
- OpenCV
- PyTorch
- pytest

### Clone the Repository

```bash
git clone https://github.com/devloperdevesh/sfm-bundle-adjustment-pytorch.git

cd sfm-bundle-adjustment-pytorch
```

### Install Dependencies

```bash
pip install -r requirements.txt

pip install pytest torch
```

### Run Tests

```bash
pytest -q
```

---

## 7. Running Experiments

### Synthetic Optimization Experiments

```bash
python -m experiments.synthetic
```

This experiment evaluates camera pose recovery against synthetic ground truth and compares the SciPy and PyTorch optimization implementations.

### Run Multi-view Reconstruction

Place the required image folders from the upstream dataset inside the corresponding `data/` directory.

Camera intrinsic matrices are already provided in the repository.

```bash
python run.py data/fountain-P11 --ba torch
```

The reconstructed sparse point cloud is exported as:

```text
results/fountain-P11.ply
```

### Run Real Dataset Benchmarks

```bash
python benchmark.py
```

---

## 8. Repository Structure

```text
sfm-bundle-adjustment-pytorch/
│
├── .github/
│   └── workflows/
│       └── test.yml
│
├── data/
│   ├── GustavIIAdolf/
│   ├── Herz-Jesus-P8/
│   ├── castle-P19/
│   ├── castle-P30/
│   ├── entry-P10/
│   └── fountain-P11/
│
├── experiments/
│   └── synthetic.py
│
├── mvrecon/
│   ├── geometry.py
│   ├── pipeline.py
│   ├── bundle.py
│   ├── bundle_torch.py
│   └── evaluate.py
│
├── tests/
│   ├── test_bundle_torch.py
│   ├── test_evaluate.py
│   └── test_geometry.py
│
├── upstream/
│   └── sfm.py
│
├── benchmark.py
├── run.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

### Module Responsibilities

| Module | Description |
|---|---|
| `geometry.py` | Camera projection, triangulation, and geometric filtering |
| `pipeline.py` | Feature matching, incremental registration, and PLY export |
| `bundle.py` | SciPy sparse bundle adjustment |
| `bundle_torch.py` | Custom PyTorch LM solver with Schur complement |
| `evaluate.py` | Similarity alignment and camera pose evaluation |
| `experiments/` | Synthetic experiments and benchmark evaluation |
| `tests/` | Automated geometry and optimization tests |

---

## 9. Testing and Reproducibility

The repository includes automated tests for:

- Camera geometry and projection.
- 3D triangulation.
- Bundle adjustment.
- Optimization evaluation.
- Analytical Jacobian validation against finite differences.

Execute the complete test suite:

```bash
pytest -q
```

---

## 10. Limitations and Future Work

### Current Limitations

- Feature matching is currently restricted to neighbouring images; loop closure is not implemented.
- The current Schur solver stores the camera-landmark coupling block densely.
- Lens distortion correction is not implemented.
- Dense reconstruction is outside the current implementation.
- Absolute reconstruction accuracy has not yet been evaluated against surveyed real-world scans.

### Potential Research Directions

- Sparse Schur complement optimization for larger scenes.
- Loop closure and global multi-view consistency.
- Dense point cloud reconstruction.
- Camera calibration and lens distortion correction.
- Semantic 3D scene understanding.
- Integration with multimodal spatial perception systems.

---

## 11. Attribution

This project builds upon the original implementation:

[Abhishek-Aditya-bs/MultiView-3D-Reconstruction](https://github.com/Abhishek-Aditya-bs/MultiView-3D-Reconstruction)

The upstream project is licensed under MIT (Copyright 2022 Abhishek Aditya BS). The original script is preserved in `upstream/sfm.py`.

The reconstruction pipeline extensions, bundle adjustment implementations, tests, and experiments are developed by **Devesh Chauhan (@devloperdevesh)** with AI assistance.

---

## 12. Author

**Devesh Chauhan**

- GitHub: https://github.com/devloperdevesh
- LinkedIn: https://www.linkedin.com/in/devesh-chauhan-6b5691308/
- LeetCode: https://leetcode.com/u/devloperdevesh/

**Technical Interests:** Machine Learning, 3D Computer Vision, Multi-view Geometry, PyTorch, Geometric Optimization, and Spatial Intelligence.

**Project Repository:** https://github.com/devloperdevesh/sfm-bundle-adjustment-pytorch
