"""Sparse bundle adjustment over all cameras and points. Intrinsics stay fixed."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def _rotate(points, rvecs):
    """Vectorised Rodrigues rotation."""
    theta = np.linalg.norm(rvecs, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        axis = np.nan_to_num(rvecs / theta)
    dot = np.sum(points * axis, axis=1, keepdims=True)
    return (np.cos(theta) * points + np.sin(theta) * np.cross(axis, points)
            + (1 - np.cos(theta)) * dot * axis)


def bundle_adjust(poses, points, cam_idx, pt_idx, observed, K, max_nfev=30):
    """Refine poses and points. The first camera is held fixed to anchor the frame.

    Observation i says camera cam_idx[i] saw point pt_idx[i] at observed[i].
    Returns (poses, points). Overall scale stays free, as in any monocular SfM.
    """
    n_cam, n_obs = len(poses), len(observed)
    cams = np.array([np.r_[cv2.Rodrigues(P[:, :3])[0].ravel(), P[:, 3]] for P in poses])
    first = cams[0].copy()
    x0 = np.r_[cams[1:].ravel(), points.ravel()]
    split = 6 * (n_cam - 1)

    def unpack(x):
        return np.vstack([first, x[:split].reshape(-1, 6)]), x[split:].reshape(-1, 3)

    def residuals(x):
        c, X = unpack(x)
        cam = _rotate(X[pt_idx], c[cam_idx, :3]) + c[cam_idx, 3:]
        uv = cam @ K.T
        return (uv[:, :2] / uv[:, 2:3] - observed).ravel()

    # Each residual depends on one camera (6 values) and one point (3 values).
    A = lil_matrix((2 * n_obs, len(x0)), dtype=int)
    rows = np.arange(n_obs)
    for r in (2 * rows, 2 * rows + 1):
        free = cam_idx > 0
        for k in range(6):
            A[r[free], 6 * (cam_idx[free] - 1) + k] = 1
        for k in range(3):
            A[r, split + 3 * pt_idx + k] = 1

    result = least_squares(residuals, x0, jac_sparsity=A.tocsr(), method="trf",
                           x_scale="jac",
                           ftol=1e-4, max_nfev=max_nfev)  # linear loss: outliers are filtered upstream,
    # and scipy's huber loss converged very slowly on the synthetic test
    c, X = unpack(result.x)
    return [np.column_stack([cv2.Rodrigues(p[:3])[0], p[3:]]) for p in c], X
