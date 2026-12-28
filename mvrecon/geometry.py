"""Camera geometry. A pose is a 3x4 [R|t] matrix mapping world to camera."""
import cv2
import numpy as np


def project(points: np.ndarray, pose: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pinhole projection of (N,3) world points to (N,2) pixels."""
    cam = points @ pose[:, :3].T + pose[:, 3]
    uv = cam @ K.T
    return uv[:, :2] / uv[:, 2:3]


def reprojection_errors(points, observed, pose, K) -> np.ndarray:
    """Per-point pixel distance."""
    return np.linalg.norm(project(points, pose, K) - observed, axis=1)


def triangulate(pose_a, pose_b, pts_a, pts_b, K) -> np.ndarray:
    """Linear triangulation of matched pixels into (N,3) world points."""
    X = cv2.triangulatePoints(K @ pose_a, K @ pose_b, pts_a.T.astype(float), pts_b.T.astype(float))
    return (X[:3] / X[3]).T


def valid_points(X, pose_a, pose_b, pts_a, pts_b, K, max_error=2.0, min_angle_deg=1.0):
    """Keep points in front of both cameras, well reprojected and with enough parallax."""
    ok = np.ones(len(X), dtype=bool)
    rays = []
    for pose, pts in ((pose_a, pts_a), (pose_b, pts_b)):
        ok &= (X @ pose[2, :3] + pose[2, 3]) > 0
        ok &= reprojection_errors(X, pts, pose, K) < max_error
        ray = X - (-pose[:, :3].T @ pose[:, 3])
        rays.append(ray / np.linalg.norm(ray, axis=1, keepdims=True))
    cos = np.clip(np.sum(rays[0] * rays[1], axis=1), -1, 1)
    return ok & (np.degrees(np.arccos(cos)) > min_angle_deg)
