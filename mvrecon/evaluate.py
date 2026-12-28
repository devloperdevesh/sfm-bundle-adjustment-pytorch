"""Pose accuracy against ground truth, after a similarity alignment."""
import numpy as np


def centers(poses):
    return np.array([-P[:, :3].T @ P[:, 3] for P in poses])


def align(estimated, truth):
    """Similarity (s, R, t) mapping the estimated world frame onto the true one.

    R comes from the camera orientations, not only the centres: on a straight
    camera path, centres alone leave the roll about that line undetermined.
    """
    U, _, Vt = np.linalg.svd(sum(G[:, :3].T @ E[:, :3] for E, G in zip(estimated, truth)))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    C_est, C_gt = centers(estimated), centers(truth)
    a, b = (C_est - C_est.mean(0)) @ R.T, C_gt - C_gt.mean(0)
    s = np.sum(a * b) / np.sum(a * a)
    return s, R, C_gt.mean(0) - s * R @ C_est.mean(0)


def pose_errors(estimated, truth):
    """(mean rotation error in degrees, RMS camera-centre error in ground-truth units)."""
    C_est, C_gt = centers(estimated), centers(truth)
    s, R, t = align(estimated, truth)
    ate = np.sqrt(np.mean(np.sum((s * C_est @ R.T + t - C_gt) ** 2, axis=1)))
    angles = []
    for Pe, Pg in zip(estimated, truth):
        dR = Pe[:, :3] @ R.T @ Pg[:, :3].T
        angles.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    return float(np.mean(angles)), float(ate)
