import cv2
import numpy as np

from mvrecon.evaluate import pose_errors


def test_error_is_zero_under_similarity_transform():
    rng = np.random.default_rng(0)
    truth = [np.column_stack([cv2.Rodrigues(rng.normal(0, 0.3, 3))[0], rng.normal(0, 1, 3)])
             for _ in range(6)]
    Q = cv2.Rodrigues(np.array([0.2, -0.4, 0.1]))[0]
    s, shift = 2.5, np.array([1.0, 2.0, 3.0])
    moved = []
    for P in truth:
        C = s * Q @ (-P[:, :3].T @ P[:, 3]) + shift
        R = P[:, :3] @ Q.T
        moved.append(np.column_stack([R, -R @ C]))
    rot, ate = pose_errors(moved, truth)
    assert rot < 1e-5 and ate < 1e-8
