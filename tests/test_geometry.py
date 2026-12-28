import cv2
import numpy as np

from mvrecon.bundle import bundle_adjust
from mvrecon.geometry import project, reprojection_errors, triangulate
from mvrecon.pipeline import match, write_ply

K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])


def scene(n_cams=4, n_pts=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform([-2, -2, 6], [2, 2, 10], (n_pts, 3))
    poses = [np.column_stack([cv2.Rodrigues(np.array([0, -0.05 * i, 0]))[0], [-0.5 * i, 0, 0]])
             for i in range(n_cams)]
    return rng, X, poses


def test_triangulation_recovers_points():
    _, X, poses = scene()
    out = triangulate(poses[0], poses[1], project(X, poses[0], K), project(X, poses[1], K), K)
    np.testing.assert_allclose(out, X, atol=1e-5)


def test_bundle_adjustment_reaches_noise_level():
    rng, X, poses = scene()
    cam = np.repeat(np.arange(len(poses)), len(X))
    pt = np.tile(np.arange(len(X)), len(poses))
    obs = np.vstack([project(X, P, K) for P in poses]) + rng.normal(0, 0.3, (len(cam), 2))
    noisy_X = X + rng.normal(0, 0.05, X.shape)

    def rmse(ps, pts):
        e = [reprojection_errors(pts, obs[cam == i], P, K) for i, P in enumerate(ps)]
        return np.sqrt(np.mean(np.square(e)))

    new_poses, new_X = bundle_adjust(poses, noisy_X, cam, pt, obs, K, max_nfev=50)
    assert rmse(poses, noisy_X) > 3
    assert rmse(new_poses, new_X) < 0.5
    np.testing.assert_allclose(new_poses[0], poses[0], atol=1e-9)


def test_matches_are_one_to_one():
    b = np.random.default_rng(1).random((20, 128)).astype(np.float32)
    pairs = match(np.vstack([b, b[:5]]), b)
    assert len(set(pairs[:, 1])) == len(pairs)


def test_ply_header_has_no_indent(tmp_path):
    write_ply(tmp_path / "a.ply", np.zeros((2, 3)), np.zeros((2, 3)))
    lines = (tmp_path / "a.ply").read_text().splitlines()
    assert lines[:2] == ["ply", "format ascii 1.0"]
    assert all(line == line.strip() for line in lines)
