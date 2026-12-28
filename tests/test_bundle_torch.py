import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.synthetic import K, make_problem  # noqa: E402
from mvrecon.bundle_torch import bundle_adjust_torch, residuals_and_jacobians, so3_exp  # noqa: E402
from mvrecon.evaluate import pose_errors  # noqa: E402


def test_analytic_jacobians_match_finite_differences():
    _, init, X0, cam, pt, obs = make_problem(0.5, 0.0, seed=0, n_cam=3, n_pts=10)
    P = torch.tensor(np.stack(init))
    R, t, X = P[:, :, :3], P[:, :, 3], torch.tensor(X0)
    args = (torch.tensor(cam), torch.tensor(pt), torch.tensor(obs), torch.tensor(K))
    r, J_cam, J_pt = residuals_and_jacobians(R, t, X, *args)
    eps = 1e-6
    for k in range(6):
        d = torch.zeros(len(R), 6, dtype=torch.float64)
        d[:, k] = eps
        r2 = residuals_and_jacobians(so3_exp(d[:, :3]) @ R, t + d[:, 3:], X, *args)[0]
        torch.testing.assert_close((r2 - r) / eps, J_cam[:, :, k], atol=1e-2, rtol=1e-4)
    for k in range(3):
        d = torch.zeros_like(X)
        d[:, k] = eps
        r2 = residuals_and_jacobians(R, t, X + d, *args)[0]
        torch.testing.assert_close((r2 - r) / eps, J_pt[:, :, k], atol=1e-2, rtol=1e-4)


def test_recovers_ground_truth_poses():
    truth, init, X0, cam, pt, obs = make_problem(0.5, 0.0, seed=1)
    poses, _ = bundle_adjust_torch(init, X0, cam, pt, obs, K)
    assert pose_errors(poses, truth)[0] < 0.1


def test_huber_beats_l2_with_outliers():
    truth, init, X0, cam, pt, obs = make_problem(0.5, 0.05, seed=2)
    l2 = bundle_adjust_torch(init, X0, cam, pt, obs, K, iters=50)[0]
    hub = bundle_adjust_torch(init, X0, cam, pt, obs, K, iters=50, huber=1.5)[0]
    assert pose_errors(hub, truth)[0] < pose_errors(l2, truth)[0]
