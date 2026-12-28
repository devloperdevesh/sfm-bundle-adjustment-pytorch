"""Bundle adjustment in PyTorch: Levenberg-Marquardt, analytic Jacobians, Schur complement.

State: rotations R_i, translations t_i, points X_j. Intrinsics stay fixed.
Camera 0 is held fixed. Scale stays free; LM damping keeps the system solvable.
Rotation update is a left perturbation: R <- exp([w]x) R.
"""
import numpy as np
import torch


def skew(v):
    """(N,3) vectors to (N,3,3) cross-product matrices."""
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3)


def so3_exp(w):
    """Rodrigues formula, stable near zero because it uses sinc."""
    theta = torch.linalg.norm(w, dim=1)[:, None, None]
    K = skew(w)
    A = torch.sinc(theta / torch.pi)                # sin(t) / t
    B = 0.5 * torch.sinc(theta / (2 * torch.pi)) ** 2  # (1 - cos(t)) / t^2
    return torch.eye(3, dtype=w.dtype, device=w.device) + A * K + B * K @ K


def residuals_and_jacobians(R, t, X, cam, pt, obs, K):
    """Residuals (M,2), d r / d camera (M,2,6) and d r / d point (M,2,3)."""
    RX = torch.einsum("mij,mj->mi", R[cam], X[pt])
    Xc = RX + t[cam]
    x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    fx, s, cx, fy, cy = K[0, 0], K[0, 1], K[0, 2], K[1, 1], K[1, 2]
    r = torch.stack([(fx * x + s * y) / z + cx, (fy * y) / z + cy], 1) - obs
    o = torch.zeros_like(z)
    J_proj = torch.stack([fx / z, s / z, -(fx * x + s * y) / z**2,
                          o, fy / z, -fy * y / z**2], 1).reshape(-1, 2, 3)
    J_cam = torch.cat([-J_proj @ skew(RX), J_proj], 2)
    return r, J_cam, J_proj @ R[cam]


def robust(r, huber):
    """Total cost and IRLS weights. huber=None gives plain least squares."""
    n = torch.linalg.norm(r, dim=1)
    if huber is None:
        return 0.5 * (n**2).sum(), torch.ones_like(n)
    inside = n <= huber
    cost = torch.where(inside, 0.5 * n**2, huber * (n - 0.5 * huber)).sum()
    w = torch.where(inside, torch.ones_like(n), huber / torch.clamp(n, min=1e-12))
    return cost, w


def _accumulate(index, values, size):
    out = torch.zeros((size,) + values.shape[1:], dtype=values.dtype, device=values.device)
    return out.index_add_(0, index, values)


def _solve(J_cam, J_pt, r, w, cam, pt, n_cam, n_pt, lam):
    """One damped Gauss-Newton step. Points are eliminated with the Schur complement."""
    Jcw = J_cam * w[:, None, None]
    Jpw = J_pt * w[:, None, None]
    U = _accumulate(cam, Jcw.transpose(1, 2) @ J_cam, n_cam)
    V = _accumulate(pt, Jpw.transpose(1, 2) @ J_pt, n_pt)
    g_c = _accumulate(cam, torch.einsum("mki,mk->mi", Jcw, r), n_cam)
    g_p = _accumulate(pt, torch.einsum("mki,mk->mi", Jpw, r), n_pt)
    W = _accumulate(cam * n_pt + pt, Jcw.transpose(1, 2) @ J_pt, n_cam * n_pt)
    W = W.reshape(n_cam, n_pt, 6, 3)

    I6 = torch.eye(6, dtype=r.dtype, device=r.device)
    I3 = torch.eye(3, dtype=r.dtype, device=r.device)
    U = U + lam * U * I6 + 1e-9 * I6
    V_inv = torch.linalg.inv(V + lam * V * I3 + 1e-9 * I3)

    # Drop camera 0 (gauge anchor).
    U, W, g_c = U[1:], W[1:], g_c[1:]
    m = n_cam - 1
    Y = torch.einsum("inab,nbc->inac", W, V_inv)
    flat = lambda A: A.permute(0, 2, 1, 3).reshape(6 * m, 3 * n_pt)
    S = -flat(Y) @ flat(W).T
    for i in range(m):
        S[6 * i:6 * i + 6, 6 * i:6 * i + 6] += U[i]
    rhs = -(g_c - torch.einsum("inab,nb->ia", Y, g_p)).reshape(-1)
    dc = torch.linalg.solve(S, rhs).reshape(m, 6)
    dp = -torch.einsum("nab,nb->na", V_inv, g_p + torch.einsum("inab,ia->nb", W, dc))
    return torch.cat([torch.zeros_like(dc[:1]), dc]), dp


def bundle_adjust_torch(poses, points, cam_idx, pt_idx, observed, K,
                        iters=20, huber=None, device="cpu"):
    """Same interface as the SciPy `bundle_adjust`: NumPy in, (poses, points) out."""
    def f(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)

    P = f(np.stack(poses))
    R, t, X = P[:, :, :3], P[:, :, 3], f(points)
    obs, K = f(observed), f(K)
    cam = torch.as_tensor(np.asarray(cam_idx), dtype=torch.long, device=device)
    pt = torch.as_tensor(np.asarray(pt_idx), dtype=torch.long, device=device)

    lam = 1e-3
    r, J_cam, J_pt = residuals_and_jacobians(R, t, X, cam, pt, obs, K)
    cost, w = robust(r, huber)
    for _ in range(iters):
        dc, dp = _solve(J_cam, J_pt, r, w, cam, pt, len(R), len(X), lam)
        R_new, t_new, X_new = so3_exp(dc[:, :3]) @ R, t + dc[:, 3:], X + dp
        new = residuals_and_jacobians(R_new, t_new, X_new, cam, pt, obs, K)
        new_cost, new_w = robust(new[0], huber)
        if new_cost < cost:
            converged = (cost - new_cost) < 1e-6 * cost
            R, t, X, (r, J_cam, J_pt), cost, w = R_new, t_new, X_new, new, new_cost, new_w
            lam = max(lam / 10, 1e-7)
            if converged:
                break
        else:
            lam *= 10
            if lam > 1e7:
                break
    out = torch.cat([R, t[:, :, None]], 2).cpu().numpy()
    return list(out), X.cpu().numpy()
