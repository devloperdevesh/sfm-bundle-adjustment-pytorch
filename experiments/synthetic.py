"""Controlled experiment: how does BA behave under pixel noise and wrong matches?

python -m experiments.synthetic
"""
import time

import cv2
import numpy as np

from mvrecon.bundle import bundle_adjust
from mvrecon.evaluate import pose_errors

try:
    from mvrecon.bundle_torch import bundle_adjust_torch
except ImportError:
    bundle_adjust_torch = None

K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])


def make_problem(noise, outliers, seed, n_cam=8, n_pts=200):
    rng = np.random.default_rng(seed)
    X = rng.uniform([-3, -2, 6], [3, 2, 10], (n_pts, 3))
    poses = [np.column_stack([cv2.Rodrigues(np.array([0, -0.04 * i, 0]))[0], [-0.4 * i, 0, 0]])
             for i in range(n_cam)]
    cam = np.repeat(np.arange(n_cam), n_pts)
    pt = np.tile(np.arange(n_pts), n_cam)
    uv = np.vstack([(X @ P[:, :3].T + P[:, 3]) @ K.T for P in poses])
    obs = uv[:, :2] / uv[:, 2:] + rng.normal(0, noise, (len(cam), 2))
    bad = rng.random(len(cam)) < outliers
    obs[bad] += rng.uniform(-30, 30, (bad.sum(), 2))
    init = [poses[0]] + [
        np.column_stack([cv2.Rodrigues(rng.normal(0, 0.01, 3))[0] @ P[:, :3],
                         P[:, 3] + rng.normal(0, 0.05, 3)]) for P in poses[1:]]
    return poses, init, X + rng.normal(0, 0.1, X.shape), cam, pt, obs


def main(seeds=5):
    methods = {"initial": None,
               "SciPy (L2)": lambda *a: bundle_adjust(*a, max_nfev=50)}
    if bundle_adjust_torch:
        methods["PyTorch LM (L2)"] = lambda *a: bundle_adjust_torch(*a)
        methods["PyTorch LM (Huber)"] = lambda *a: bundle_adjust_torch(*a, huber=1.5, iters=50)
    else:
        print("torch not installed: skipping PyTorch rows")

    print("| noise (px) | outliers | method | rotation err (deg) | centre err | time (s) |")
    print("|---|---|---|---|---|---|")
    for noise, outliers in [(0.5, 0.0), (1.0, 0.0), (0.5, 0.05)]:
        for name, solve in methods.items():
            rows = []
            for seed in range(seeds):
                truth, init, X0, cam, pt, obs = make_problem(noise, outliers, seed)
                start = time.time()
                est = solve(init, X0, cam, pt, obs, K)[0] if solve else init
                rows.append((*pose_errors(est, truth), time.time() - start))
            rot, ate, sec = np.median(rows, axis=0)
            print(f"| {noise} | {outliers:.0%} | {name} | {rot:.4f} | {ate:.4f} | {sec:.2f} |",
                  flush=True)


if __name__ == "__main__":
    main()
