"""Incremental SfM over an ordered image sequence."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .bundle import bundle_adjust
from .geometry import reprojection_errors, triangulate, valid_points


@dataclass
class Reconstruction:
    poses: list
    points: np.ndarray
    colors: np.ndarray
    cam_idx: np.ndarray
    pt_idx: np.ndarray
    observed: np.ndarray
    K: np.ndarray
    n_images: int

    def rmse(self) -> float:
        """Root-mean-square reprojection error in pixels over every observation."""
        sq = []
        for i, pose in enumerate(self.poses):
            m = self.cam_idx == i
            sq.append(reprojection_errors(self.points[self.pt_idx[m]], self.observed[m], pose, self.K) ** 2)
        return float(np.sqrt(np.concatenate(sq).mean()))


def match(desc_a, desc_b, ratio=0.7):
    """Ratio-test matches as (M,2) keypoint indices, one-to-one."""
    best = {}
    for pair in cv2.BFMatcher().knnMatch(desc_a, desc_b, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            m = pair[0]
            if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
                best[m.trainIdx] = m
    return np.array([(m.queryIdx, m.trainIdx) for m in best.values()], dtype=int).reshape(-1, 2)


def load_dataset(folder, downscale=2):
    folder = Path(folder)
    K = np.loadtxt(folder / "K.txt")
    K[:2] /= downscale
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) < 2:
        raise ValueError(f"need at least 2 images in {folder}")
    return K, paths


def reconstruct(folder, downscale=2, max_features=4000) -> Reconstruction:
    """Build cameras and a sparse cloud. Images must be in capture order."""
    if downscale not in (1, 2, 4, 8):
        raise ValueError("downscale must be 1, 2, 4 or 8")
    K, paths = load_dataset(folder, downscale)
    sift = cv2.SIFT_create(nfeatures=max_features)

    def features(path):
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"cannot read {path}")
        for _ in range(int(np.log2(downscale))):
            img = cv2.pyrDown(img)
        kp, desc = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        xy = np.array([k.pt for k in kp])
        px = np.clip(np.round(xy).astype(int), 0, [img.shape[1] - 1, img.shape[0] - 1])
        return xy, desc, img[px[:, 1], px[:, 0], ::-1]

    points, colors, obs = [], [], []  # obs rows: (camera, point, x, y)

    def add_new(i, pose_i, pose_j, fi, fj, pairs, tracks_i, tracks_j):
        """Triangulate matches between cameras i and i+1 and start new tracks."""
        if not len(pairs):
            return
        a, b = fi[0][pairs[:, 0]], fj[0][pairs[:, 1]]
        X = triangulate(pose_i, pose_j, a, b, K)
        for n in np.flatnonzero(valid_points(X, pose_i, pose_j, a, b, K)):
            qa, qb = pairs[n]
            pid = len(points)
            points.append(X[n])
            colors.append(fj[2][qb])
            tracks_i[qa] = tracks_j[qb] = pid
            obs.append((i, pid, *a[n]))
            obs.append((i + 1, pid, *b[n]))

    # Two-view initialisation from the essential matrix.
    f0, f1 = features(paths[0]), features(paths[1])
    pairs = match(f0[1], f1[1])
    a, b = f0[0][pairs[:, 0]], f1[0][pairs[:, 1]]
    E, mask = cv2.findEssentialMat(a, b, K, method=cv2.RANSAC, prob=0.999, threshold=0.4)
    keep = mask.ravel() > 0
    _, R, t, _ = cv2.recoverPose(E, a[keep], b[keep], K)
    poses = [np.eye(3, 4), np.column_stack([R, t])]
    tracks_prev, tracks_cur = {}, {}
    add_new(0, poses[0], poses[1], f0, f1, pairs[keep], tracks_prev, tracks_cur)

    prev = f1
    for i in range(2, len(paths)):
        cur = features(paths[i])
        pairs = match(prev[1], cur[1])
        known = np.array([q in tracks_cur for q, _ in pairs], dtype=bool)
        if known.sum() < 6:
            print(f"stopping at {paths[i].name}: only {known.sum()} 2D-3D matches")
            break
        ids = np.array([tracks_cur[q] for q, _ in pairs[known]])
        pts2d = cur[0][pairs[known, 1]]
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            np.array(points)[ids], pts2d, K, None, reprojectionError=4.0,
            iterationsCount=500, confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inliers is None or len(inliers) < 6:
            print(f"stopping at {paths[i].name}: pose estimation failed")
            break
        poses.append(np.column_stack([cv2.Rodrigues(rvec)[0], tvec.ravel()]))
        tracks_next = {}
        for n in inliers.ravel():
            q = pairs[known][n, 1]
            tracks_next[q] = ids[n]
            obs.append((i, ids[n], *cur[0][q]))
        add_new(i - 1, poses[i - 1], poses[i], prev, cur, pairs[~known], tracks_cur, tracks_next)
        prev, tracks_cur = cur, tracks_next

    obs = np.array(obs)
    return Reconstruction(poses, np.array(points), np.array(colors), obs[:, 0].astype(int),
                          obs[:, 1].astype(int), obs[:, 2:], K, len(paths))


def refine(rec: Reconstruction, max_nfev=30, backend="scipy") -> Reconstruction:
    args = (rec.poses, rec.points, rec.cam_idx, rec.pt_idx, rec.observed, rec.K)
    if backend == "torch":
        from .bundle_torch import bundle_adjust_torch  # optional dependency
        poses, points = bundle_adjust_torch(*args, huber=1.5)
    else:
        poses, points = bundle_adjust(*args, max_nfev)
    return Reconstruction(poses, points, rec.colors, rec.cam_idx, rec.pt_idx,
                          rec.observed, rec.K, rec.n_images)


def write_ply(path, points, colors):
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.hstack([points, colors]), fmt="%.6f %.6f %.6f %d %d %d",
               header=header, comments="")
