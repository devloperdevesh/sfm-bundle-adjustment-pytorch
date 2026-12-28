"""Reconstruct one dataset: python run.py data/fountain-P11"""
import argparse
from pathlib import Path

import numpy as np

from mvrecon.pipeline import reconstruct, refine, write_ply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path, help="folder with images and K.txt")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--downscale", type=int, default=2, choices=[1, 2, 4, 8])
    ap.add_argument("--no-ba", action="store_true", help="skip bundle adjustment")
    ap.add_argument("--ba", default="scipy", choices=["scipy", "torch"], help="solver backend")
    args = ap.parse_args()

    rec = reconstruct(args.dataset, args.downscale)
    print(f"cameras={len(rec.poses)} points={len(rec.points)} observations={len(rec.observed)}")
    print(f"RMSE before BA: {rec.rmse():.3f} px")
    if not args.no_ba:
        rec = refine(rec, backend=args.ba)
        print(f"RMSE after BA:  {rec.rmse():.3f} px")
    write_ply(args.out / f"{args.dataset.name}.ply", rec.points, rec.colors)
    np.save(args.out / f"{args.dataset.name}_poses.npy", np.array(rec.poses))


if __name__ == "__main__":
    main()
