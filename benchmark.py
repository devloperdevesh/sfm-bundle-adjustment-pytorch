"""Run every dataset under data/ and print a results table."""
import time
from pathlib import Path

from mvrecon.pipeline import reconstruct, refine

print("| dataset | cameras | points | RMSE before BA (px) | RMSE after BA (px) | time (s) |")
print("|---|---|---|---|---|---|")
for d in sorted(Path("data").iterdir()):
    if not any(p.suffix.lower() == ".jpg" for p in d.iterdir()):
        continue
    start = time.time()
    rec = reconstruct(d)
    before = rec.rmse()
    after = refine(rec).rmse()
    print(f"| {d.name} | {len(rec.poses)}/{rec.n_images} | {len(rec.points)} | {before:.3f} "
          f"| {after:.3f} | {time.time() - start:.0f} |", flush=True)
