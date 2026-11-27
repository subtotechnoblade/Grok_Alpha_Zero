"""Seed-averaged validation results joined with interleaved TensorRT speed.

    python -m Arch_AB.report
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results"


def main():
    runs = defaultdict(list)
    for line in open(ROOT / "train.jsonl"):
        r = json.loads(line)
        runs[r["name"]].append(r)
    speed = {}
    for line in open(ROOT / "speed_interleaved.jsonl"):
        r = json.loads(line)
        speed[r["name"].removesuffix("_u8in") if r["name"].endswith("_u8in") else r["name"] + "_fp32in"] = r

    base = runs["base_5x128"]
    base_policy = np.mean([r["best_policy"] for r in base])
    base_value = np.mean([r["best_value"] for r in base])
    print(f"{'name':<14}{'n':>2}  {'policy':>15}  {'d_pol':>7}  {'value':>15}  {'d_val':>7}  {'top1':>6}  "
          f"{'params':>9}  {'spd192':>6}  {'spd64':>6}  {'spd8':>6}")
    rows = []
    for name, rs in runs.items():
        p = np.array([r["best_policy"] for r in rs])
        v = np.array([r["best_value"] for r in rs])
        t = np.array([r["best_top1"] for r in rs])
        s = speed.get(name, {})
        rows.append((p.mean(), name, len(rs), p, v, t, rs[0]["params"], s))
    for _, name, n, p, v, t, params, s in sorted(rows):
        print(f"{name:<14}{n:>2}  {p.mean():.4f} ± {p.std(ddof=1) if n > 1 else 0:.4f}  {p.mean() - base_policy:+.4f}  "
              f"{v.mean():.4f} ± {v.std(ddof=1) if n > 1 else 0:.4f}  {v.mean() - base_value:+.4f}  {t.mean():.4f}  "
              f"{params:>9,}  {s.get('vs_ref_192', float('nan')):>6.3f}  {s.get('vs_ref_64', float('nan')):>6.3f}  "
              f"{s.get('vs_ref_8', float('nan')):>6.3f}")


if __name__ == "__main__":
    main()
