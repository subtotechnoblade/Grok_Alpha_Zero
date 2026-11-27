"""Fixed A/B dataset: run 1 generations 8-12, split by game exactly like the pipeline.

    python -m Arch_AB.data
"""
from pathlib import Path

import numpy as np

from Dataloader import Create_Train_Test_Split

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "tmp" / "quoridor_9x9_archive_gen0-12_noaux" / "Grok_Zero_Train"
OUT = ROOT / "data" / "run1_gen8-12.npz"


def main():
    from Arch_AB.features import wall_planes
    (train_s, train_p, train_v, train_w), (test_s, test_p, test_v, test_w) = Create_Train_Test_Split(
        str(SOURCE), num_previous_generations=4, train_percent=1.0, train_decay=0.0,
        test_percent=0.1, test_decay=0.0, dedup_average=True, max_sample_weight=32).split()
    arrays = {}
    for split, (s, p, v, w) in {"train": (train_s, train_p, train_v, train_w),
                                "test": (test_s, test_p, test_v, test_w)}.items():
        s = np.asarray(s, dtype=np.int8)
        arrays[f"{split}_states"] = s
        arrays[f"{split}_walls"] = wall_planes(s)
        arrays[f"{split}_policies"] = np.asarray(p, dtype=np.float32)
        arrays[f"{split}_values"] = np.asarray(v, dtype=np.float32).reshape(-1, 1)
        arrays[f"{split}_weights"] = np.asarray(w, dtype=np.float32)
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, **arrays)
    print({k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
