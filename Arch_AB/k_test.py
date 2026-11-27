"""Self-play throughput at different leaves_per_batch (k), same network, same position budget.

    python -m Arch_AB.k_test 16 32 64 [--positions 8000] [--workers 24]
"""
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py as h5

from Arch_AB.speed import RESULTS
from Build_Tensorrt import cache_tensorrt
from Quoridor import config as qc
from Quoridor.game import Quoridor
from Self_Play import run_self_play
from pipeline import Make_Dataset_File

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Quoridor" / "Grok_Zero_Train" / "1" / "model.onnx"


def run(k, positions, workers):
    folder = ROOT / "k_test" / f"k{k}_w{workers}" / "Grok_Zero_Train" / "1"
    shutil.rmtree(folder.parent.parent, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copy(SOURCE, folder / "model.onnx")
    train_config = qc.train_config.replace(leaves_per_batch=k, positions_per_generation=positions, num_workers=workers)
    configs = (qc.build_config, train_config, qc.optimizer_config)
    p = mp.Process(target=cache_tensorrt, args=(Quoridor, configs, folder.as_posix()))
    p.start()
    p.join()
    Make_Dataset_File(folder.as_posix())
    gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                           stdout=subprocess.PIPE, text=True)
    s = time.perf_counter()
    run_self_play(Quoridor, configs, folder.as_posix())
    seconds = time.perf_counter() - s
    gpu.terminate()
    samples = [int(x) for x in gpu.communicate()[0].split() if x.isdigit()]
    with h5.File(folder / "Self_Play_Data.h5") as f:
        stats = f["game_stats"][:]
    row = dict(k=k, workers=workers, positions=int(stats[1]), games=int(stats[2]), seconds=round(seconds, 1),
               positions_per_s=round(stats[1] / seconds, 1), avg_moves=round(stats[1] / max(stats[2], 1), 1),
               draws=int(stats[4]), gpu_util=round(sum(samples) / max(len(samples), 1), 1))
    print(json.dumps(row), flush=True)
    with open(RESULTS.parent / "k_test.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    positions = int(sys.argv[sys.argv.index("--positions") + 1]) if "--positions" in sys.argv else 8000
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 24
    ks = [int(a) for a in sys.argv[1:] if a.isdigit() and a not in (str(positions), str(workers))]
    for k in ks:
        run(k, positions, workers)
