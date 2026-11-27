"""Where self play spends its time: cProfile on worker 0, GPU time and batch sizes in the inference server.

    python -m Arch_AB.profile_self_play [--generation 2] [--positions 6000]
"""
import argparse
import cProfile
import json
import pstats
import shutil
import time
from pathlib import Path

import Client_Server
import Self_Play
from Quoridor import config as qc
from Quoridor.game import Quoridor
from pipeline import Make_Dataset_File

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "profile"
RUN = ROOT / "profile_run" / "Grok_Zero_Train"

original_task = Self_Play.self_play_task
original_make_engine = Client_Server.make_engine


def profiled_task(worker_id, *args, **kwargs):
    if worker_id != 0:
        return original_task(worker_id, *args, **kwargs)
    profile = cProfile.Profile()
    start = time.perf_counter()
    profile.enable()
    try:
        return original_task(worker_id, *args, **kwargs)
    finally:
        profile.disable()
        profile.dump_stats(OUT / "worker0.prof")
        (OUT / "worker0.json").write_text(json.dumps({"wall": time.perf_counter() - start}))


def timed_make_engine(*args, **kwargs):
    engine = original_make_engine(*args, **kwargs)
    run = engine.run
    acc = {"gpu_s": 0.0, "calls": 0, "rows": 0, "start": time.perf_counter()}

    def timed_run(names, feed, run_options=None):
        s = time.perf_counter()
        out = run(names, feed, run_options)
        acc["gpu_s"] += time.perf_counter() - s
        acc["calls"] += 1
        acc["rows"] += len(next(iter(feed.values())))
        if acc["calls"] % 200 == 0:
            (OUT / "server.json").write_text(json.dumps(dict(acc, elapsed=time.perf_counter() - acc["start"])))
        return out

    engine.run = timed_run
    return engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=int, default=2)
    parser.add_argument("--positions", type=int, default=6000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(RUN.parent, ignore_errors=True)
    folder = RUN / str(args.generation)
    source = ROOT.parent / "Quoridor" / "Grok_Zero_Train" / str(args.generation)
    folder.mkdir(parents=True)
    shutil.copy(source / "model.onnx", folder / "model.onnx")
    shutil.copytree(source / "TRT_cache", folder / "TRT_cache")
    Make_Dataset_File(folder.as_posix())

    Self_Play.self_play_task = profiled_task
    Client_Server.make_engine = timed_make_engine
    configs = (qc.build_config, qc.train_config.replace(positions_per_generation=args.positions), qc.optimizer_config)
    start = time.perf_counter()
    Self_Play.run_self_play(Quoridor, configs, folder.as_posix())
    wall = time.perf_counter() - start

    import h5py
    with h5py.File(folder / "Self_Play_Data.h5") as f:
        positions, games = int(f["game_stats"][1]), int(f["game_stats"][2])
        search = f["search_stats"][:].tolist()
    server = json.loads((OUT / "server.json").read_text())
    worker_wall = json.loads((OUT / "worker0.json").read_text())["wall"]
    summary = dict(wall_s=round(wall, 1), positions=positions, games=games, positions_per_s=round(positions / wall, 1),
                   search_stats=search, server_gpu_share=round(server["gpu_s"] / server["elapsed"], 3),
                   server_mean_batch=round(server["rows"] / server["calls"], 1),
                   server_ms_per_call=round(1e3 * server["gpu_s"] / server["calls"], 3), worker0_wall_s=round(worker_wall, 1))
    print(json.dumps(summary, indent=1))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    stats = pstats.Stats(str(OUT / "worker0.prof"))
    total = worker_wall
    rows = []
    for (file, line, name), (cc, nc, tottime, cumtime, callers) in stats.stats.items():
        rows.append((cumtime, tottime, nc, f"{Path(file).name}:{name}"))
    print(f"\nworker 0: {total:.1f} s wall")
    print(f"{'cum %':>6} {'self %':>6} {'calls':>9}  function")
    for cum, tot, calls, label in sorted(rows, reverse=True)[:45]:
        print(f"{100 * cum / total:6.1f} {100 * tot / total:6.1f} {calls:9d}  {label}")
    print("\nby self time:")
    for cum, tot, calls, label in sorted(rows, key=lambda r: -r[1])[:25]:
        print(f"{100 * cum / total:6.1f} {100 * tot / total:6.1f} {calls:9d}  {label}")


if __name__ == "__main__":
    main()
