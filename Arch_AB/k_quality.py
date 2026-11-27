"""How far each leaves_per_batch drifts from a sequential (k=1) search at the same sims, on run-3 positions.

    python -m Arch_AB.k_quality [--positions 200] [--workers 8] [--generation 1]

k=1 at 400 sims is the yardstick: a k worth using should lose less than halving the sims does.
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import h5py as h5
import numpy as np

from Arch_AB.solver_bench import board_from_state

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "Quoridor" / "Grok_Zero_Train"
SETTINGS = [(1, 800), (1, 400), (16, 800), (32, 800), (64, 800)]
EPS = 1e-6


def load_positions(generation, count, seed=0):
    with h5.File(RUN / str(generation) / "Self_Play_Data.h5", "r") as f:
        n = sum(k.startswith("boards_") for k in f)
        states = np.concatenate([f[f"boards_{i}"][:] for i in range(0, n, 2)])
    walls = states[:, 0, 0, 8].astype(int) + states[:, 0, 0, 9].astype(int)
    states = states[walls > 0]
    states = states[np.unique(states.reshape(len(states), -1), axis=0, return_index=True)[1]]
    pick = np.random.default_rng(seed).permutation(len(states))[:count]
    return [board_from_state(states[i]) for i in pick]


def worker(engine, positions, out):
    import onnxruntime as rt
    from Client_Server import preload_gpu_dlls
    from MCTS import MCTS
    from Quoridor.game import Quoridor
    preload_gpu_dlls()
    dims = "9x9x20"
    providers = [("TensorrtExecutionProvider", {
        "trt_engine_cache_enable": True, "trt_dump_ep_context_model": True, "trt_builder_optimization_level": 5,
        "trt_auxiliary_streams": 0, "trt_fp16_enable": True, "trt_ep_context_file_path": f"{engine}/",
        "trt_profile_min_shapes": f"inputs:1x{dims}", "trt_profile_max_shapes": f"inputs:384x{dims}",
        "trt_profile_opt_shapes": f"inputs:384x{dims}"}), "CUDAExecutionProvider"]
    session = rt.InferenceSession(str(Path(engine) / "model_ctx.onnx"), providers=providers)
    for index, (board, player) in positions:
        row = {}
        for k, sims in SETTINGS:
            game = Quoridor()
            game.board = board.copy()
            game.next_player = player
            mcts = MCTS(game, session, c_puct_init=2.0, fpu_reduction=0.2, leaves_per_batch=k, use_dirichlet=False,
                        tau=0.0, track_draws=True)
            start = time.perf_counter()
            mcts.run(iteration_limit=sims, use_bar=False, exact=True)
            seconds = time.perf_counter() - start
            root = mcts.root
            actions = [tuple(int(x) for x in c.action_history[-1]) for c in root.children]
            visits = np.asarray(root.child_visits[:len(actions)], dtype=np.float64)
            q = float(np.sum(root.child_values[:len(actions)]) / max(visits.sum(), 1))
            row[f"{k}x{sims}"] = (dict(zip(actions, visits / visits.sum())), q, seconds)
        out.put((index, row))


def compare(rows):
    report = {}
    for k, sims in SETTINGS[1:]:
        kl, tv, top, dq = [], [], [], []
        for row in rows:
            ref, ref_q, _ = row["1x800"]
            pol, q, _ = row[f"{k}x{sims}"]
            moves = set(ref) | set(pol)
            p = np.array([ref.get(m, 0.0) for m in moves])
            r = np.array([pol.get(m, 0.0) for m in moves])
            kl.append(float(np.sum(p * (np.log(p + EPS) - np.log(r + EPS)))))
            tv.append(0.5 * float(np.abs(p - r).sum()))
            top.append(max(ref, key=ref.get) == max(pol, key=pol.get))
            dq.append(abs(q - ref_q))
        se = lambda x: round(float(np.std(x, ddof=1) / np.sqrt(len(x))), 4)
        report[f"k{k}_{sims}"] = dict(kl=round(float(np.mean(kl)), 4), kl_se=se(kl), tv=round(float(np.mean(tv)), 4),
                                      tv_se=se(tv), top1_agree=round(float(np.mean(top)), 3),
                                      q_abs_diff=round(float(np.mean(dq)), 4),
                                      search_ms=round(1e3 * float(np.mean([r[f"{k}x{sims}"][2] for r in rows])), 1))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--generation", type=int, default=1)
    args = parser.parse_args()
    positions = list(enumerate(load_positions(args.generation, args.positions)))
    engine = (RUN / str(args.generation) / "TRT_cache").as_posix()
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(engine, positions[i::args.workers], out)) for i in range(args.workers)]
    for p in procs:
        p.start()
    rows = []
    while len(rows) < len(positions):
        rows.append(out.get()[1])
        if len(rows) % 25 == 0:
            print(len(rows), json.dumps(compare(rows)), flush=True)
    for p in procs:
        p.join()
    report = dict(generation=args.generation, positions=len(rows), report=compare(rows))
    print("FINAL", json.dumps(report), flush=True)
    with open(ROOT / "results" / "k_quality.jsonl", "a") as f:
        f.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
