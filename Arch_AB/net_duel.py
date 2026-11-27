"""Network A vs network B, same search for both. Colours alternate per game.
Run-1/2 networks (14 float planes) and run-3 networks (20 uint8 planes) can play each other: each side gets the
input it was trained on.

    python -m Arch_AB.net_duel A.onnx B.onnx [--minutes 12] [--workers 10] [--sims 800] [--k 8]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "net_duel.jsonl"
EXPLORE_PLIES = 6
MAX_MOVES = 200


def providers(cache_dir, max_batch, dims):
    return [("TensorrtExecutionProvider", {
        "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache_dir), "trt_fp16_enable": True,
        "trt_builder_optimization_level": 5, "trt_auxiliary_streams": 0,
        "trt_profile_min_shapes": f"inputs:1x{dims}", "trt_profile_max_shapes": f"inputs:{max_batch}x{dims}",
        "trt_profile_opt_shapes": f"inputs:{max_batch}x{dims}"}), "CUDAExecutionProvider"]


class Legacy14:
    """A 14-plane float network behind the current 20-plane uint8 input: drops the wall-impact planes and maps
    unreachable distance 127 back to the -1 it was trained on."""
    input_dtype = np.uint8

    def __init__(self, sess):
        self.sess = sess

    def run(self, output_names, input_feed, run_options=None):
        x = input_feed["inputs"][..., :14].astype(np.float32)
        dist = x[..., 10:12]
        dist[dist == 127] = -1
        return self.sess.run(["policy", "value"], {"inputs": x})


def load(path, k):
    import onnx
    import onnxruntime as rt
    from Client_Server import preload_gpu_dlls
    preload_gpu_dlls()
    planes = onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim[-1].dim_value
    path = Path(path).resolve()
    tag = hashlib.sha1(f"{path}:{path.stat().st_mtime_ns}".encode()).hexdigest()[:12]
    cache = ROOT / "duel_cache" / tag
    cache.mkdir(parents=True, exist_ok=True)
    sess = rt.InferenceSession(str(path), providers=providers(cache, k, f"9x9x{planes}"))
    return Legacy14(sess) if planes == 14 else sess


def worker(worker_id, args, deadline, next_game, results):
    from MCTS import MCTS
    from Quoridor.game import Quoridor
    np.random.seed(1000 + worker_id)
    sessions = {"a": load(args.a, args.k), "b": load(args.b, args.k)}
    while time.time() < deadline:
        with next_game.get_lock():
            game_id = next_game.value
            next_game.value += 1
        a_player = -1 if game_id % 2 == 0 else 1
        game = Quoridor()
        winner = -2
        while winner == -2 and len(game.action_history) < MAX_MOVES:
            side = "a" if game.next_player == a_player else "b"
            explore = len(game.action_history) < EXPLORE_PLIES
            mcts = MCTS(game, sessions[side], c_puct_init=2.0, fpu_reduction=0.2, virtual_loss=1.0,
                        leaves_per_batch=args.k, use_dirichlet=False, tau=1.0 if explore else 0.0,
                        fast_find_win=False)
            action, _ = mcts.run(iteration_limit=args.sims, use_bar=False)
            game.do_action(action)
            winner = game.check_win()
        score = 0.5 if winner == -2 else float(winner == a_player)
        results.put(dict(game=game_id, a_player=a_player, moves=len(game.action_history), a_score=score))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--minutes", type=float, default=12)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sims", type=int, default=800)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    for path in (args.a, args.b):
        load(path, args.k)
    ctx = mp.get_context("spawn")
    deadline = time.time() + args.minutes * 60
    next_game, results = ctx.Value("i", 0), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(i, args, deadline, next_game, results)) for i in range(args.workers)]
    for p in procs:
        p.start()
    games = []
    while any(p.is_alive() for p in procs) or not results.empty():
        try:
            games.append(results.get(timeout=1))
            print(json.dumps(games[-1]), flush=True)
        except Exception:
            pass
    scores = np.array([g["a_score"] for g in games])
    side = lambda player: [g["a_score"] for g in games if g["a_player"] == player]
    summary = dict(label=args.label, a=args.a, b=args.b, sims=args.sims, k=args.k, games=len(games),
                   a_score=round(float(scores.mean()), 3),
                   se=round(float(scores.std(ddof=1) / np.sqrt(len(scores))), 3) if len(scores) > 1 else None,
                   a_black=round(float(np.mean(side(-1))), 3) if side(-1) else None,
                   a_white=round(float(np.mean(side(1))), 3) if side(1) else None,
                   draws=int((scores == 0.5).sum()), avg_moves=round(float(np.mean([g["moves"] for g in games])), 1))
    print("SUMMARY", json.dumps(summary), flush=True)
    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
