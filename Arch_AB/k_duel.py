"""Same network, same sims, leaves_per_batch A vs B. Colours alternate per game.

    python -m Arch_AB.k_duel [--a 16] [--b 8] [--minutes 6.5] [--workers 10]
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from Arch_AB.speed import RESULTS

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "k_test" / "k16" / "Grok_Zero_Train" / "4" / "TRT_cache"
SIMS = 800
EXPLORE_PLIES = 6
MAX_MOVES = 200


def providers(max_batch):
    dims = "9x9x14"
    return [("TensorrtExecutionProvider", {
        "trt_engine_cache_enable": True, "trt_dump_ep_context_model": True,
        "trt_builder_optimization_level": 5, "trt_auxiliary_streams": 0, "trt_fp16_enable": True,
        "trt_ep_context_file_path": f"{ENGINE}/",
        "trt_profile_min_shapes": f"inputs:1x{dims}", "trt_profile_max_shapes": f"inputs:{max_batch}x{dims}",
        "trt_profile_opt_shapes": f"inputs:{max_batch}x{dims}"}), "CUDAExecutionProvider"]


def worker(worker_id, args, deadline, next_game, results):
    import onnxruntime as rt
    from MCTS import MCTS
    from Quoridor.game import Quoridor
    np.random.seed(1000 + worker_id)
    session = rt.InferenceSession(str(ENGINE / "model_ctx.onnx"), providers=providers(384))
    while time.time() < deadline:
        with next_game.get_lock():
            game_id = next_game.value
            next_game.value += 1
        a_player = -1 if game_id % 2 == 0 else 1
        game = Quoridor()
        winner = -2
        while winner == -2 and len(game.action_history) < MAX_MOVES:
            k = args.a if game.next_player == a_player else args.b
            explore = len(game.action_history) < EXPLORE_PLIES
            mcts = MCTS(game, session, c_puct_init=2.0, fpu_reduction=0.2, virtual_loss=1.0, leaves_per_batch=k,
                        use_dirichlet=False, tau=1.0 if explore else 0.0, fast_find_win=False)
            action, _ = mcts.run(iteration_limit=SIMS, use_bar=False)
            game.do_action(action)
            winner = game.check_win()
        score = 0.5 if winner == -2 else float(winner == a_player)
        results.put(dict(game=game_id, a_player=a_player, moves=len(game.action_history), a_score=score))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=int, default=16)
    parser.add_argument("--b", type=int, default=8)
    parser.add_argument("--minutes", type=float, default=6.5)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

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
            g = games[-1]
            print(json.dumps(g), flush=True)
        except Exception:
            pass
    scores = np.array([g["a_score"] for g in games])
    as_black = [g["a_score"] for g in games if g["a_player"] == -1]
    as_white = [g["a_score"] for g in games if g["a_player"] == 1]
    se = scores.std(ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else float("nan")
    summary = dict(a=args.a, b=args.b, sims=SIMS, games=len(games), a_score=round(float(scores.mean()), 3),
                   se=round(float(se), 3), a_black=round(float(np.mean(as_black)), 3) if as_black else None,
                   a_white=round(float(np.mean(as_white)), 3) if as_white else None,
                   draws=int((scores == 0.5).sum()), avg_moves=round(float(np.mean([g["moves"] for g in games])), 1))
    print("SUMMARY", json.dumps(summary), flush=True)
    with open(RESULTS.parent / "k_duel.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
