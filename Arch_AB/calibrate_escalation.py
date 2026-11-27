"""Distribution of the escalation signals on cheap searches, from games played the way self play plays cheap moves.

    python -m Arch_AB.calibrate_escalation Quoridor/Grok_Zero_Train/2/model.onnx [--games 120] [--workers 6]
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CHEAP_SIMS = 128
EXPLORE_PLIES = 8


def worker(args, seed, out):
    import onnxruntime as rt
    from Client_Server import preload_gpu_dlls
    from MCTS import MCTS
    from Playout_Cap import policy_surprise, prior_disagreement, value_gap
    from Quoridor.game import Quoridor
    preload_gpu_dlls()
    np.random.seed(seed)
    session = rt.InferenceSession(args.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    rows = []
    for _ in range(args.games // args.workers):
        game = Quoridor()
        while game.check_win() == -2 and len(game.action_history) < 200:
            ply = len(game.action_history)
            mcts = MCTS(game, session, c_puct_init=2.0, fpu_reduction=0.2, leaves_per_batch=16, use_dirichlet=False,
                        tau=1.0 if ply < EXPLORE_PLIES else 0.0)
            action, _ = mcts.run(iteration_limit=CHEAP_SIMS, use_bar=False, exact=True)
            root = mcts.root
            priors = mcts.root_priors()
            rows.append((ply, policy_surprise(root.child_visits, priors),
                         value_gap(root.child_visits, root.child_values, mcts.root_value()),
                         np.nan, prior_disagreement(root.child_visits, priors)))
            game.do_action(action)
    out.put(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(args, 100 + i, out)) for i in range(args.workers)]
    for p in procs:
        p.start()
    rows = np.array([r for _ in procs for r in out.get()], dtype=np.float64)
    for p in procs:
        p.join()
    ply, kl, value_gap, close, disagree = rows.T
    later = ply >= EXPLORE_PLIES
    qs = (50, 60, 70, 80, 90, 95, 99)
    report = {"positions": int(later.sum()), "games": args.games,
              "kl_percentiles": dict(zip(qs, np.round(np.percentile(kl[later], qs), 4).tolist())),
              "value_gap_percentiles": dict(zip(qs, np.round(np.percentile(value_gap[later], qs), 4).tolist())),
              "close_gap_percentiles": dict(zip(qs, np.round(np.percentile(close[later & np.isfinite(close)], qs), 4).tolist()))}
    grid = []
    for k in np.percentile(kl[later], (60, 70, 75, 80, 85, 90)):
        for v in np.percentile(value_gap[later], (60, 70, 75, 80, 85, 90)):
            rate = float(np.mean((kl[later] > k) | (value_gap[later] > v)))
            grid.append((round(float(k), 4), round(float(v), 4), round(rate, 3)))
    report["union_rates"] = grid
    report["corr_kl_value"] = round(float(np.corrcoef(kl[later], value_gap[later])[0, 1]), 3)
    print(json.dumps(report, indent=1))
    (ROOT / "results").mkdir(exist_ok=True)
    np.save(ROOT / "results" / "escalation_signals2.npy", rows)
    with open(ROOT / "results" / "escalation_calibration2.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
