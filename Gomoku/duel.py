"""Head to head match between two Gomoku generations.
python Gomoku/duel.py --new 16 --old 12 --games_per_opening 50 --sims 2000 --workers 6   (from the repo root, in WSL)
Each opening (H8, balanced H8 I8 I12, free from the empty board) gets its own games, colours split evenly.
The first explore_plies moves after the opening are sampled by visits among moves whose q is within explore_margin of the best."""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OPENINGS = {"H8": [(7, 7)], "balanced": [(7, 7), (8, 7), (8, 3)], "free": []}
COLS = "ABCDEFGHIJKLMNO"


def session_for(run, gen):
    import onnxruntime as rt
    path = Path(run) / str(gen) / "TRT_cache" / "model_ctx.onnx"
    if path.exists():
        providers = [("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        path = Path(run) / str(gen) / "model.onnx"
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return rt.InferenceSession(str(path), providers=providers)


def play_game(sessions, black, white, opening, sims, explore_plies, seed, explore_margin=0.1, cpuct=None):
    cpuct = cpuct or {}
    from Gomoku.game import Gomoku
    from MCTS import MCTS
    np.random.seed(seed)
    game = Gomoku()
    for move in OPENINGS[opening]:
        game.do_action(np.array(move, dtype=np.uint8))
    start = len(game.action_history)
    while not game.action_history or game.check_win() == -2:
        role = black if game.get_next_player() == -1 else white
        explore = len(game.action_history) - start < explore_plies
        mcts = MCTS(game, sessions[role], True, c_puct_init=cpuct.get(role, 2.0), fpu_reduction=0.2, tau=0.0, use_dirichlet=explore,
                    dirichlet_alpha=0.05, dirichlet_epsilon=0.25, fast_find_win=False, leaves_per_batch=8,
                    virtual_loss=1.0)
        action, probs = mcts.run(iteration_limit=sims, use_bar=False)
        if explore:
            searched = [p for p in probs if p[4] >= 10] or probs[:1]
            best_q = max(p[2] for p in searched)
            pool = [p for p in searched if p[2] >= best_q - explore_margin]
            weights = np.array([p[4] for p in pool], dtype=np.float64)
            action = pool[np.random.choice(len(pool), p=weights / weights.sum())][0]
        game.do_action(action)
    return game.check_win(), [f"{COLS[int(a[0])]}{15 - int(a[1])}" for a in game.action_history]


def worker(jobs, results, players, sims, explore_plies, explore_margin, cpuct):
    sessions = {role: session_for(run, gen) for role, (run, gen) in players.items()}
    while True:
        job = jobs.get()
        if job is None:
            return
        winner, moves = play_game(sessions, job["black"], job["white"], job["opening"], sims, explore_plies, job["seed"],
                                  explore_margin, cpuct)
        results.put({**job, "winner": int(winner), "moves": moves})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", type=int, required=True)
    parser.add_argument("--old", type=int, required=True)
    parser.add_argument("--new_run", default=str(ROOT / "Gomoku" / "Grok_Zero_Train"))
    parser.add_argument("--old_run", default=str(ROOT / "Gomoku" / "Grok_Zero_Train"))
    parser.add_argument("--name", default=None, help="output folder under tmp/, default duel_gen{new}_vs_gen{old}")
    parser.add_argument("--new_cpuct", type=float, default=2.0)
    parser.add_argument("--old_cpuct", type=float, default=2.0)
    parser.add_argument("--games_per_opening", type=int, default=50)
    parser.add_argument("--openings", nargs="+", default=list(OPENINGS), choices=list(OPENINGS))
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--explore_plies", type=int, default=4)
    parser.add_argument("--explore_margin", type=float, default=0.1)
    args = parser.parse_args()

    players = {"new": (args.new_run, args.new), "old": (args.old_run, args.old)}
    jobs = []
    per_cell = args.games_per_opening // 2
    for _ in range(per_cell):
        for opening in args.openings:
            for new_black in (True, False):
                black, white = ("new", "old") if new_black else ("old", "new")
                jobs.append({"id": len(jobs), "opening": opening, "black": black, "white": white,
                             "seed": int(np.random.randint(2 ** 31))})

    out_dir = ROOT / "tmp" / (args.name or f"duel_gen{args.new}_vs_gen{args.old}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "games.jsonl", "a")

    ctx = mp.get_context("spawn")
    job_q, result_q = ctx.Queue(), ctx.Queue()
    for job in jobs:
        job_q.put(job)
    for _ in range(args.workers):
        job_q.put(None)
    procs = [ctx.Process(target=worker, args=(job_q, result_q, players, args.sims, args.explore_plies,
                                              args.explore_margin, {"new": args.new_cpuct, "old": args.old_cpuct}))
             for _ in range(args.workers)]
    for p in procs:
        p.start()

    score = {"new": 0.0, "old": 0.0}
    cells = {}
    t0 = time.time()
    for done in range(1, len(jobs) + 1):
        r = result_q.get()
        log.write(json.dumps(r) + "\n")
        log.flush()
        new_colour = -1 if r["black"] == "new" else 1
        points = 0.5 if r["winner"] == 0 else float(r["winner"] == new_colour)
        score["new"] += points
        score["old"] += 1 - points
        key = (r["opening"], "new black" if new_colour == -1 else "new white")
        w, d, l = cells.get(key, (0, 0, 0))
        cells[key] = (w + (points == 1), d + (points == 0.5), l + (points == 0))
        by_colour = {side: [0.0, 0] for side in ("new black", "new white")}
        for (_, side), (w, d, l) in cells.items():
            by_colour[side][0] += w + 0.5 * d
            by_colour[side][1] += w + d + l
        rates = [by_colour[s][0] / by_colour[s][1] for s in by_colour if by_colour[s][1]]
        balanced = f"  balanced {sum(rates) / len(rates):.0%}" if len(rates) == 2 else ""
        print(f"[{done}/{len(jobs)}] {r['opening']:<8} black {r['black']} white {r['white']}  "
              f"winner {'draw' if r['winner'] == 0 else 'black' if r['winner'] == -1 else 'white'}  "
              f"{len(r['moves'])} moves  |  gen {args.new} {score['new']:.1f} - {score['old']:.1f} gen {args.old}  "
              f"(new as black {by_colour['new black'][0]:.1f}/{by_colour['new black'][1]}, "
              f"as white {by_colour['new white'][0]:.1f}/{by_colour['new white'][1]}{balanced})  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    for p in procs:
        p.join()
    lines = [f"new {args.new_run} gen {args.new} (c_puct {args.new_cpuct}) vs old {args.old_run} gen {args.old} "
             f"(c_puct {args.old_cpuct}), {len(jobs)} games, {args.sims} sims",
             f"score {score['new']:.1f} - {score['old']:.1f}  ({score['new'] / len(jobs):.1%} for gen {args.new})"]
    for (opening, side), (w, d, l) in sorted(cells.items()):
        lines.append(f"{opening:<9} {side:<10} W {w}  D {d}  L {l}")
    summary = "\n".join(lines)
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary + "\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
