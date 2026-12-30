"""Play a generation as first player against the exact solver. Run from the repo root, in WSL:

    python -m Connect4.benchmark.vs_solver --run Connect4/Grok_Zero_Train --gen 30 --games 200 --sims 250 --name run1

The solver knows only win / draw / loss, so it picks at random among its equally good moves. With --block it also
refuses, when every move loses, to leave an immediate win on the board if it can avoid it.
The model searches from a fresh tree with no noise, so it is deterministic: the games differ only by the solver's choices.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Connect4.benchmark import engine
from Connect4.benchmark.build_testset import completes_four
from Connect4.benchmark.solver import ILLEGAL, Solver, create_shared_table, moves_to_bits

HERE = Path(__file__).parent


def solved_from_testset():
    cache = {}
    for name in ("test", "dev"):
        path = HERE / "testset" / f"{name}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                cache[tuple(row["moves"])] = [ILLEGAL if s is None else s for s in row["signs"]]
    return cache


def worker(jobs, results, channel, shared, cache, sims, block):
    session = engine.client_session(channel)
    solver = Solver(shared=shared)
    while True:
        job = jobs.get()
        if job is None:
            return
        rng = np.random.default_rng(job["seed"])
        game, values = engine.game_from(()), []
        while not game.action_history or game.check_win() == -2:
            if game.next_player == -1:
                move, _ = engine.search_move(session, game, sims)
            else:
                key = tuple(int(a) for a in game.action_history)
                if key not in cache:
                    cache[key] = [int(s) for s in solver.classify_bits(*moves_to_bits(key))]
                signs, legal = cache[key], engine.legal_columns(game)
                best = max(signs[c] for c in legal)
                values.append(-best)
                choices = [c for c in legal if signs[c] == best]
                if block and best == -1:
                    safe = []
                    for c in choices:
                        after = engine.game_from(key + (c,))
                        if not any(completes_four(after.board, x, -1) for x in engine.legal_columns(after)):
                            safe.append(c)
                    choices = safe or choices
                move = int(rng.choice(choices))
            game.do_action(move)
        winner = int(game.check_win())
        results.put({**job, "moves": [int(a) for a in game.action_history], "winner": winner,
                     "result": {-1: "win", 0: "draw", 1: "loss"}[winner], "model_value_after_its_move": values})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "Connect4" / "Grok_Zero_Train"))
    parser.add_argument("--gen", type=int, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--sims", type=int, default=250)
    parser.add_argument("--block", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--table_entries", type=int, default=1 << 27)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    out_dir = HERE / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"vs_solver{'_block' if args.block else ''}_gen{args.gen}_sims{args.sims}"

    ctx, started = mp.get_context("spawn"), time.time()
    shm, entries = create_shared_table(args.table_entries)
    manager = ctx.Manager()
    cache = manager.dict(solved_from_testset())
    server, slots, channels = engine.start_server(ctx, engine.model_path(args.run, args.gen), args.workers)
    jobs, results = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(jobs, results, channels[i], (shm.name, entries), cache, args.sims,
                                              args.block), daemon=True) for i in range(args.workers)]
    for p in procs:
        p.start()
    for game in range(args.games):
        jobs.put({"game": game, "seed": args.seed + game})
    for _ in procs:
        jobs.put(None)
    games = []
    with open(out_dir / f"{tag}.jsonl", "w") as log:
        for done in range(1, args.games + 1):
            games.append(results.get())
            log.write(json.dumps(games[-1]) + "\n")
            log.flush()
            if done % 10 == 0 or done == args.games:
                count = Counter(g["result"] for g in games)
                print(f"{done}/{args.games}  win {count['win']} draw {count['draw']} loss {count['loss']}  "
                      f"{time.time() - started:.0f}s", flush=True)
    for p in procs:
        p.join()
    server.terminate()
    server.join()
    from Transport import release_slots
    release_slots(slots)
    shm.close()
    shm.unlink()

    count = Counter(g["result"] for g in games)
    slips = Counter()
    for g in games:
        values = [1] + g["model_value_after_its_move"]
        drops = [i for i in range(1, len(values)) if values[i] < values[i - 1]]
        slips["none" if not drops else f"model move {drops[0]}"] += 1
    summary = {"model": engine.model_path(args.run, args.gen), "sims": args.sims, "block": args.block,
               "games": len(games), "win": count["win"], "draw": count["draw"], "loss": count["loss"],
               "distinct_games": len({tuple(g["moves"]) for g in games}),
               "mean_plies": round(float(np.mean([len(g["moves"]) for g in games])), 1),
               "first_move": Counter(g["moves"][0] for g in games).most_common(),
               "first_slip": dict(sorted(slips.items())), "seconds": round(time.time() - started, 1)}
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
