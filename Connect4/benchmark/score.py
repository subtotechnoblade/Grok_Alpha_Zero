"""Score generations on the solved Connect 4 positions. Run from the repo root, in WSL:

    python -m Connect4.benchmark.score --run Connect4/Grok_Zero_Train --gens 1 2 3 --set test --sims 250 --name run1
    python -m Connect4.benchmark.score --baselines --set test --sims 250 --name run1

A move is correct when it keeps the best result the position allows (win / draw / loss), not when it is the fastest win.
network = the highest prior among legal moves, no search. search = the most visited move after --sims simulations from
a fresh tree, no noise. The headline numbers use the main positions only: those with at least one wrong legal move.
Only main positions are searched: where every legal move is correct there is nothing to get wrong.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Connect4.benchmark import engine

HERE = Path(__file__).parent
PLY_BUCKETS = ((0, 7), (8, 15), (16, 23), (24, 31), (32, 41))
BEST_NAME = {1: "winning", 0: "drawn", -1: "lost"}


def load_set(name, directory):
    path = Path(directory) / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def worker(jobs, results, channel, sims, seed, use_network):
    session = engine.client_session(channel) if use_network else None
    while True:
        job = jobs.get()
        if job is None:
            return
        index, moves, search = job
        np.random.seed((seed + index) % (2 ** 32))
        game = engine.game_from(moves)
        row = {"index": index}
        if use_network:
            row["network_move"], policy, row["value"] = engine.network_move(session, game)
            row["policy"] = [round(float(p), 5) for p in policy]
        if search:
            row["search_move"], visits = engine.search_move(session, game, sims)
            row["visits"] = [int(v) for v in visits]
        results.put(row)


def run_positions(positions, model, sims, workers, seed):
    ctx = mp.get_context("spawn")
    server, slots, channels = (None, [], [None] * workers)
    if model:
        server, slots, channels = engine.start_server(ctx, model, workers)
    jobs, results = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(jobs, results, channels[i], sims, seed, bool(model)), daemon=True)
             for i in range(workers)]
    for p in procs:
        p.start()
    queued = 0
    for index, position in enumerate(positions):
        if model or position["main"]:
            jobs.put((index, position["moves"], position["main"]))
            queued += 1
    for _ in procs:
        jobs.put(None)
    rows = [{} for _ in positions]
    for _ in range(queued):
        row = results.get()
        rows[row["index"]] = row
    for p in procs:
        p.join()
    if server:
        server.terminate()
        server.join()
        from Transport import release_slots
        release_slots(slots)
    return rows


def wilson(correct, total, z=1.96):
    if not total:
        return None
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / (1 + z * z / total)
    return [round(centre - half, 4), round(centre + half, 4)]


def rate(flags):
    flags = list(flags)
    if not flags:
        return None
    return {"accuracy": round(sum(flags) / len(flags), 4), "correct": int(sum(flags)), "positions": len(flags),
            "ci95": wilson(sum(flags), len(flags))}


def summarise(positions, moves):
    """moves[i] = the column picked for positions[i], None where it was not asked (only where any move is correct)."""
    ok = [m is None or p["signs"][m] == p["best"] for p, m in zip(positions, moves)]
    main = [i for i, p in enumerate(positions) if p["main"]]
    out = {"main": rate(ok[i] for i in main), "all": rate(ok)}
    for low, high in PLY_BUCKETS:
        out[f"main_ply_{low}_{high}"] = rate(ok[i] for i in main if low <= positions[i]["ply"] <= high)
    for best, name in BEST_NAME.items():
        out[f"main_{name}"] = rate(ok[i] for i in main if positions[i]["best"] == best)
    for source in sorted({p["source"] for p in positions}):
        out[f"main_source_{source}"] = rate(ok[i] for i in main if positions[i]["source"] == source)
    return out


def random_baseline(positions):
    main = [p for p in positions if p["main"]]
    return {"main": {"accuracy": round(float(np.mean([p["correct"] / p["legal"] for p in main])), 4),
                     "positions": len(main)},
            "all": {"accuracy": round(float(np.mean([p["correct"] / p["legal"] for p in positions])), 4),
                    "positions": len(positions)}}


def write_rows(path, positions, rows):
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "ply", "main", "best", "signs", "network_move", "network_ok", "search_move", "search_ok",
                      "value", "policy", "visits"])
        for p, r in zip(positions, rows):
            signs = " ".join("x" if s is None else str(s) for s in p["signs"])
            net, found = r.get("network_move"), r.get("search_move")
            out.writerow([p["id"], p["ply"], int(p["main"]), p["best"], signs,
                          "" if net is None else net, "" if net is None else int(p["signs"][net] == p["best"]),
                          "" if found is None else found, "" if found is None else int(p["signs"][found] == p["best"]),
                          "" if net is None else round(r["value"], 4),
                          " ".join(map(str, r.get("policy", []))), " ".join(map(str, r.get("visits", [])))])


def save_summary(out_dir, key, entry):
    (out_dir / f"{key}.json").write_text(json.dumps(entry, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "Connect4" / "Grok_Zero_Train"))
    parser.add_argument("--gens", type=int, nargs="*", default=[])
    parser.add_argument("--baselines", action="store_true", help="random move and search without a network")
    parser.add_argument("--baseline_repeats", type=int, default=3)
    parser.add_argument("--set", default="test", choices=["test", "dev"])
    parser.add_argument("--set_dir", default=str(HERE / "testset"))
    parser.add_argument("--sims", type=int, default=250)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--limit", type=int, default=None, help="only the first N positions, for smoke tests")
    parser.add_argument("--name", required=True, help="results go to Connect4/benchmark/results/<name>/")
    args = parser.parse_args()
    positions = load_set(args.set, args.set_dir)[:args.limit]
    out_dir = HERE / "results" / args.name / f"{args.set}_sims{args.sims}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(positions)} positions ({sum(p['main'] for p in positions)} main) from {args.set}, {args.sims} sims, "
          f"results in {out_dir}", flush=True)

    if args.baselines:
        entry = {"random_move": random_baseline(positions)}
        runs = []
        for repeat in range(args.baseline_repeats):
            start = time.time()
            rows = run_positions(positions, None, args.sims, args.workers, args.seed + 1000003 * (repeat + 1))
            write_rows(out_dir / f"no_network_search_{repeat}.csv", positions, rows)
            runs.append({**summarise(positions, [r.get("search_move") for r in rows]),
                         "seconds": round(time.time() - start, 1)})
            print(f"no-network search repeat {repeat}: main {runs[-1]['main']['accuracy']:.4f}  "
                  f"{time.time() - start:.0f}s", flush=True)
        entry["no_network_search"] = {"repeats": runs,
                                      "main_mean": round(float(np.mean([r["main"]["accuracy"] for r in runs])), 4),
                                      "all_mean": round(float(np.mean([r["all"]["accuracy"] for r in runs])), 4)}
        print(f"random move: main {entry['random_move']['main']['accuracy']:.4f}", flush=True)
        save_summary(out_dir, "baselines", entry)

    for gen in args.gens:
        start = time.time()
        rows = run_positions(positions, engine.model_path(args.run, gen), args.sims, args.workers, args.seed)
        write_rows(out_dir / f"gen_{gen}.csv", positions, rows)
        entry = {"model": engine.model_path(args.run, gen), "seconds": round(time.time() - start, 1),
                 "sims": args.sims, "workers": args.workers, "seed": args.seed,
                 "network": summarise(positions, [r["network_move"] for r in rows]),
                 "search": summarise(positions, [r.get("search_move") for r in rows])}
        save_summary(out_dir, f"gen_{gen}", entry)
        print(f"gen {gen}: network {entry['network']['main']['accuracy']:.4f}  search "
              f"{entry['search']['main']['accuracy']:.4f}  (main, {entry['search']['main']['positions']} positions)  "
              f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
