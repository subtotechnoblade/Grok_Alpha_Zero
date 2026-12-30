"""Build the frozen Connect 4 test set. Run from the repo root, before any training:

    python -m Connect4.benchmark.build_testset

Positions come from four kinds of play (uniform random, a win/block-aware random player, old-run network policies,
and noisy perfect play), plus every position of the first plies. Mirror duplicates are removed, each position is
solved exactly, and the result is split once into test and dev. A position is "main" when at least one legal move
is wrong, i.e. gives up the best achievable result.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Connect4.benchmark.engine import game_from, legal_columns
from Connect4.benchmark.solver import Solver, ILLEGAL, canonical_key, create_shared_table, moves_to_bits

OUT = Path(__file__).parent / "testset"
_SOLVER = _SHARED = None


def worker_solver():
    global _SOLVER
    if _SOLVER is None:
        _SOLVER = Solver(shared=_SHARED)
    return _SOLVER


def completes_four(board, col, player):
    y = 5 - int(np.count_nonzero(board[:, col]))
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            yy, xx = y + dy * sign, col + dx * sign
            while 0 <= yy < 6 and 0 <= xx < 7 and board[yy, xx] == player:
                count += 1
                yy, xx = yy + dy * sign, xx + dx * sign
        if count >= 4:
            return True
    return False


def random_move(game, rng):
    return int(rng.choice(legal_columns(game)))


def tactical_move(game, rng):
    legal, me = legal_columns(game), game.next_player
    wins = [c for c in legal if completes_four(game.board, c, me)]
    if wins:
        return int(rng.choice(wins))
    blocks = [c for c in legal if completes_four(game.board, c, -me)]
    if blocks:
        return int(rng.choice(blocks))
    if rng.random() < 0.5:
        weights = np.array([4 - abs(3 - c) for c in legal], dtype=np.float64)
        return int(rng.choice(legal, p=weights / weights.sum()))
    return int(rng.choice(legal))


def play_out(rng, pick, opening=()):
    game = game_from(opening)
    while not game.action_history or game.check_win() == -2:
        game.do_action(pick(game, rng))
    return [int(a) for a in game.action_history]


def simple_games(args):
    kind, count, seed = args
    rng = np.random.default_rng(seed)
    pick = random_move if kind == "random" else tactical_move
    return [play_out(rng, pick) for _ in range(count)]


def solver_games(args):
    count, seed, epsilon, min_open, max_open = args
    solver, rng, cache, games = worker_solver(), np.random.default_rng(seed), {}, []

    def pick(game, rng):
        legal = legal_columns(game)
        if rng.random() < epsilon:
            return int(rng.choice(legal))
        bits = moves_to_bits(game.action_history)
        key = bits[0] + bits[1]
        if key not in cache:
            cache[key] = solver.classify_bits(*bits)
        signs = cache[key]
        best = max(int(signs[c]) for c in legal)
        return int(rng.choice([c for c in legal if signs[c] == best]))

    while len(games) < count:
        game = game_from(())
        for _ in range(int(rng.integers(min_open, max_open + 1))):
            game.do_action(tactical_move(game, rng))
            if game.check_win() != -2:
                break
        if game.check_win() != -2:
            continue
        games.append(play_out(rng, pick, opening=game.action_history))
    return games


def network_games(args):
    paths, count, seed = args
    from Connect4.benchmark.engine import raw_session
    rng, games = np.random.default_rng(seed), []
    for path in paths:
        session = raw_session(path)

        def pick(game, rng):
            legal = legal_columns(game)
            policy = session.run(["policy"], {"inputs": game.get_input_state()[None].astype(np.float32)})[0][0]
            p = np.asarray(policy, dtype=np.float64)[legal] ** (1.0 if len(game.action_history) < 10 else 2.0)
            return int(rng.choice(legal, p=p / p.sum()))

        games += [play_out(rng, pick) for _ in range(count)]
    return games


def classify_task(moves):
    start = time.time()
    signs = worker_solver().classify_bits(*moves_to_bits(moves))
    return moves, [int(s) for s in signs], time.time() - start


def record(moves, signs, source):
    legal = [s for s in signs if s != ILLEGAL]
    best = max(legal)
    correct = sum(s == best for s in legal)
    return {"moves": list(moves), "ply": len(moves), "source": source,
            "signs": [None if s == ILLEGAL else s for s in signs], "best": best,
            "legal": len(legal), "correct": correct, "main": correct < len(legal)}


def write_set(path, rows):
    text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    path.write_bytes(text.encode())
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--games", type=int, default=1500, help="games per source")
    parser.add_argument("--per_ply", type=int, default=130, help="candidate positions per ply")
    parser.add_argument("--early_per_ply", type=int, default=60, help="candidates per ply below --early_below")
    parser.add_argument("--early_below", type=int, default=8)
    parser.add_argument("--exhaustive_plies", type=int, default=2, help="every position up to this ply is included")
    parser.add_argument("--solver_open", type=int, nargs=2, default=(6, 10), help="plies before noisy perfect play starts")
    parser.add_argument("--network_run", default=str(ROOT / "Connect4" / "backup" / "Grok_Zero_Train_1"))
    parser.add_argument("--network_gens", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--dev_fraction", type=float, default=0.12)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--table_entries", type=int, default=1 << 27, help="shared solver table, 8 bytes each")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "test.jsonl").exists():
        sys.exit(f"{out / 'test.jsonl'} already exists. The test set is frozen: delete it by hand to rebuild.")
    out.mkdir(parents=True, exist_ok=True)
    rng, started = np.random.default_rng(args.seed), time.time()
    global _SHARED
    shm, entries = create_shared_table(args.table_entries)
    _SHARED = (shm.name, entries)
    worker_solver().classify_bits(*moves_to_bits([3] * 6 + [2] * 6))
    seeds = [int(s) for s in rng.integers(0, 2 ** 31, size=4 * args.workers + 1)]
    share = -(-args.games // args.workers)

    games = defaultdict(list)
    with mp.Pool(args.workers) as pool:
        for kind in ("random", "tactical"):
            for chunk in pool.map(simple_games, [(kind, share, seeds.pop()) for _ in range(args.workers)]):
                games[kind] += chunk
        jobs = [(share, seeds.pop(), (0.1, 0.3)[i % 2], *args.solver_open) for i in range(args.workers)]
        for chunk in pool.map(solver_games, jobs):
            games["solver_noisy"] += chunk
    print(f"random, tactical and noisy-perfect games done, {time.time() - started:.0f}s", flush=True)
    paths = [str(Path(args.network_run) / str(g) / "model.onnx") for g in args.network_gens]
    with mp.get_context("spawn").Pool(1) as pool:
        games["network"] = pool.apply(network_games, ((paths, -(-args.games // len(paths)), seeds.pop()),))
    print({k: len(v) for k, v in games.items()}, f"{time.time() - started:.0f}s", flush=True)

    by_ply, seen = defaultdict(lambda: defaultdict(list)), set()
    for n in range(args.exhaustive_plies + 1):
        for moves in product(range(7), repeat=n):
            key = canonical_key(*moves_to_bits(moves)[:2])
            if key not in seen:
                seen.add(key)
                by_ply[n]["exhaustive"].append(moves)
    prefixes = [(tuple(g[:n]), source) for source, gs in games.items() for g in gs
                for n in range(args.exhaustive_plies + 1, len(g))]
    for i in rng.permutation(len(prefixes)):
        moves, source = prefixes[i]
        key = canonical_key(*moves_to_bits(moves)[:2])
        if key not in seen:
            seen.add(key)
            by_ply[len(moves)][source].append(moves)

    chosen = []
    for ply in sorted(by_ply):
        pools = by_ply[ply]
        if ply <= args.exhaustive_plies:
            chosen += [(m, "exhaustive") for m in pools["exhaustive"]]
            continue
        quota, picked, order = (args.early_per_ply if ply < args.early_below else args.per_ply), [], sorted(pools)
        while len(picked) < quota and any(pools[s] for s in order):
            for source in order:
                if pools[source] and len(picked) < quota:
                    picked.append((pools[source].pop(), source))
        chosen += picked
    print(f"{len(prefixes)} positions seen, {len(seen)} unique, {len(chosen)} chosen, solving", flush=True)

    source_of = {tuple(m): s for m, s in chosen}
    tasks = sorted(source_of, key=lambda m: -len(m))
    rows, slow, solve_started = [], [], time.time()
    with mp.Pool(args.workers) as pool:
        for done, (moves, signs, seconds) in enumerate(pool.imap_unordered(classify_task, tasks, chunksize=1), 1):
            rows.append(record(moves, signs, source_of[tuple(moves)]))
            slow.append((seconds, len(moves)))
            if done % 250 == 0 or done == len(tasks):
                print(f"  solved {done}/{len(tasks)}  {time.time() - solve_started:.0f}s", flush=True)

    rows.sort(key=lambda r: (r["ply"], r["moves"]))
    counter = Counter()
    for r in rows:
        r["id"] = f"p{r['ply']:02d}_{counter[r['ply']]:04d}"
        counter[r["ply"]] += 1
    dev_ids = {rows[i]["id"] for i in rng.permutation(len(rows))[:int(len(rows) * args.dev_fraction)]}
    test, dev = [r for r in rows if r["id"] not in dev_ids], [r for r in rows if r["id"] in dev_ids]

    def describe(part):
        main = [r for r in part if r["main"]]
        return {"positions": len(part), "main": len(main),
                "main_by_ply": dict(sorted(Counter(r["ply"] for r in main).items())),
                "main_by_source": dict(sorted(Counter(r["source"] for r in main).items())),
                "main_best": dict(sorted(Counter(r["best"] for r in main).items())),
                "random_move_accuracy_main": round(float(np.mean([r["correct"] / r["legal"] for r in main])), 4)}

    solve_time = defaultdict(list)
    for seconds, ply in slow:
        solve_time[ply].append(seconds)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "git_head": head, "args": vars(args),
            "games": {k: len(v) for k, v in games.items()}, "unique_positions_seen": len(seen),
            "test": describe(test), "dev": describe(dev),
            "sha256": {"test.jsonl": write_set(out / "test.jsonl", test), "dev.jsonl": write_set(out / "dev.jsonl", dev)},
            "median_solve_seconds_by_ply": {p: round(float(np.median(t)), 3) for p, t in sorted(solve_time.items())},
            "seconds": round(time.time() - started, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    shm.close()
    shm.unlink()
    print(json.dumps({k: meta[k] for k in ("test", "dev", "sha256", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
