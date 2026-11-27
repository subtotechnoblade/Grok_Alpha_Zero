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


def model_for(run, gen):
    path = Path(run) / str(gen) / "TRT_cache" / "model_ctx.onnx"
    if path.exists():
        return str(path), [("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider",
                           "CPUExecutionProvider"]
    return str(Path(run) / str(gen) / "model.onnx"), ["CUDAExecutionProvider", "CPUExecutionProvider"]


def session_for(run, gen):
    import onnxruntime as rt
    path, providers = model_for(run, gen)
    return rt.InferenceSession(path, providers=providers)


LEAVES = 8


def channel_spec():
    from Gomoku.game import Gomoku
    from Transport import ChannelSpec
    return ChannelSpec({"inputs": (Gomoku().get_input_state().shape, np.uint8)},
                       {"policy": ((225,), np.float32), "value": ((1,), np.float32)}, max_rows=LEAVES)


def start_servers(ctx, players, workers):
    from Client_Server import start_batch_server
    from Transport import create_slots, Wakeup
    spec, servers, channels = channel_spec(), [], {}
    for role, (run, gen) in players.items():
        path, providers = model_for(run, gen)
        slots = create_slots(spec, workers)
        request_ready, events = Wakeup(ctx), [Wakeup(ctx) for _ in range(workers)]
        servers.append((ctx.Process(target=start_batch_server, args=(spec, slots, providers, path, request_ready, events),
                                    daemon=True), slots))
        channels[role] = [(slots[i], request_ready, events[i]) for i in range(workers)]
    for p, _ in servers:
        p.start()
    return servers, channels


def play_game(sessions, black, white, opening, sims, explore_plies, seed, explore_margin=0.1, cpuct=None, moves_left=None):
    cpuct, moves_left = cpuct or {}, moves_left or {}
    from Gomoku.game import Gomoku
    from MCTS import MCTS
    np.random.seed(seed)
    game = Gomoku()
    for move in (OPENINGS[opening] if isinstance(opening, str) else opening):
        game.do_action(np.array(move, dtype=np.uint8))
    start = len(game.action_history)
    while not game.action_history or game.check_win() == -2:
        role = black if game.get_next_player() == -1 else white
        n = len(game.action_history) - start
        explore = (n // 2 < explore_plies[0 if game.get_next_player() == -1 else 1]) if isinstance(explore_plies, tuple) \
            else n < explore_plies
        mcts = MCTS(game, sessions[role], True, c_puct_init=cpuct.get(role, 2.0), fpu_reduction=0.2, tau=0.0, use_dirichlet=explore,
                    dirichlet_alpha=0.05, dirichlet_epsilon=0.25, fast_find_win=False, leaves_per_batch=LEAVES,
                    virtual_loss=1.0, track_moves_left=moves_left.get(role) is not None,
                    moves_left_utility=moves_left.get(role))
        action, probs = mcts.run(iteration_limit=sims, use_bar=False)
        if explore:
            searched = [p for p in probs if p[4] >= 10] or probs[:1]
            best_q = max(p[2] for p in searched)
            pool = [p for p in searched if p[2] >= best_q - explore_margin]
            weights = np.array([p[4] for p in pool], dtype=np.float64)
            action = pool[np.random.choice(len(pool), p=weights / weights.sum())][0]
        game.do_action(action)
    return game.check_win(), [f"{COLS[int(a[0])]}{15 - int(a[1])}" for a in game.action_history]


def searched_value(game, session, sims):
    from MCTS import MCTS
    mcts = MCTS(game, session, True, c_puct_init=2.0, fpu_reduction=0.2, tau=0.0, use_dirichlet=False,
                dirichlet_alpha=0.05, dirichlet_epsilon=0.25, fast_find_win=False, leaves_per_batch=LEAVES, virtual_loss=1.0)
    _, probs = mcts.run(iteration_limit=sims, use_bar=False)
    searched = [p for p in probs if p[4] >= 10] or probs[:1]
    return max(float(p[2]) for p in searched)


def balanced_openings(players, count, stones, radius, max_value, search_sims=0, max_tries=20000):
    from Gomoku.game import Gomoku
    sessions = [session_for(run, gen) for run, gen in players.values()]
    rng = np.random.default_rng()
    centre, found, seen = 7, [], set()
    for _ in range(max_tries):
        if len(found) == count:
            break
        cells = rng.choice((2 * radius + 1) ** 2, size=stones, replace=False)
        moves = [(int(centre - radius + c % (2 * radius + 1)), int(centre - radius + c // (2 * radius + 1))) for c in cells]
        key = tuple(moves)
        if key in seen:
            continue
        seen.add(key)
        game = Gomoku()
        for move in moves:
            game.do_action(np.array(move, dtype=np.uint8))
        if game.check_win() != -2:
            continue
        state = game.get_input_state()[None]
        values = []
        for s in sessions:
            inp = s.get_inputs()[0]
            _, v = s.run(["policy", "value"], {inp.name: state.astype(np.uint8 if "uint8" in inp.type else np.float32)})
            values.append(float(np.ravel(v)[0]))
        if not all(abs(v) <= max_value for v in values):
            continue
        if search_sims and not all(abs(searched_value(game, s, search_sims)) <= max_value for s in sessions):
            continue
        found.append(moves)
    print(f"{len(found)} balanced openings ({stones} stones within {radius} of the centre, |value| <= {max_value} "
          f"for both nets" + (f", raw and after {search_sims} sims" if search_sims else "") + ")", flush=True)
    return found


def worker(jobs, results, players, sims, explore_plies, explore_margin, cpuct, moves_left, channels=None):
    if channels:
        from Client_Server import Batched_Session
        spec = channel_spec()
        sessions = {role: Batched_Session(spec, slot, request_ready, event)
                    for role, (slot, request_ready, event) in channels.items()}
    else:
        sessions = {role: session_for(run, gen) for role, (run, gen) in players.items()}
    while True:
        job = jobs.get()
        if job is None:
            return
        winner, moves = play_game(sessions, job["black"], job["white"], job.get("stones", job["opening"]), sims,
                                  explore_plies, job["seed"], explore_margin, cpuct, moves_left)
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
    parser.add_argument("--new_moves_left", action="store_true", help="new side searches with the moves-left bonus")
    parser.add_argument("--old_moves_left", action="store_true", help="old side searches with the moves-left bonus")
    parser.add_argument("--games_per_opening", type=int, default=50)
    parser.add_argument("--openings", nargs="+", default=list(OPENINGS), choices=list(OPENINGS))
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--explore_plies", type=int, default=4)
    parser.add_argument("--explore_margin", type=float, default=0.1)
    parser.add_argument("--explore_black", type=int, default=None, help="black's own moves sampled after the opening; "
                                                                       "with --explore_white replaces --explore_plies")
    parser.add_argument("--explore_white", type=int, default=None)
    parser.add_argument("--random_openings", type=int, default=0, help="play this many random openings, each twice with "
                                                                       "colours swapped, instead of --openings")
    parser.add_argument("--opening_stones", type=int, default=4)
    parser.add_argument("--opening_radius", type=int, default=3, help="stones go within this many squares of the centre")
    parser.add_argument("--opening_max_value", type=float, default=0.15, help="keep openings both nets judge within this")
    parser.add_argument("--opening_sims", type=int, default=800, help="also require both nets' searched q within "
                                                                      "--opening_max_value; 0 = raw value only")
    parser.add_argument("--openings_from", default=None, help="games.jsonl of an earlier --random_openings duel: "
                                                                  "replay its openings instead of drawing new ones")
    parser.add_argument("--no_server", action="store_true", help="each worker opens its own sessions instead of "
                                                                     "sharing one batching inference server per net")
    parser.add_argument("--max_games", type=int, default=None)
    args = parser.parse_args()

    players = {"new": (args.new_run, args.new), "old": (args.old_run, args.old)}
    from Gomoku.config import train_config
    bonus = tuple(float(train_config[k]) for k in ("moves_left_threshold", "moves_left_slope", "moves_left_max"))
    moves_left = {"new": bonus if args.new_moves_left else None, "old": bonus if args.old_moves_left else None}
    jobs = []
    if args.random_openings or args.openings_from:
        if args.openings_from:
            by_pair = {}
            for r in map(json.loads, open(args.openings_from)):
                by_pair.setdefault(r["pair"], [tuple(s) for s in r["stones"]])
            openings = [by_pair[k] for k in sorted(by_pair)]
            print(f"{len(openings)} openings from {args.openings_from}", flush=True)
        else:
            openings = balanced_openings(players, args.random_openings, args.opening_stones, args.opening_radius,
                                         args.opening_max_value, args.opening_sims)
        for pair, stones in enumerate(openings):
            for new_black in (True, False):
                black, white = ("new", "old") if new_black else ("old", "new")
                jobs.append({"id": len(jobs), "opening": "random", "pair": pair, "stones": stones, "black": black,
                             "white": white, "seed": int(np.random.randint(2 ** 31))})
    else:
        per_cell = args.games_per_opening // 2
        for _ in range(per_cell):
            for opening in args.openings:
                for new_black in (True, False):
                    black, white = ("new", "old") if new_black else ("old", "new")
                    jobs.append({"id": len(jobs), "opening": opening, "black": black, "white": white,
                                 "seed": int(np.random.randint(2 ** 31))})

    if args.max_games:
        jobs = jobs[:args.max_games]
    out_dir = ROOT / "tmp" / (args.name or f"duel_gen{args.new}_vs_gen{args.old}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "games.jsonl", "a")

    ctx = mp.get_context("spawn")
    job_q, result_q = ctx.Queue(), ctx.Queue()
    for job in jobs:
        job_q.put(job)
    for _ in range(args.workers):
        job_q.put(None)
    explore = args.explore_plies if args.explore_black is None and args.explore_white is None else \
        (args.explore_black or 0, args.explore_white or 0)
    servers, channels = ([], None) if args.no_server else start_servers(ctx, players, args.workers)
    procs = [ctx.Process(target=worker, args=(job_q, result_q, players, args.sims, explore,
                                              args.explore_margin, {"new": args.new_cpuct, "old": args.old_cpuct},
                                              moves_left, channels and {role: c[i] for role, c in channels.items()}))
             for i in range(args.workers)]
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
    for server, slots in servers:
        server.terminate()
        for shm in slots:
            shm.close()
            shm.unlink()
    lines = [f"new {args.new_run} gen {args.new} (c_puct {args.new_cpuct}, moves-left bonus {moves_left['new']}) vs old "
             f"{args.old_run} gen {args.old} (c_puct {args.old_cpuct}, moves-left bonus {moves_left['old']}), "
             f"{len(jobs)} games, {args.sims} sims, exploration {explore} margin {args.explore_margin}, "
             f"{len({' '.join(r['moves']) for r in map(json.loads, open(out_dir / 'games.jsonl'))})} distinct games in the log",
             f"score {score['new']:.1f} - {score['old']:.1f}  ({score['new'] / len(jobs):.1%} for gen {args.new})"]
    for (opening, side), (w, d, l) in sorted(cells.items()):
        lines.append(f"{opening:<9} {side:<10} W {w}  D {d}  L {l}")
    if args.random_openings or args.openings_from:
        pairs = {}
        for r in map(json.loads, open(out_dir / "games.jsonl")):
            colour = -1 if r["black"] == "new" else 1
            pairs.setdefault(r["pair"], []).append(0.5 if r["winner"] == 0 else float(r["winner"] == colour))
        full = [sum(p) for p in pairs.values() if len(p) == 2]
        lines.append(f"pairs: new won both {sum(s == 2 for s in full)}, split {sum(s == 1 for s in full)}, "
                     f"old won both {sum(s == 0 for s in full)}, other {sum(s not in (0, 1, 2) for s in full)}")
    summary = "\n".join(lines)
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary + "\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
