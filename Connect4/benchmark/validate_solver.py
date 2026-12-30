"""Validate Connect4/benchmark/solver.py. Run from the repo root:

    python -m Connect4.benchmark.validate_solver

1. reference win check vs the game's own check_win, on random playouts
2. solver vs an exhaustive array-based minimax that shares no code with it (late positions)
3. solver vs the older, simpler bitboard solver (middle positions)
4. solver vs itself: value of a position == best of its moves, and mirrored positions give mirrored answers
5. the known first-move values of the empty board: centre wins, the two next to it draw, the outer four lose
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, types
from numba.typed import Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Connect4.game import Connect4
from Connect4.benchmark.solver import Solver, ILLEGAL
from Connect4.benchmark import solver_simple

KEY_TYPE = types.UniTuple(types.int64, 2)
OPENING_THEORY = [-1, -1, 0, 1, 0, -1, -1]


@njit(cache=True)
def ref_won(board, y, x, player):
    for d in range(4):
        dy = (0, 1, 1, 1)[d]
        dx = (1, 0, 1, -1)[d]
        count = 1
        for sign in (1, -1):
            yy, xx = y + dy * sign, x + dx * sign
            while 0 <= yy < 6 and 0 <= xx < 7 and board[yy, xx] == player:
                count += 1
                yy += dy * sign
                xx += dx * sign
        if count >= 4:
            return True
    return False


@njit(cache=True)
def _ref_key(board, player):
    mine = theirs = 0
    for y in range(6):
        for x in range(7):
            v = board[y, x]
            if v == player:
                mine |= 1 << (y * 7 + x)
            elif v != 0:
                theirs |= 1 << (y * 7 + x)
    return mine, theirs


@njit(cache=True)
def _ref_sign(board, heights, player, moves, memo):
    if moves == 42:
        return 0
    key = _ref_key(board, player)
    if key in memo:
        return memo[key]
    best = -2
    for x in range(7):
        if heights[x] < 6:
            y = 5 - heights[x]
            board[y, x] = player
            heights[x] += 1
            if ref_won(board, y, x, player):
                s = 1
            else:
                s = -_ref_sign(board, heights, -player, moves + 1, memo)
            board[y, x] = 0
            heights[x] -= 1
            if s > best:
                best = s
            if best == 1:
                break
    memo[key] = best
    return best


@njit(cache=True)
def _ref_classify(board, player, memo):
    board = board.copy()
    heights = np.zeros(7, dtype=np.int64)
    moves = 0
    for x in range(7):
        for y in range(6):
            if board[y, x] != 0:
                heights[x] += 1
                moves += 1
    signs = np.full(7, ILLEGAL, dtype=np.int64)
    for x in range(7):
        if heights[x] < 6:
            y = 5 - heights[x]
            board[y, x] = player
            heights[x] += 1
            if ref_won(board, y, x, player):
                signs[x] = 1
            else:
                signs[x] = -_ref_sign(board, heights, -player, moves + 1, memo)
            board[y, x] = 0
            heights[x] -= 1
    return signs


def new_memo():
    return Dict.empty(key_type=KEY_TYPE, value_type=types.int64)


def random_position(rng, ply, centre_bias=0.0, max_tries=500):
    for _ in range(max_tries):
        game = Connect4()
        for _ in range(ply):
            legal = [x for x in range(7) if game.board[0, x] == 0]
            if rng.random() < centre_bias:
                weights = np.array([4 - abs(3 - x) for x in legal], dtype=np.float64)
                col = int(rng.choice(legal, p=weights / weights.sum()))
            else:
                col = int(rng.choice(legal))
            game.do_action(col)
            if game.check_win() != -2:
                break
        else:
            return game
    return None


def test_win_check(rng, games=2000):
    checks = bad = 0
    for _ in range(games):
        game = Connect4()
        while True:
            legal = [x for x in range(7) if game.board[0, x] == 0]
            mover = game.next_player
            col = int(rng.choice(legal))
            game.do_action(col)
            y = int(np.argmax(game.board[:, col] != 0))
            result = game.check_win()
            checks += 1
            bad += ref_won(game.board, y, col, mover) != (result == mover)
            if result != -2:
                break
    return {"name": "reference win check vs game.check_win", "checks": checks, "mismatches": int(bad)}


def test_vs_reference(rng, plan):
    solver = Solver()
    rows, positions, bad = [], 0, 0
    for ply, count in plan:
        memo, start, n, wrong = new_memo(), time.time(), 0, 0
        for _ in range(count):
            game = random_position(rng, ply, centre_bias=0.5)
            if game is None:
                continue
            if ply < 24:
                memo = new_memo()
            ref = _ref_classify(game.board, game.next_player, memo)
            got = solver.classify(game.board, game.next_player)
            n += 1
            if not np.array_equal(ref, got):
                wrong += 1
                print(f"MISMATCH ply {ply} moves {game.action_history} reference {ref} solver {got}", flush=True)
        rows.append({"ply": ply, "positions": n, "mismatches": wrong, "seconds": round(time.time() - start, 1)})
        print(f"  ply {ply}: {n} positions, {wrong} mismatches, {time.time() - start:.1f}s", flush=True)
        positions += n
        bad += wrong
    return {"name": "solver vs exhaustive array minimax (all 7 move values)", "positions": positions,
            "mismatches": bad, "by_ply": rows}


def test_vs_simple(rng, plan):
    solver, simple = Solver(), solver_simple.Solver()
    rows, positions, bad = [], 0, 0
    for ply, count in plan:
        start, n, wrong = time.time(), 0, 0
        for _ in range(count):
            game = random_position(rng, ply, centre_bias=0.5)
            if game is None:
                continue
            ref, ok = simple.classify(game.board, game.next_player, node_cap=10 ** 12)
            got = solver.classify(game.board, game.next_player)
            n += 1
            if not ok or not np.array_equal(ref, got):
                wrong += 1
                print(f"MISMATCH ply {ply} moves {game.action_history} simple {ref} solver {got}", flush=True)
        rows.append({"ply": ply, "positions": n, "mismatches": wrong, "seconds": round(time.time() - start, 1)})
        print(f"  ply {ply}: {n} positions, {wrong} mismatches, {time.time() - start:.1f}s", flush=True)
        positions += n
        bad += wrong
    return {"name": "solver vs older simple bitboard solver (all 7 move values)", "positions": positions,
            "mismatches": bad, "by_ply": rows}


def test_self_consistency(rng, plan):
    solver, other = Solver(), Solver()
    positions = bad_value = bad_mirror = 0
    for ply, count in plan:
        for _ in range(count):
            game = random_position(rng, ply, centre_bias=0.5)
            if game is None:
                continue
            signs = solver.classify(game.board, game.next_player)
            best = int(signs[signs != ILLEGAL].max())
            positions += 1
            bad_value += other.sign(game.board, game.next_player) != best
            mirrored = other.classify(game.board[:, ::-1].copy(), game.next_player)
            bad_mirror += not np.array_equal(mirrored[::-1], signs)
        print(f"  ply {ply}: done, {positions} positions so far", flush=True)
    return {"name": "position value == best move value, and mirror symmetry (second solver instance)",
            "positions": positions, "mismatches": int(bad_value + bad_mirror),
            "value_mismatches": int(bad_value), "mirror_mismatches": int(bad_mirror)}


def test_opening_theory():
    solver = Solver(entries=1 << 26)
    start = time.time()
    signs = solver.classify(Connect4().board, -1)
    seconds = time.time() - start
    return {"name": "empty board first-move values vs known theory", "expected": OPENING_THEORY,
            "got": [int(s) for s in signs], "mismatches": int(not np.array_equal(signs, OPENING_THEORY)),
            "seconds": round(seconds, 1), "nodes": int(solver.counter[0])}


def timing(rng, plies, count):
    solver, rows = Solver(), []
    for ply in plies:
        times, nodes = [], []
        for _ in range(count):
            game = random_position(rng, ply, centre_bias=0.5)
            if game is None:
                continue
            solver.counter[0] = 0
            start = time.time()
            solver.classify(game.board, game.next_player)
            times.append(time.time() - start)
            nodes.append(int(solver.counter[0]))
        rows.append({"ply": ply, "positions": len(times), "median_s": round(float(np.median(times)), 3),
                     "max_s": round(float(max(times)), 3), "median_nodes": int(np.median(nodes))})
        print(f"  ply {ply}: median {np.median(times):.3f}s max {max(times):.3f}s nodes {int(np.median(nodes)):,}",
              flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=str(Path(__file__).parent / "results" / "solver_validation.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    scale = 0.1 if args.quick else 1.0

    def plan(spec):
        return [(ply, max(2, int(count * scale))) for ply, count in spec]

    tests, started = [], time.time()
    print("1. win check", flush=True)
    tests.append(test_win_check(rng, games=int(2000 * scale)))
    print("2. vs exhaustive reference", flush=True)
    tests.append(test_vs_reference(rng, plan([(p, 300) for p in range(41, 29, -1)] + [(p, 120) for p in range(29, 23, -1)]
                                              + [(p, 60) for p in range(23, 19, -1)] + [(18, 20)])))
    print("3. vs simple solver", flush=True)
    tests.append(test_vs_simple(rng, plan([(p, 60) for p in range(24, 15, -1)] + [(p, 30) for p in range(15, 12, -1)]
                                           + [(12, 10)])))
    print("4. self consistency", flush=True)
    tests.append(test_self_consistency(rng, plan([(p, 40) for p in range(20, 5, -2)])))
    print("5. opening theory", flush=True)
    tests.append(test_opening_theory())
    print(f"  {tests[-1]}", flush=True)
    print("timing by ply", flush=True)
    rows = timing(rng, [6, 8, 10, 12, 16, 20], max(2, int(6 * scale)))

    passed = all(t["mismatches"] == 0 for t in tests)
    report = {"seed": args.seed, "quick": args.quick, "passed": passed, "seconds": round(time.time() - started, 1),
              "tests": tests, "timing_classify": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    for t in tests:
        print(f"{'PASS' if t['mismatches'] == 0 else 'FAIL'}  {t['name']}: "
              f"{t.get('positions', t.get('checks', 1))} checked, {t['mismatches']} mismatches")
    print(f"OVERALL {'PASS' if passed else 'FAIL'} in {time.time() - started:.0f}s -> {args.out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
