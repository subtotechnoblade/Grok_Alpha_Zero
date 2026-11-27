"""numba vs C++ alpha-beta solver on run-3 positions, grouped by walls left. Results must match exactly.

    python -m Arch_AB.solver_bench [--per-group 200] [--budget 1000000] [--max-depth 60]
"""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

from Quoridor.game import SIZE
from Quoridor.solver import CppSolver, Solver

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "Quoridor" / "Grok_Zero_Train"
N = SIZE


def board_from_state(state):
    """Absolute (3, N, N) board and the player to move from a canonical input state."""
    mover = -1 if state[0, 0, 13] == 1 else 1
    flip = mover == 1
    board = np.zeros((3, N, N), dtype=np.int8)
    for gr in range(N - 1):
        sr = N - 2 - gr if flip else gr
        board[0, gr, :N - 1] = state[sr, :N - 1, 2]
        board[1, gr, :N - 1] = state[sr, :N - 1, 3]
    (mr, mc), (tr, tc) = np.argwhere(state[..., 0] == 1)[0], np.argwhere(state[..., 1] == 1)[0]
    if flip:
        mr, tr = N - 1 - mr, N - 1 - tr
    board[2, 1 if mover == -1 else 2, :2] = (mr, mc)
    board[2, 2 if mover == -1 else 1, :2] = (tr, tc)
    board[2, 0, 0 if mover == -1 else 1] = state[0, 0, 8]
    board[2, 0, 1 if mover == -1 else 0] = state[0, 0, 9]
    return board, mover


def load_positions(per_group, seed=0):
    states = []
    for gen in (1, 2):
        with h5py.File(RUN / str(gen) / "Self_Play_Data.h5", "r") as f:
            n = sum(k.startswith("boards_") for k in f)
            states += [f[f"boards_{i}"][:] for i in range(0, n, 2)]
    states = np.concatenate(states)
    walls = states[:, 0, 0, 8].astype(int) + states[:, 0, 0, 9].astype(int)
    rng = np.random.default_rng(seed)
    groups = {}
    for total in (0, 1, 2):
        index = np.flatnonzero(walls == total)
        uniq = np.unique(states[index].reshape(len(index), -1), axis=0, return_index=True)[1]
        pick = rng.permutation(index[uniq])[:per_group]
        groups[total] = [board_from_state(states[i]) for i in pick]
    return groups


def run(solver, positions):
    results, start = [], time.perf_counter()
    for board, player in positions:
        results.append(solver.raw(board, player))
    return results, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-group", type=int, default=200)
    parser.add_argument("--budget", type=int, default=1_000_000)
    parser.add_argument("--max-depth", type=int, default=60)
    args = parser.parse_args()
    groups = load_positions(args.per_group)
    settings = dict(tt_bits=20, max_depth=args.max_depth, node_budget=args.budget)
    numba_solver, cpp_solver = Solver(**settings), CppSolver(**settings)
    board, player = groups[0][0]
    numba_solver.raw(board, player)
    report = {}
    for total, positions in groups.items():
        numba_results, numba_s = run(numba_solver, positions)
        cpp_results, cpp_s = run(cpp_solver, positions)
        mismatches = sum(a != b for a, b in zip(numba_results, cpp_results))
        nodes = sum(r[3] for r in numba_results)
        proven = [r for r in numba_results if r[0]]
        row = dict(positions=len(positions), proven=round(len(proven) / max(len(positions), 1), 3),
                   mismatches=mismatches, total_nodes=nodes,
                   mean_plies_proven=round(float(np.mean([10000 - abs(r[1]) for r in proven])), 1) if proven else None,
                   numba_ms_per_solve=round(1e3 * numba_s / len(positions), 3),
                   cpp_ms_per_solve=round(1e3 * cpp_s / len(positions), 3),
                   numba_knodes_per_s=round(nodes / numba_s / 1e3, 1), cpp_knodes_per_s=round(nodes / cpp_s / 1e3, 1),
                   cpp_speedup=round(numba_s / cpp_s, 2))
        report[f"{total}_walls"] = row
        print(f"{total} walls left:", json.dumps(row), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "solver_bench.json").write_text(json.dumps(dict(settings, report=report), indent=1))


if __name__ == "__main__":
    main()
