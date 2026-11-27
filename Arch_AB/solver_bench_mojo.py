"""numba vs C++ vs Mojo alpha-beta solver on the same run-3 positions. Results must match exactly.

    python -m Arch_AB.solver_bench_mojo [--per-group 40] [--budget 300000] [--max-depth 60]
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from Arch_AB.solver_bench import ROOT, load_positions, run
from Quoridor.solver import CppSolver, Solver

MOJO_BIN = Path.home() / "mojo_lab" / "solver_bin"
TT_BITS = 20


def run_mojo(positions, zob, max_depth, budget):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        blob = bytearray(np.int32(len(positions)).tobytes())
        for board, player in positions:
            blob += np.int8(player).tobytes() + np.ascontiguousarray(board, dtype=np.int8).tobytes()
        (tmp / "positions.bin").write_bytes(bytes(blob))
        (tmp / "zobrist.bin").write_bytes(zob.astype("<u8").tobytes())
        subprocess.run([str(MOJO_BIN), str(tmp / "positions.bin"), str(tmp / "zobrist.bin"), str(tmp / "out.txt"),
                        str(max_depth), str(budget), str(TT_BITS)], check=True)
        lines = (tmp / "out.txt").read_text().split("\n")
    results = []
    for line in lines[:len(positions)]:
        proven, score, move, nodes, depth = map(int, line.split())
        results.append((bool(proven), score, move, nodes, depth))
    return results, int(lines[len(positions)].split()[1]) / 1e9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-group", type=int, default=40)
    parser.add_argument("--budget", type=int, default=300_000)
    parser.add_argument("--max-depth", type=int, default=60)
    args = parser.parse_args()
    groups = load_positions(args.per_group)
    settings = dict(tt_bits=TT_BITS, max_depth=args.max_depth, node_budget=args.budget)
    numba_solver, cpp_solver = Solver(**settings), CppSolver(**settings)
    numba_solver.raw(*groups[0][0])
    report = {}
    for total, positions in groups.items():
        numba_results, numba_s = run(numba_solver, positions)
        cpp_results, cpp_s = run(cpp_solver, positions)
        mojo_results, mojo_s = run_mojo(positions, numba_solver.zob, args.max_depth, args.budget)
        nodes = sum(r[3] for r in numba_results)
        row = dict(positions=len(positions), proven=round(np.mean([r[0] for r in numba_results]), 3),
                   cpp_mismatches=sum(a != b for a, b in zip(numba_results, cpp_results)),
                   mojo_mismatches=sum(a != b for a, b in zip(numba_results, mojo_results)), total_nodes=nodes)
        for name, seconds in (("numba", numba_s), ("cpp", cpp_s), ("mojo", mojo_s)):
            row[f"{name}_ms_per_solve"] = round(1e3 * seconds / len(positions), 3)
            row[f"{name}_mnodes_per_s"] = round(nodes / seconds / 1e6, 3)
        report[f"{total}_walls"] = row
        print(f"{total} walls left:", json.dumps(row), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "solver_bench_mojo.json").write_text(json.dumps(dict(settings, report=report), indent=1))


if __name__ == "__main__":
    main()
