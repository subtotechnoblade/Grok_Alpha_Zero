"""Stopping rule for a staged run. Exit code 3 means stop.

    python -m Connect4.benchmark.stop_check --name bench4 --step 5 --upto 20

Generations are grouped in blocks of --step. Stop once --upto >= --min_gen and neither of the last two blocks
beats the best earlier block on mean dev accuracy, network-only or with search.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--upto", type=int, required=True)
    parser.add_argument("--sims", type=int, default=250)
    parser.add_argument("--min_gen", type=int, default=15)
    args = parser.parse_args()

    folder = HERE / "results" / args.name / f"dev_sims{args.sims}"
    blocks = []
    for last in range(args.step, args.upto + 1, args.step):
        scores = [json.loads((folder / f"gen_{g}.json").read_text()) for g in range(last - args.step + 1, last + 1)]
        blocks.append((last, sum(s["network"]["main"]["accuracy"] for s in scores) / len(scores),
                       sum(s["search"]["main"]["accuracy"] for s in scores) / len(scores)))
    last, network, search = blocks[-1]
    print(f"generations {last - args.step + 1}-{last}: dev network {network:.4f}  search {search:.4f}", end="")
    stop = False
    if args.upto >= args.min_gen and len(blocks) >= 3:
        best_network = max(b[1] for b in blocks[:-2])
        best_search = max(b[2] for b in blocks[:-2])
        stop = all(b[1] <= best_network and b[2] <= best_search for b in blocks[-2:])
    print("  -> STOP (two blocks with no new best)" if stop else "  -> continue")
    sys.exit(3 if stop else 0)


if __name__ == "__main__":
    main()
