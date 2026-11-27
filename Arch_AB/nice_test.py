"""Self-play throughput with the workers niced below the inference server.

    python -m Arch_AB.nice_test [--nice 10] [--workers 24] [--positions 15000]
"""
import argparse
import os

import Self_Play
from Arch_AB import k_test

original_task = Self_Play.self_play_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nice", type=int, default=10)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--positions", type=int, default=15000)
    args = parser.parse_args()

    def niced_task(*a, **kw):
        os.nice(args.nice)
        return original_task(*a, **kw)

    Self_Play.self_play_task = niced_task
    k_test.run_self_play.__globals__["self_play_task"] = niced_task
    k_test.run(16, args.positions, args.workers)


if __name__ == "__main__":
    main()
