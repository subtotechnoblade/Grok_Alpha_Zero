"""Collect a run's scores into one table and chart. Run from the repo root:

    python -m Connect4.benchmark.report --name bench1 --set test --sims 250
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent


def pct(block):
    return "" if not block else f"{100 * block['accuracy']:.1f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--set", default="test", choices=["test", "dev"])
    parser.add_argument("--sims", type=int, default=250)
    args = parser.parse_args()
    run_dir = HERE / "results" / args.name
    out_dir = run_dir / f"{args.set}_sims{args.sims}"

    seconds = defaultdict(float)
    timing = run_dir / "timing.csv"
    if timing.exists():
        for row in csv.DictReader(open(timing)):
            produced = int(row["generation_folder"]) + (row["stage"] == "run_self_play")
            seconds[produced] += float(row["seconds"])

    rows = []
    for path in sorted(out_dir.glob("gen_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        gen, entry = int(path.stem.split("_")[1]), json.loads(path.read_text())
        net, search = entry["network"], entry["search"]
        rows.append({"generation": gen, "games_so_far": "",
                     "network_main": pct(net["main"]), "search_main": pct(search["main"]),
                     "network_ci95": "-".join(f"{100 * x:.1f}" for x in net["main"]["ci95"]),
                     "search_ci95": "-".join(f"{100 * x:.1f}" for x in search["main"]["ci95"]),
                     "search_wrong": search["main"]["positions"] - search["main"]["correct"],
                     "main_positions": search["main"]["positions"],
                     "network_all": pct(net["all"]), "search_all": pct(search["all"]),
                     **{f"search_ply_{k.split('ply_')[1]}": pct(v) for k, v in search.items() if "ply_" in k},
                     "minutes_to_make": f"{seconds[gen] / 60:.1f}" if gen in seconds else ""})
    record = run_dir / "run_record.json"
    if record.exists():
        games = json.loads(record.read_text())["config"]["train_config"]["games_per_generation"]
        for row in rows:
            row["games_so_far"] = row["generation"] * games
    if rows:
        with open(out_dir / "curve.csv", "w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
        print(f"{'gen':>4} {'games':>6} {'network':>8} {'search':>7} {'wrong':>6} {'min':>5}")
        for row in rows:
            print(f"{row['generation']:>4} {row['games_so_far']:>6} {row['network_main']:>8} {row['search_main']:>7} "
                  f"{row['search_wrong']:>6} {row['minutes_to_make']:>5}")

    baselines = out_dir / "baselines.json"
    if baselines.exists():
        b = json.loads(baselines.read_text())
        print(f"random move {100 * b['random_move']['main']['accuracy']:.1f}   search without a network "
              f"{100 * b['no_network_search']['main_mean']:.1f} "
              f"({', '.join(pct(r['main']) for r in b['no_network_search']['repeats'])})")
    for path in sorted(run_dir.glob("vs_solver*.json")):
        m = json.loads(path.read_text())
        print(f"{path.stem}: win {m['win']} draw {m['draw']} loss {m['loss']} of {m['games']}, "
              f"{m['distinct_games']} distinct games")
    if seconds:
        print(f"training wall time {sum(seconds.values()) / 3600:.2f} h over {len(seconds)} generation steps")

    if len(rows) > 1:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5))
        gens = [r["generation"] for r in rows]
        ax.plot(gens, [float(r["search_main"]) for r in rows], marker="o", label=f"search, {args.sims} sims")
        ax.plot(gens, [float(r["network_main"]) for r in rows], marker="o", label="network only")
        if baselines.exists():
            ax.axhline(100 * b["no_network_search"]["main_mean"], ls="--", c="gray", label="search, no network")
            ax.axhline(100 * b["random_move"]["main"]["accuracy"], ls=":", c="gray", label="random move")
        ax.set_xlabel("generation")
        ax.set_ylabel("solver-correct moves, %")
        ax.set_title(f"Connect 4, {rows[0]['main_positions']} solved positions with at least one wrong move ({args.set})")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / "curve.png", dpi=150)


if __name__ == "__main__":
    main()
