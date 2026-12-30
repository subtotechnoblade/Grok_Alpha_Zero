"""Does a bigger network learn more from the same self-play data? Run from the repo root, in WSL:

    python -m Connect4.benchmark.capacity_test --data_run ~/grok_runs/connect4_bench3/Grok_Zero_Train --last_gen 29 \
        --nets 4x64 8x64 8x128 --name bench3

Each net (blocks x filters) is trained from scratch on generations 1..last_gen of an existing run with the pipeline's
own retrain path, then scored on the dev set. Results: Connect4/benchmark/results/<name>/capacity_test.json
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Connect4.benchmark import engine, score

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_run", required=True)
    parser.add_argument("--last_gen", type=int, required=True)
    parser.add_argument("--nets", nargs="+", default=["4x64", "8x64", "8x128"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--sims", type=int, default=250)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    import pipeline
    game_class, build_model, (build_config, train_config, optimizer_config), _ = pipeline.load_game("Connect4")
    data_run, last = Path(os.path.expanduser(args.data_run)), args.last_gen
    positions = score.load_set("dev", HERE / "testset")
    out_path = HERE / "results" / args.name / "capacity_test.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for net in args.nets:
        blocks, filters = (int(x) for x in net.split("x"))
        run = Path(os.path.expanduser(f"~/grok_runs/connect4_captest/{args.name}_{net}/Grok_Zero_Train"))
        for gen in range(1, last + 1):
            os.makedirs(run / str(gen), exist_ok=True)
            link = run / str(gen) / "Self_Play_Data.h5"
            if not link.exists():
                os.symlink(data_run / str(gen) / "Self_Play_Data.h5", link)
        configs = ({**build_config, "num_filters": filters},
                   train_config.replace(regrow_network=True, network_schedule=((blocks, last + 1),),
                                        retrain_budget=float(last), retrain_epochs=args.epochs, max_sample_weight=32,
                                        total_generations=last + 2),
                   optimizer_config)
        start = time.time()
        if not (run / str(last + 1) / "model.onnx").exists():
            for target, extra in ((pipeline.Train_NN, (configs, last, pipeline.gen_path(run, last),
                                                        pipeline.gen_path(run, last + 1), str(run))),
                                  (pipeline.Create_onnx, (pipeline.configs_for(configs, last + 1),
                                                          pipeline.gen_path(run, last + 1)))):
                p = mp.Process(target=target, args=(game_class, build_model, *extra))
                p.start()
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError(f"{target.__name__} failed for {net}")
        train_seconds = time.time() - start
        rows = score.run_positions(positions, engine.model_path(run, last + 1), args.sims, args.workers, 20261229)
        network = score.summarise(positions, [r["network_move"] for r in rows])
        search = score.summarise(positions, [r.get("search_move") for r in rows])
        results[net] = {"blocks": blocks, "filters": filters, "epochs": args.epochs, "data_run": str(data_run),
                        "generations": [1, last], "train_seconds": round(train_seconds, 1),
                        "network": network, "search": search}
        out_path.write_text(json.dumps(results, indent=1))
        print(f"{net}: network {network['main']['accuracy']:.4f}  search {search['main']['accuracy']:.4f}  "
              f"(dev, {search['main']['positions']} positions)  trained in {train_seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
