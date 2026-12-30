"""Train Connect 4 for a fixed number of generations and record what the run used. Run from the repo root, in WSL:

    python -m Connect4.benchmark.train --generations 30 --name run1

Same pipeline and Connect4/config.py as `python pipeline.py --game Connect4`; total_generations and any --set
overrides are applied on top and logged. Stage times go to timing.csv.
The record goes to Connect4/benchmark/results/<name>/run_record.json before the first generation starts.
"""
import argparse
import ast
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HERE = Path(__file__).parent
GIT = ("git", "-c", "core.filemode=false", "-c", "core.autocrlf=input")


def sh(*cmd):
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as error:
        return f"unavailable: {error}"


def versions():
    out = {"python": platform.python_version()}
    for name in ("numpy", "numba", "tensorflow", "onnxruntime-gpu", "h5py"):
        try:
            out[name] = metadata.version(name)
        except Exception as error:
            out[name] = f"unavailable: {error}"
    return out


def plain(value):
    if callable(value):
        return getattr(value, "__name__", str(value))
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def timed(stage, fn, path):
    def wrapper(*args, **kwargs):
        start = time.time()
        try:
            return fn(*args, **kwargs)
        finally:
            folder = next((Path(a).name for a in reversed(args)
                           if isinstance(a, (str, Path)) and Path(a).name.isdigit()), "")
            with open(path, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{stage},{folder},{time.time() - start:.1f}\n")
    return wrapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--set", nargs=2, action="append", default=[], metavar=("PARAM", "VALUE"),
                        help="train_config override, value read as a Python literal")
    parser.add_argument("--opt", nargs=2, action="append", default=[], metavar=("KEY", "VALUE"),
                        help="optimizer_config override, value read as a Python literal")
    parser.add_argument("--build", nargs=2, action="append", default=[], metavar=("KEY", "VALUE"),
                        help="build_config override, value read as a Python literal")
    parser.add_argument("--lr", nargs=3, type=float, default=None, metavar=("PEAK", "DROP", "EVERY"),
                        help="lr = PEAK / DROP ** (generation // EVERY), replacing the schedule in Connect4/config.py")
    parser.add_argument("--stopping_rule", default="")
    args = parser.parse_args()

    import pipeline
    from Connect4 import config as c4
    game_class, build_model, configs, run_dir = pipeline.load_game("Connect4")
    build_config, train_config, optimizer_config = configs
    overrides = {"total_generations": args.generations, **{k: ast.literal_eval(v) for k, v in args.set}}
    train_config = train_config.replace(**overrides)
    build_overrides = {k: ast.literal_eval(v) for k, v in args.build}
    build_config = {**build_config, **build_overrides}
    optimizer_overrides = {k: ast.literal_eval(v) for k, v in args.opt}
    optimizer_config = {**optimizer_config, **optimizer_overrides}
    lr = {"peak": c4.PEAK_LR, "drop": c4.LR_DROP, "every": c4.LR_DROP_EVERY}
    if args.lr:
        lr = {"peak": args.lr[0], "drop": args.lr[1], "every": int(args.lr[2])}

        def lr_schedule(generation):
            from Net.Schedules import step_decay_lr
            return step_decay_lr(generation, lr["peak"], drop=lr["drop"], every=lr["every"])
        optimizer_config["kwargs"] = {**optimizer_config["kwargs"], "learning_rate": lr_schedule}
    configs = (build_config, train_config, optimizer_config)

    out_dir = HERE / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    testset = HERE / "testset" / "meta.json"
    diff = sh(*GIT, "diff", "HEAD", "--", ".", ":(exclude)tmp")
    (out_dir / "uncommitted.patch").write_text(diff + "\n")
    record_path = out_dir / "run_record.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"starts": []}
    record["starts"].append(time.strftime("%Y-%m-%d %H:%M:%S %z"))
    record.update({
        "run_dir": str(Path(run_dir).resolve()),
        "generations": args.generations,
        "overrides_to_Connect4_config": overrides,
        "overrides_to_optimizer_config": optimizer_overrides,
        "overrides_to_build_config": build_overrides,
        "stopping_rule": args.stopping_rule,
        "hardware": {"cpu": sh("bash", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
                     "logical_cpus": sh("nproc"),
                     "memory": sh("bash", "-c", "grep MemTotal /proc/meminfo").replace("MemTotal:", "").strip(),
                     "gpu": sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                               "--format=csv,noheader"),
                     "os": f"{platform.system()} {platform.release()}"},
        "versions": versions(),
        "git": {"head": sh(*GIT, "rev-parse", "HEAD"), "branch": sh(*GIT, "branch", "--show-current"),
                "status": sh(*GIT, "status", "--short", "--", ".", ":(exclude)tmp").splitlines(),
                "uncommitted_patch": "uncommitted.patch",
                "benchmark_files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                           for f in sorted(HERE.glob("*.*")) if f.suffix in (".py", ".sh")}},
        "config": {"build_config": plain(build_config), "train_config": plain(dict(train_config)),
                   "optimizer_config": plain(optimizer_config),
                   "lr_schedule": lr},
        "seeds": {"self_play_and_training": "not seeded: each worker calls np.random.seed() from OS entropy, "
                                            "so a rerun gives a different run",
                  "test_set_and_scoring": "fixed, see testset/meta.json and the score.py --seed default"},
        "testset_sha256": json.loads(testset.read_text())["sha256"] if testset.exists() else None,
    })
    record_path.write_text(json.dumps(record, indent=1))

    timing = out_dir / "timing.csv"
    if not timing.exists():
        timing.write_text("finished,stage,generation_folder,seconds\n")
    for stage in ("run_self_play", "Train_NN", "Create_onnx", "cache_tensorrt", "compute_speed"):
        setattr(pipeline, stage, timed(stage, getattr(pipeline, stage), timing))

    print(f"Training Connect4 for {args.generations} generations, output goes to {run_dir}", flush=True)
    train_config.explain()
    pipeline.Run(game_class, build_model, configs, run_dir)


if __name__ == "__main__":
    main()
