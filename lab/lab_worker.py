"""Self play on a lab PC: plays games with the shared folder's model.onnx and drops finished shards next to it.

python lab_worker.py --shared <shared folder> [--game Gomoku] [--model model.onnx] [--generation N] [--workers N] [--cpu]

Every run gets its own folder, <shared>/<PC>-<date>-<time>/, holding shard_00000.h5, shard_00001.h5, ...
Games are written to a local file. As soon as a game finishes, that file is swapped for a fresh one under the
workers' write lock and copied into the shared folder under a .partial name, then renamed once complete, so a
shard there is never half written. Ctrl+C keeps every finished game."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import time
import warnings
from datetime import datetime
from pathlib import Path

import h5py as h5
import numpy as np

LOCAL = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GrokZeroLab"
HARDWARE_PS = ("$c = Get-CimInstance Win32_Processor | Select-Object -First 1 Name, NumberOfCores, "
               "NumberOfLogicalProcessors; $m = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; "
               "$g = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }); "
               "@{cpu = $c.Name; cores = $c.NumberOfCores; threads = $c.NumberOfLogicalProcessors; ram = $m; "
               "gpus = $g} | ConvertTo-Json -Compress")


def hardware():
    try:
        result = subprocess.run(["powershell", "-NoProfile", "-Command", HARDWARE_PS], capture_output=True,
                                text=True, timeout=30)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"cpu": "unknown", "cores": "?", "threads": os.cpu_count(), "ram": 0, "gpus": []}


def report(model, use_gpu, workers, leaves, bucket_step, threads):
    import onnxruntime as rt
    hw = hardware()
    available = rt.get_available_providers()
    print(f"CPU   : {hw['cpu']} ({hw['cores']} cores, {hw['threads']} threads)", flush=True)
    print(f"RAM   : {int(hw['ram'] or 0) / 2 ** 30:.1f} GB", flush=True)
    for i, gpu in enumerate(hw["gpus"] or ["none found"]):
        print(f"GPU {i} : {gpu}", flush=True)
    print(f"onnxruntime {rt.__version__}, providers available: {', '.join(available)}", flush=True)
    if use_gpu and "DmlExecutionProvider" not in available:
        print("DirectML is not available here, falling back to the CPU", flush=True)
        use_gpu = False
    candidates = [["CPUExecutionProvider"]]
    if "DmlExecutionProvider" in available:
        candidates.append(["DmlExecutionProvider", "CPUExecutionProvider"])
    for providers in candidates:
        options = rt.SessionOptions()
        if threads and providers == candidates[0]:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        session = rt.InferenceSession(str(model), sess_options=options, providers=providers)
        provider = session.get_providers()[0]
        if provider == "CPUExecutionProvider":
            provider = f"CPU, {threads or 'all'} threads"
        if any("float16" in o.type for o in session.get_outputs()) and providers == candidates[0]:
            print("WARNING: model.onnx is mixed float16, which is ~5x slower on the CPU. "
                  "Use model_fp32.onnx or model_int8.onnx from lab/make_lab_models.py", flush=True)
        spec = session.get_inputs()[0]
        dtype = np.uint8 if "uint8" in spec.type else np.int8 if "int8" in spec.type else np.float32
        for rows in (leaves, leaves * workers):
            batch = np.zeros((rows, *spec.shape[1:]), dtype=dtype)
            session.run(None, {spec.name: batch})
            start = time.perf_counter()
            for _ in range(20):
                session.run(None, {spec.name: batch})
            print(f"benchmark {provider:22s} batch {rows:4d}: {(time.perf_counter() - start) / 20 * 1000:7.1f} ms",
                  flush=True)
        del session
    used = "DmlExecutionProvider" if use_gpu else "CPUExecutionProvider"
    print(f"self play inference will use {used}", flush=True)
    if used == "DmlExecutionProvider":
        from Client_Server import BucketedEngine
        sizes = sorted(set(BucketedEngine._default_buckets(leaves * workers, bucket_step)))
        print(f"DirectML server: {len(sizes)} sessions, one per batch size {sizes[:6]}... up to {sizes[-1]}",
              flush=True)
    return use_gpu


def new_dataset(folder):
    with h5.File(folder / "Self_Play_Data.h5", "w", libver="latest") as file:
        file.create_dataset("game_stats", maxshape=(6,), dtype=np.uint32, data=np.zeros(6))


def publish(local, target, attrs):
    with h5.File(local, "a") as file:
        stats = file["game_stats"][:]
        file.attrs.update({**attrs, "games": int(stats[2]), "positions": int(stats[1])})
    partial = target.with_name(target.name + ".partial")
    shutil.copyfile(local, partial)
    for _ in range(30):
        try:
            os.replace(partial, target)
            break
        except PermissionError:
            time.sleep(1)
    else:
        print(f"could not rename {partial.name}, OneDrive may be holding it; the data is complete", flush=True)
    local.unlink()
    return int(stats[2]), int(stats[1])


def save(local, out, shard, attrs, totals, started):
    if not local.exists():
        return shard
    with h5.File(local, "r") as file:
        games = int(file["game_stats"][2])
    if games == 0:
        local.unlink()
        return shard
    games, positions = publish(local, out / f"shard_{shard:05d}.h5", {**attrs, "shard": shard})
    totals[0] += games
    totals[1] += positions
    minutes = (time.time() - started) / 60
    print(f"saved shard_{shard:05d}.h5: {games} game(s), {positions} positions | total {totals[0]} games, "
          f"{totals[1]} positions in {minutes:.1f} min ({totals[1] / max(minutes, 1e-6):.0f} positions/min)",
          flush=True)
    return shard + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=Path, required=True, help="the shared folder holding model.onnx")
    parser.add_argument("--generation", type=int, default=1, help="label only, stored in every shard")
    parser.add_argument("--game", default="Gomoku", choices=["Gomoku", "Quoridor"])
    parser.add_argument("--model", default="model.onnx", help="file in the shared folder to play with")
    parser.add_argument("--workers", type=int, default=None, help="default: num_workers from <game>/config.py")
    parser.add_argument("--shard_positions", type=int, default=1_000_000_000)
    parser.add_argument("--cpu", action="store_true", help="run the network on the CPU instead of DirectML")
    parser.add_argument("--bucket_step", type=int, default=16, help="rows between DirectML session batch sizes")
    parser.add_argument("--k", type=int, default=None, help="leaves per batch, default from <game>/config.py")
    parser.add_argument("--sims", type=int, default=None, help="full search sims, default from <game>/config.py")
    parser.add_argument("--threads", type=int, default=0, help="CPU inference threads, 0 = every core")
    parser.add_argument("--openvino", action="store_true",
                        help="CPU inference through OpenVINO (needs onnxruntime-openvino, see run_lab.bat)")
    parser.add_argument("--per_worker", action="store_true",
                        help="each worker runs its own CPU session with --threads threads instead of one shared server")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", message="Generation ended")
    import importlib
    qc = importlib.import_module(f"{args.game}.config")
    game_class = getattr(importlib.import_module(f"{args.game}.game"), args.game)
    from Self_Play import run_self_play

    machine = socket.gethostname()
    run_id = f"{machine}-{datetime.now():%Y%m%d-%H%M%S}"
    workers = args.workers or qc.train_config["num_workers"]
    leaves = args.k or qc.train_config.get("leaves_per_batch", 1)
    sims = args.sims or qc.train_config["MCTS_iteration_limit"]
    folder = LOCAL / "runs" / run_id / str(args.generation)
    folder.mkdir(parents=True)
    shutil.copyfile(args.shared / args.model, folder / "model.onnx")
    out = args.shared / run_id
    out.mkdir(parents=True, exist_ok=True)

    print(f"=== {run_id}: {args.game} {args.model}, generation {args.generation}, {workers} self play workers, "
          f"k={leaves}, {sims} sims, "
          f"cheap {qc.train_config['cheap_sims']} sims ===", flush=True)
    use_gpu = report(folder / "model.onnx", not args.cpu, workers, leaves, args.bucket_step, args.threads)
    print(f"every finished game is saved to {out}", flush=True)

    train_config = qc.train_config.replace(num_workers=workers, use_tensorrt=False, use_gpu=use_gpu,
                                           positions_per_generation=args.shard_positions,
                                           dml_bucket_step=args.bucket_step, leaves_per_batch=leaves,
                                           MCTS_iteration_limit=sims, cpu_inference_threads=args.threads,
                                           use_inference_server=not args.per_worker, use_openvino=args.openvino)
    if args.openvino and not use_gpu:
        import onnxruntime as rt
        found = "OpenVINOExecutionProvider" in rt.get_available_providers()
        print(f"self play inference will use {'OpenVINO on the CPU' if found else 'the default CPU path (OpenVINO not found)'}",
              flush=True)
    configs = (qc.build_config, train_config, qc.optimizer_config)
    attrs = {"generation": args.generation, "machine": machine, "run": run_id}
    shard, totals, started = 0, [0, 0], time.time()
    local, pending = folder / "Self_Play_Data.h5", folder / "pending.h5"

    def publish_finished(lock):
        nonlocal shard
        with lock:
            os.replace(local, pending)
            new_dataset(folder)
        shard = save(pending, out, shard, attrs, totals, started)

    try:
        while True:
            new_dataset(folder)
            run_self_play(game_class, configs, str(folder), on_progress=publish_finished)
            shard = save(local, out, shard, attrs, totals, started)
            print("\nCtrl+C: the workers stopped, finished games are saved", flush=True)
            break
    except KeyboardInterrupt:
        print("\nCtrl+C: saving the games already finished...", flush=True)
        shard = save(pending, out, shard, attrs, totals, started)
        shard = save(local, out, shard, attrs, totals, started)
    shutil.rmtree(folder.parent, ignore_errors=True)
    print(f"stopped cleanly, {shard} shard(s) in {out}", flush=True)


if __name__ == "__main__":
    main()
