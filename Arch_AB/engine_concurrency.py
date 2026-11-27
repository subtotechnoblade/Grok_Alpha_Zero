"""Aggregate TensorRT throughput when N processes call the engine at once, each with its own session.

    python -m Arch_AB.engine_concurrency [--batch 64] [--seconds 10]
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ENGINE = (ROOT.parent / "Quoridor" / "Grok_Zero_Train" / "1" / "TRT_cache").as_posix()


def caller(batch, seconds, ready, go, out):
    import onnxruntime as rt
    from Client_Server import preload_gpu_dlls
    preload_gpu_dlls()
    dims = "9x9x20"
    session = rt.InferenceSession(f"{ENGINE}/model_ctx.onnx", providers=[("TensorrtExecutionProvider", {
        "trt_engine_cache_enable": True, "trt_dump_ep_context_model": True, "trt_builder_optimization_level": 5,
        "trt_auxiliary_streams": 0, "trt_fp16_enable": True, "trt_ep_context_file_path": f"{ENGINE}/",
        "trt_profile_min_shapes": f"inputs:1x{dims}", "trt_profile_max_shapes": f"inputs:384x{dims}",
        "trt_profile_opt_shapes": f"inputs:384x{dims}"}), "CUDAExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    x = np.random.default_rng().integers(0, 3, (batch, 9, 9, 20), dtype=np.uint8)
    for _ in range(50):
        session.run(names, {"inputs": x})
    ready.release()
    go.wait()
    calls, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        session.run(names, {"inputs": x})
        calls += 1
    out.put((calls, time.perf_counter() - start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    ctx = mp.get_context("spawn")
    for n in (1, 2, 3, 4):
        ready, go, out = ctx.Semaphore(0), ctx.Event(), ctx.Queue()
        procs = [ctx.Process(target=caller, args=(args.batch, args.seconds, ready, go, out)) for _ in range(n)]
        for p in procs:
            p.start()
        for _ in range(n):
            ready.acquire()
        go.set()
        results = [out.get() for _ in range(n)]
        for p in procs:
            p.join()
        rows = sum(c * args.batch / s for c, s in results)
        ms = np.mean([1e3 * s / c for c, s in results])
        row = dict(processes=n, batch=args.batch, rows_per_s=round(rows), ms_per_call=round(float(ms), 2))
        print(json.dumps(row), flush=True)
        with open(ROOT / "results" / "engine_concurrency.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
