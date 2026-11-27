"""Time per TensorRT call against batch size, with and without the host copies.

    python -m Arch_AB.engine_bench [--generation 1]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "Quoridor" / "Grok_Zero_Train"
BATCHES = (1, 8, 16, 32, 64, 88, 128, 192, 256, 384)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=int, default=1)
    args = parser.parse_args()
    import onnxruntime as rt
    from Client_Server import preload_gpu_dlls
    preload_gpu_dlls()
    engine = (RUN / str(args.generation) / "TRT_cache").as_posix()
    dims = "9x9x20"
    session = rt.InferenceSession(f"{engine}/model_ctx.onnx", providers=[("TensorrtExecutionProvider", {
        "trt_engine_cache_enable": True, "trt_dump_ep_context_model": True, "trt_builder_optimization_level": 5,
        "trt_auxiliary_streams": 0, "trt_fp16_enable": True, "trt_ep_context_file_path": f"{engine}/",
        "trt_profile_min_shapes": f"inputs:1x{dims}", "trt_profile_max_shapes": f"inputs:384x{dims}",
        "trt_profile_opt_shapes": f"inputs:384x{dims}"}), "CUDAExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    rng = np.random.default_rng(0)
    rows = []
    for batch in BATCHES:
        x = rng.integers(0, 3, (batch, 9, 9, 20), dtype=np.uint8)
        for _ in range(30):
            session.run(names, {"inputs": x})
        iterations = 300
        start = time.perf_counter()
        for _ in range(iterations):
            session.run(names, {"inputs": x})
        ms = 1e3 * (time.perf_counter() - start) / iterations
        rows.append(dict(batch=batch, ms_per_call=round(ms, 3), us_per_row=round(1e3 * ms / batch, 1),
                         rows_per_s=round(1e3 * batch / ms)))
        print(json.dumps(rows[-1]), flush=True)
    with open(ROOT / "results" / "engine_bench.jsonl", "a") as f:
        f.write(json.dumps(dict(generation=args.generation, rows=rows)) + "\n")


if __name__ == "__main__":
    main()
