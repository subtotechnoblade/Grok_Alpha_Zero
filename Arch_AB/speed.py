"""TensorRT throughput per candidate, with the self-play provider options.

    python -m Arch_AB.speed export name [name ...]   (TensorFlow, CPU only)
    python -m Arch_AB.speed bench name [name ...] [--int8]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ONNX_DIR = ROOT / "onnx"
RESULTS = ROOT / "results" / "speed.jsonl"
BOARD = (9, 9)
BASE_PLANES = 14
POLICY = 243
MAX_BATCH = 192


def input_shape(spec):
    from Arch_AB.features import NUM_WALL_PLANES
    return (*BOARD, BASE_PLANES + (NUM_WALL_PLANES if spec.get("wall_planes") else 0))


def export(names, weights=None, mixed=True, suffix=""):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from Arch_AB.models import build
    from Arch_AB.specs import get_spec
    from To_Onnx import convert_to_onnx
    tf.keras.mixed_precision.set_global_policy("mixed_float16" if mixed else "float32")
    ONNX_DIR.mkdir(exist_ok=True)
    for name in names:
        spec = get_spec(name)
        shape = input_shape(spec)
        model = build(shape, POLICY, spec)
        if weights:
            model.load_weights(weights)
        dtype = spec.get("input_dtype", "float16" if spec.get("input_fp16") else "float32")
        signature = [tf.TensorSpec((None, *shape), getattr(tf, dtype), name="inputs")]
        convert_to_onnx(model, signature, str(ONNX_DIR / f"{name}{suffix}.onnx"))
        print(name, f"{model.count_params():,} params", flush=True)


def providers(cache_dir, shape, int8=False):
    dims = "x".join(map(str, shape))
    options = {
        "trt_engine_cache_enable": True,
        "trt_builder_optimization_level": 5,
        "trt_auxiliary_streams": 0,
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(ROOT / "onnx") + "/",
        "trt_engine_cache_path": str(cache_dir),
        "trt_profile_min_shapes": f"inputs:1x{dims}",
        "trt_profile_max_shapes": f"inputs:{MAX_BATCH}x{dims}",
        "trt_profile_opt_shapes": f"inputs:{MAX_BATCH}x{dims}",
        "trt_fp16_enable": True,
    }
    if int8:
        options["trt_int8_enable"] = True
    return [("TensorrtExecutionProvider", options), "CUDAExecutionProvider"]


def session(onnx_path, shape, int8=False):
    import onnxruntime as rt
    cache_dir = ROOT / "onnx" / "trt" / Path(onnx_path).stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    return rt.InferenceSession(str(onnx_path), providers=providers(cache_dir, shape, int8))


def time_session(sess, shape, batch, iterations):
    dtype = {"tensor(float16)": np.float16, "tensor(uint8)": np.uint8, "tensor(int8)": np.int8}.get(sess.get_inputs()[0].type, np.float32)
    x = np.random.randint(-1, 3, (batch, *shape)).astype(np.int8).view(np.uint8) if dtype == np.uint8 \
        else np.random.uniform(-1, 2, (batch, *shape)).astype(dtype)
    for _ in range(300):
        sess.run(["policy", "value"], {"inputs": x})
    best = 0.0
    for _ in range(3):
        s = time.perf_counter()
        for _ in range(iterations):
            sess.run(["policy", "value"], {"inputs": x})
        best = max(best, batch * iterations / (time.perf_counter() - s))
    return best


def bench(names, int8=False):
    from Arch_AB.specs import get_spec
    RESULTS.parent.mkdir(exist_ok=True)
    for name in names:
        spec = get_spec(name.removesuffix("_int8"))
        shape = input_shape(spec)
        path = ONNX_DIR / f"{name}.onnx"
        s = time.perf_counter()
        sess = session(path, shape, int8)
        built = time.perf_counter() - s
        row = dict(name=name, int8=int8, build_s=round(built, 1),
                   pos_s_192=round(time_session(sess, shape, MAX_BATCH, 1500)),
                   pos_s_64=round(time_session(sess, shape, 64, 1500)),
                   pos_s_8=round(time_session(sess, shape, 8, 1500)))
        print(json.dumps(row), flush=True)
        with open(RESULTS, "a") as f:
            f.write(json.dumps(row) + "\n")


def interleave(names, rounds=7, iterations=400):
    from Arch_AB.specs import get_spec
    shapes = {name: input_shape(get_spec(name)) for name in names}
    sessions = {name: session(ONNX_DIR / f"{name}.onnx", shapes[name]) for name in names}
    samples = {(name, batch): [] for name in names for batch in (MAX_BATCH, 64, 8)}
    for _ in range(rounds):
        for batch in (MAX_BATCH, 64, 8):
            for name in names:
                sess, shape = sessions[name], shapes[name]
                dtype = {"tensor(float16)": np.float16, "tensor(uint8)": np.uint8, "tensor(int8)": np.int8}.get(sess.get_inputs()[0].type,
                                                                                        np.float32)
                x = np.random.randint(0, 3, (batch, *shape)).astype(dtype)
                for _ in range(50):
                    sess.run(["policy", "value"], {"inputs": x})
                s = time.perf_counter()
                for _ in range(iterations):
                    sess.run(["policy", "value"], {"inputs": x})
                samples[(name, batch)].append(batch * iterations / (time.perf_counter() - s))
    reference = names[0]
    for name in names:
        row = dict(name=name, **{f"pos_s_{b}": round(float(np.median(samples[(name, b)]))) for b in (MAX_BATCH, 64, 8)})
        row.update({f"vs_ref_{b}": round(float(np.median(samples[(name, b)]) / np.median(samples[(reference, b)])), 3)
                    for b in (MAX_BATCH, 64, 8)})
        print(json.dumps(row), flush=True)
        with open(RESULTS.parent / "speed_interleaved.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    mode, names = sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")]
    if mode == "export":
        export(names)
    elif mode == "interleave":
        interleave(names)
    else:
        bench(names, int8="--int8" in sys.argv)
