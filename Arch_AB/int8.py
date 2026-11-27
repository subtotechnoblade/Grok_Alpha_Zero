"""INT8 (explicit QDQ) versions of a candidate: speed, and accuracy against its fp16 engine.

    python -m Arch_AB.int8 export name [--weights path]   (TensorFlow, CPU only, float32 graph)
    python -m Arch_AB.int8 quantize name
    python -m Arch_AB.int8 accuracy name                  (fp16 vs int8 TensorRT on the test set)
"""
import json
import sys

import numpy as np

from Arch_AB.speed import ONNX_DIR, RESULTS, export, input_shape, session

CALIBRATION_ROWS = 4096


def states_for(spec, split):
    from Arch_AB.train_ab import DATA
    data = np.load(DATA)
    states = data[f"{split}_states"]
    if spec.get("wall_planes"):
        states = np.concatenate([states, data[f"{split}_walls"]], axis=-1)
    return states.astype(np.float32), data[f"{split}_policies"], data[f"{split}_values"], data[f"{split}_weights"]


def quantize(name):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from Arch_AB.specs import get_spec
    states = states_for(get_spec(name), "train")[0]
    rows = states[np.random.default_rng(0).choice(len(states), CALIBRATION_ROWS, replace=False)]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter([{"inputs": rows[i:i + 256]} for i in range(0, len(rows), 256)])

        def get_next(self):
            return next(self.batches, None)

    source, prepped = ONNX_DIR / f"{name}_fp32.onnx", ONNX_DIR / f"{name}_fp32_prep.onnx"
    quant_pre_process(str(source), str(prepped), skip_symbolic_shape=True)
    quantize_static(str(prepped), str(ONNX_DIR / f"{name}_int8.onnx"), Reader(),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                   "CalibPercentile": 99.99, "QuantizeBias": False})


def losses(sess, states, policies, values, weights):
    ce, se = [], []
    for i in range(0, len(states), 192):
        p, v = sess.run(["policy", "value"], {"inputs": states[i:i + 192]})
        ce.append(-(policies[i:i + 192] * np.log(np.clip(p, 1e-12, 1))).sum(1))
        se.append(((v - values[i:i + 192]) ** 2).ravel())
    w = weights / weights.mean()
    return float((np.concatenate(ce) * w).mean()), float((np.concatenate(se) * w).mean())


def accuracy(name):
    from Arch_AB.specs import get_spec
    spec = get_spec(name)
    shape = input_shape(spec)
    states, policies, values, weights = states_for(spec, "test")
    row = dict(name=name)
    for tag, path, int8 in (("fp16", ONNX_DIR / f"{name}_trained.onnx", False),
                            ("int8", ONNX_DIR / f"{name}_int8.onnx", True)):
        row[f"{tag}_policy"], row[f"{tag}_value"] = losses(session(path, shape, int8), states, policies, values, weights)
    print(json.dumps(row), flush=True)
    with open(RESULTS.parent / "int8_accuracy.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    mode, name = sys.argv[1], sys.argv[2]
    weights = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else None
    if mode == "export":
        export([name], weights=weights, mixed=False, suffix="_fp32")
        if weights:
            export([name], weights=weights, mixed=True, suffix="_trained")
    elif mode == "quantize":
        quantize(name)
    else:
        accuracy(name)
