"""Export the latest Gomoku generation for the lab PCs in three precisions, plus real positions to benchmark on.

python lab/make_lab_models.py [--run <run folder>] [--out <shared folder>/models]

  model_fp16.onnx  the run's own export (mixed float16, what TensorRT self play uses)
  model_fp32.onnx  the same graph rewritten to pure float32
  model_int8.onnx  float32 with the residual and global pool blocks quantized to int8, stem and heads kept float32
  positions.npy    2048 positions from the newest generation that has self play data
  info.json        which generation each file came from
Calibrates int8 on 1024 of the positions and reports its agreement with float32 on the other 1024."""
import argparse
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import onnx
import onnxruntime as rt
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from to_fp32 import to_fp32

RUN = Path(r"\\wsl.localhost\Ubuntu\home\dev\grok_runs\gomoku_movesleft\Grok_Zero_Train")
OUT = Path.home() / "OneDrive - Seneca" / "gomoku" / "models"


def gens(run, need):
    return sorted((int(p.name) for p in run.iterdir() if p.name.isdigit() and need(p)), reverse=True)


def has_games(folder):
    path = folder / "Self_Play_Data.h5"
    if not path.exists():
        return False
    with h5py.File(path, "r", locking=False) as file:
        return any(k.startswith("boards_") for k in file)


def positions(h5_path, n, rng):
    with h5py.File(h5_path, "r", locking=False) as file:
        keys = [k for k in file if k.startswith("boards_")]
        picked = []
        for key in rng.choice(keys, size=n, replace=len(keys) < n):
            boards = file[key][:]
            picked.append(boards[rng.integers(len(boards))])
    return np.asarray(picked).astype(np.uint8)


class Reader(CalibrationDataReader):
    def __init__(self, data, name):
        self.batches = iter([{name: data[i:i + 64]} for i in range(0, len(data), 64)])

    def get_next(self):
        return next(self.batches, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    model_gen = gens(args.run, lambda p: (p / "model.onnx").exists())[0]
    data_gen = gens(args.run, has_games)[0]
    args.out.mkdir(parents=True, exist_ok=True)
    data = positions(args.run / str(data_gen) / "Self_Play_Data.h5", 2048, np.random.default_rng(0))
    np.save(args.out / "positions.npy", data)
    calib, evals = data[:1024], data[1024:]

    src = args.run / str(model_gen) / "model.onnx"
    fp16, fp32, int8 = (args.out / f"model_{p}.onnx" for p in ("fp16", "fp32", "int8"))
    onnx.save(onnx.load(str(src)), str(fp16))
    to_fp32(str(src), str(fp32))
    with tempfile.TemporaryDirectory() as tmp:
        pre = f"{tmp}/pre.onnx"
        quant_pre_process(str(fp32), pre, skip_symbolic_shape=True)
        body = [n.name for n in onnx.load(pre).graph.node if n.op_type in ("Conv", "MatMul", "Gemm")
                and ("res_net" in n.name or "global__pool" in n.name)]
        name = rt.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name
        quantize_static(pre, str(int8), Reader(calib, name), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                        nodes_to_quantize=body)

    outputs = {p: rt.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(["policy", "value"], {name: evals})
               for p, f in (("fp32", fp32), ("fp16", fp16), ("int8", int8))}
    ref_p, ref_v = (np.asarray(x, np.float64).reshape(len(evals), -1) for x in outputs["fp32"])
    top2 = np.sort(ref_p, axis=1)[:, -2:]
    clear = (top2[:, 1] - top2[:, 0]) > 0.1
    report = {}
    for p in ("fp16", "int8"):
        pol, val = (np.asarray(x, np.float64).reshape(len(evals), -1) for x in outputs[p])
        agree = pol.argmax(1) == ref_p.argmax(1)
        report[p] = {"same_top_move": float(agree.mean()), "same_top_move_clear": float(agree[clear].mean()),
                     "value_error": float(np.abs(val - ref_v).mean())}
        print(f"{p} vs fp32: same top move {agree.mean():.1%} ({agree[clear].mean():.1%} where clear), "
              f"value error {report[p]['value_error']:.4f}")
    info = {"model_generation": model_gen, "positions_generation": data_gen, "int8_layers": len(body),
            "agreement_vs_fp32": report}
    (args.out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"gen {model_gen} -> {args.out} ({len(body)} layers int8, positions from gen {data_gen})")


if __name__ == "__main__":
    main()
