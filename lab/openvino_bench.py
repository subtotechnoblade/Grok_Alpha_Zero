"""OpenVINO vs onnxruntime's default CPU path on this PC, plus the Intel iGPU through OpenVINO.

python openvino_bench.py --shared <shared folder> [--threads 1 2 4 ...] [--seconds 2]

Needs onnxruntime-openvino and openvino on the path (openvino_bench.bat unpacks them from ov_pkgs.zip).
Times fp32 and int8 from <shared>/models on real positions at batch 8, 32 and 128, checks each against CPU fp32,
and writes the table to <shared>/bench/<PC>-openvino-<date>-<time>.txt."""
import argparse
import socket
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import openvino
import onnxruntime as rt

BATCHES = (8, 32, 128)


def session(model, ep, threads, device="CPU"):
    options = rt.SessionOptions()
    if ep == "cpu":
        if threads:
            options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        return rt.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    provider = {"device_type": device}
    if threads and device == "CPU":
        provider["num_of_threads"] = str(threads)
    return rt.InferenceSession(str(model), options, providers=[("OpenVINOExecutionProvider", provider)])


def outputs(sess, x):
    pol, val = sess.run(["policy", "value"], {sess.get_inputs()[0].name: x})
    return np.asarray(pol, np.float64).reshape(len(x), -1), np.asarray(val, np.float64).reshape(len(x))


def rate(sess, positions, batch, seconds):
    name = sess.get_inputs()[0].name
    feeds = [positions[i:i + batch] for i in range(0, len(positions) - batch + 1, batch)]
    for x in feeds[:3]:
        sess.run(None, {name: x})
    calls, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        sess.run(None, {name: feeds[calls % len(feeds)]})
        calls += 1
    return calls * batch / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16, 20, 0])
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()

    models = args.shared / "models"
    positions = np.load(models / "positions.npy")
    devices = openvino.Core().available_devices
    lines = [f"=== {socket.gethostname()} {datetime.now():%Y-%m-%d %H:%M} | onnxruntime {rt.__version__}, "
             f"OpenVINO {openvino.__version__}, devices {devices} ==="]
    for device in devices:
        lines.append(f"{device}: {openvino.Core().get_property(device, 'FULL_DEVICE_NAME')}")
    lines.append("positions/s at " + ", ".join(f"batch {b}" for b in BATCHES) + "; threads 0 = every core")
    for line in lines:
        print(line, flush=True)

    check = positions[:512]
    ref_p, ref_v = outputs(session(models / "model_fp32.onnx", "cpu", 0), check)
    targets = [("cpu", "CPU"), ("openvino", "CPU")] + [("openvino", d) for d in devices if d.startswith("GPU")]
    best = {}
    for precision in ("fp32", "int8"):
        for ep, device in targets:
            for threads in (args.threads if device == "CPU" else [0]):
                label = f"{precision} {ep:8s} {device:5s} threads {threads:2d}"
                try:
                    sess = session(models / f"model_{precision}.onnx", ep, threads, device)
                    pol, val = outputs(sess, check)
                    same, err = (pol.argmax(1) == ref_p.argmax(1)).mean(), np.abs(val - ref_v).mean()
                    rates = [rate(sess, positions, b, args.seconds) for b in BATCHES]
                    del sess
                    line = (f"{label} | same move {same:6.1%} value err {err:.4f} | "
                            + " ".join(f"{r:7.0f}" for r in rates))
                    key = (precision, ep, device)
                    if max(rates) > best.get(key, (0,))[0]:
                        best[key] = (max(rates), threads, BATCHES[int(np.argmax(rates))])
                except Exception as error:
                    line = f"{label} | FAILED {str(error).splitlines()[0][:150]}"
                lines.append(line)
                print(line, flush=True)
    lines.append("")
    for (precision, ep, device), (r, threads, batch) in best.items():
        lines.append(f"best {precision} {ep} {device}: {r:.0f} positions/s at threads {threads}, batch {batch}")
        print(lines[-1], flush=True)

    out = args.shared / "bench"
    out.mkdir(exist_ok=True)
    path = out / f"{socket.gethostname()}-openvino-{datetime.now():%Y%m%d-%H%M%S}.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"\nsaved {path}", flush=True)


if __name__ == "__main__":
    main()
