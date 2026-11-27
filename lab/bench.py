"""Benchmark the shared folder's models on this PC's CPU: every thread count x batch size, in float32 and int8.

python bench.py --shared <shared folder> [--threads 1 2 4 ... 0] [--batches 1 4 8 ...] [--seconds 1] [--repeats 2]
python bench.py --shared <shared folder> --providers     (DirectML and CPU in fp32/fp16/int8, with accuracy)

Reads <shared>/models (model_fp32/fp16/int8.onnx, positions.npy, info.json, made at home by make_lab_models.py),
times on real positions, and writes the tables to <shared>/bench/<PC>-<date>-<time>.txt and .json."""
import argparse
import json
import socket
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from lab_worker import hardware

PRECISIONS = ("fp32", "fp16", "int8")


def session(model, provider, threads):
    import onnxruntime as rt
    options = rt.SessionOptions()
    if provider == "cpu":
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
    else:
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    sess = rt.InferenceSession(str(model), sess_options=options, providers=providers)
    if provider == "dml" and sess.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError("DirectML did not load")
    return sess


def run(sess, x):
    pol, val = sess.run(["policy", "value"], {sess.get_inputs()[0].name: x})
    return np.asarray(pol, np.float64).reshape(len(x), -1), np.asarray(val, np.float64).reshape(len(x))


def timed(sess, positions, batch, seconds):
    starts = range(0, len(positions) - batch + 1, batch)
    feeds = [positions[s:s + batch] for s in starts]
    name = sess.get_inputs()[0].name
    for x in feeds[:3]:
        sess.run(["policy", "value"], {name: x})
    calls, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        sess.run(["policy", "value"], {name: feeds[calls % len(feeds)]})
        calls += 1
    elapsed = time.perf_counter() - start
    return elapsed / calls * 1000, calls * batch / elapsed


def cpu_grid(models, positions, threads_list, batches, seconds, repeats, lines):
    grid = {}
    for precision in ("fp32", "int8"):
        text = (f"\nCPU {precision}, positions/s (best of {repeats} x {seconds:g}s); rows = threads, 0 = all\n"
                f"{'threads':>7s} " + " ".join(f"{f'b{b}':>7s}" for b in batches))
        print(text, flush=True)
        lines.append(text)
        for threads in threads_list:
            sess = session(models / f"model_{precision}.onnx", "cpu", threads)
            row = [max(timed(sess, positions, b, seconds)[1] for _ in range(repeats)) for b in batches]
            del sess
            grid[(precision, threads)] = row
            lines.append(f"{threads:7d} " + " ".join(f"{v:7.0f}" for v in row))
            print(lines[-1], flush=True)
    for precision in ("fp32", "int8"):
        (p, t), row = max(((k, r) for k, r in grid.items() if k[0] == precision), key=lambda kr: max(kr[1]))
        b = batches[int(np.argmax(row))]
        lines.append(f"best {precision}: {max(row):.0f} positions/s at {t or 'all'} threads, batch {b}")
        print(lines[-1], flush=True)
    return [{"precision": p, "threads": t, **{f"b{b}": v for b, v in zip(batches, row)}}
            for (p, t), row in grid.items()]


def provider_table(models, positions, batches, seconds, threads, lines):
    import onnxruntime as rt
    check = positions[:512]
    ref_p, ref_v = run(session(models / "model_fp32.onnx", "cpu", threads), check)
    ref_top = ref_p.argmax(1)
    header = f"{'provider':8s} {'precision':9s} {'same top':>8s} {'value err':>9s} " + " ".join(
        f"{f'b{b} ms':>9s} {f'b{b} pos/s':>10s}" for b in batches)
    print(header, flush=True)
    lines.append(header)
    results = []
    for provider in ("dml", "cpu"):
        if provider == "dml" and "DmlExecutionProvider" not in rt.get_available_providers():
            lines.append("dml      DirectML not available on this PC")
            print(lines[-1], flush=True)
            continue
        for precision in PRECISIONS:
            row = {"provider": provider, "precision": precision}
            try:
                sess = session(models / f"model_{precision}.onnx", provider, threads)
                pol, val = run(sess, check)
                row["same_top_move"] = float((pol.argmax(1) == ref_top).mean())
                row["value_error"] = float(np.abs(val - ref_v).mean())
                for b in batches:
                    row[f"b{b}"] = timed(sess, positions, b, seconds)
                del sess
                text = f"{provider:8s} {precision:9s} {row['same_top_move']:8.1%} {row['value_error']:9.4f} " + " ".join(
                    f"{row[f'b{b}'][0]:9.2f} {row[f'b{b}'][1]:10.0f}" for b in batches)
            except Exception as error:
                row["error"] = str(error).splitlines()[0][:200]
                text = f"{provider:8s} {precision:9s} FAILED: {row['error']}"
            results.append(row)
            lines.append(text)
            print(text, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16, 20, 24, 0],
                        help="CPU thread counts for the grid, 0 = onnxruntime's default (every core)")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--providers", action="store_true",
                        help="instead: DirectML and CPU in fp32/fp16/int8 with accuracy vs fp32, at --threads[0]")
    args = parser.parse_args()

    import onnxruntime as rt
    models = args.shared / "models"
    info = json.loads((models / "info.json").read_text())
    positions = np.load(models / "positions.npy")
    machine = socket.gethostname()
    hw = hardware()
    lines = [f"=== {machine} {datetime.now():%Y-%m-%d %H:%M} | gen {info['model_generation']} model | "
             f"onnxruntime {rt.__version__} ===",
             f"CPU {hw['cpu']} ({hw['cores']} cores, {hw['threads']} threads), RAM {int(hw['ram'] or 0) / 2 ** 30:.1f} GB",
             "GPU " + "; ".join(hw["gpus"] or ["none found"])]
    for line in lines:
        print(line, flush=True)
    if args.providers:
        results = provider_table(models, positions, args.batches, args.seconds * 2, args.threads[0], lines)
    else:
        results = cpu_grid(models, positions, args.threads, args.batches, args.seconds, args.repeats, lines)

    out = args.shared / "bench"
    out.mkdir(exist_ok=True)
    stem = out / f"{machine}-{datetime.now():%Y%m%d-%H%M%S}"
    stem.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    stem.with_suffix(".json").write_text(json.dumps({"machine": machine, "hardware": hw, "info": info,
                                                     "mode": "providers" if args.providers else "cpu_grid",
                                                     "results": results}, indent=2))
    print(f"\nsaved {stem.with_suffix('.txt')}", flush=True)


if __name__ == "__main__":
    main()
