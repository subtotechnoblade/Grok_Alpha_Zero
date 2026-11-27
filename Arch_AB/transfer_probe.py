"""Split one inference call into transfer and compute: numpy in/out vs inputs and outputs already on the GPU.

    python -m Arch_AB.transfer_probe name [name ...]
"""
import json
import sys
import time

import numpy as np
import onnxruntime as rt

from Arch_AB.speed import MAX_BATCH, ONNX_DIR, RESULTS, input_shape, session

ITERATIONS = 1500


def rate(fn, batch):
    for _ in range(200):
        fn()
    best = 0.0
    for _ in range(3):
        s = time.perf_counter()
        for _ in range(ITERATIONS):
            fn()
        best = max(best, batch * ITERATIONS / (time.perf_counter() - s))
    return best


def probe(name, batch=MAX_BATCH):
    from Arch_AB.specs import get_spec
    shape = input_shape(get_spec(name))
    sess = session(ONNX_DIR / f"{name}.onnx", shape)
    dtype = {"tensor(float16)": np.float16, "tensor(uint8)": np.uint8}.get(sess.get_inputs()[0].type, np.float32)
    x = np.random.randint(0, 3, (batch, *shape)).astype(dtype)

    numpy_io = rate(lambda: sess.run(["policy", "value"], {"inputs": x}), batch)

    binding = sess.io_binding()
    device_x = rt.OrtValue.ortvalue_from_numpy(x, "cuda", 0)
    binding.bind_ortvalue_input("inputs", device_x)
    binding.bind_output("policy", "cuda")
    binding.bind_output("value", "cuda")
    on_device = rate(lambda: sess.run_with_iobinding(binding), batch)

    copy_in = rate(lambda: rt.OrtValue.ortvalue_from_numpy(x, "cuda", 0), batch)
    row = dict(name=name, batch=batch, input_bytes=x.nbytes, numpy_io=round(numpy_io), on_device=round(on_device),
               ms_numpy_io=round(1e3 * batch / numpy_io, 3), ms_on_device=round(1e3 * batch / on_device, 3),
               ms_h2d_input=round(1e3 * batch / copy_in, 3))
    print(json.dumps(row), flush=True)
    with open(RESULTS.parent / "transfer.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for batch in (MAX_BATCH, 64):
            probe(name, batch)
