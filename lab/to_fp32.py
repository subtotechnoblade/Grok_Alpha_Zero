"""Rewrite a mixed float16 ONNX export as pure float32: float16 weights, constants, casts and outputs become float32.
onnxruntime's CPU float16 path is ~5x slower than float32 for these models, and outputs match to float16 rounding.

python lab/to_fp32.py <gen folder>/model.onnx out.onnx
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


def to_fp32(src, dst):
    model = onnx.load(src)
    graph = model.graph
    for i, tensor in enumerate(graph.initializer):
        if tensor.data_type == TensorProto.FLOAT16:
            graph.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32),
                                                                   tensor.name))
    for node in graph.node:
        for attr in node.attribute:
            if node.op_type == "Cast" and attr.name == "to" and attr.i == TensorProto.FLOAT16:
                attr.i = TensorProto.FLOAT
            if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                attr.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attr.t).astype(np.float32), attr.t.name))
    for value in list(graph.output) + list(graph.value_info):
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    onnx.checker.check_model(model)
    onnx.save(model, dst)


if __name__ == "__main__":
    to_fp32(sys.argv[1], sys.argv[2])
    print(f"wrote float32 model to {sys.argv[2]}")
