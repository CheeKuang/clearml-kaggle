"""A tiny ONNX model you can check with a calculator: one 3 x 3 filter on a 4 x 4 image, then a sigmoid.
It goes through the same stages as the road model (docs/ONNX_EXPLAINED.md, section 14):
export from PyTorch, what is in the file, onnxruntime, the same file built by hand, the int8 shrink, the load-time rewrite.

  PYTHONPATH=. python docs/learn_onnx/tiny_onnx.py          (repo root; writes its files to outputs/tiny_onnx/)
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from src.shrink import shrink_onnx_weights

OUT = Path("outputs/tiny_onnx")
OUT.mkdir(parents=True, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)

K = np.array([[0, 1, 0], [1, 2, 1], [0, 1, 0]], np.float32)                           # the filter
X = np.array([[0, 1, 0, 0], [1, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], np.float32)    # the image: 1 channel, 4 x 4
x = X[None, None]                                                                      # (batch 1, channel 1, 4, 4)


def run(model_file, options=None):
    """The 2 x 2 output of onnxruntime for the image above."""
    session = ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])
    return session.run(["probs"], {"images": x})[0][0, 0]


def show_weights(model):
    for t in model.graph.initializer:
        values = [v if isinstance(v, int) else float(f"{v:.7g}")                     # floats: 7 significant digits
                  for v in numpy_helper.to_array(t).ravel().tolist()]
        print(f"  weight {t.name:26} {TensorProto.DataType.Name(t.data_type):6} {values}")


# A. a PyTorch model (filter K, bias -3, then a sigmoid), exported to ONNX
conv = torch.nn.Conv2d(1, 1, 3)                     # 3 x 3 filter, no padding: 4 x 4 in, 2 x 2 out
with torch.no_grad():
    conv.weight[:] = torch.from_numpy(K)[None, None]
    conv.bias[:] = -3.0
model = torch.nn.Sequential(conv, torch.nn.Sigmoid()).eval()
torch.onnx.export(model, torch.from_numpy(x), str(OUT / "tiny.onnx"), input_names=["images"], output_names=["probs"],
                  opset_version=17, dynamo=False)
with torch.no_grad():
    print("A. PyTorch:", model(torch.from_numpy(x)).numpy()[0, 0].ravel())

# B. what is in the file
tiny = onnx.load(str(OUT / "tiny.onnx"))
print(f"B. file: {(OUT / 'tiny.onnx').stat().st_size} bytes")
for n in tiny.graph.node:
    print(f"  node {n.op_type:8} in={list(n.input)} out={list(n.output)}")
show_weights(tiny)

# C. onnxruntime runs it, without PyTorch
print("C. onnxruntime:", run(OUT / "tiny.onnx").ravel())

# D. the same model built by hand: two nodes and two weight tensors, nothing else
graph = helper.make_graph(
    [helper.make_node("Conv", ["images", "W", "B"], ["logits"]), helper.make_node("Sigmoid", ["logits"], ["probs"])],
    "tiny",
    [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 1, 4, 4])],
    [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 1, 2, 2])],
    initializer=[numpy_helper.from_array(K[None, None], "W"), numpy_helper.from_array(np.array([-3.0], np.float32), "B")])
by_hand = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
by_hand.ir_version = 8
onnx.checker.check_model(by_hand)
onnx.save(by_hand, str(OUT / "by_hand.onnx"))
print("D. built by hand:", run(OUT / "by_hand.onnx").ravel())

# E. the int8 shrink. min_elements=9 so the 9-value filter is shrunk; the real models use 16,384
shrink_onnx_weights(str(OUT / "tiny.onnx"), str(OUT / "tiny_shrunk.onnx"), min_elements=9, ir_version=8)
shrunk = onnx.load(str(OUT / "tiny_shrunk.onnx"))
print("E. shrunk nodes:", [n.op_type for n in shrunk.graph.node])
show_weights(shrunk)
print("  shrunk output:", run(OUT / "tiny_shrunk.onnx").ravel())

# F. what onnxruntime does to the shrunk file at load, at the server's level (ORT_ENABLE_ALL)
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
options.optimized_model_filepath = str(OUT / "tiny_shrunk_rewritten.onnx")
run(OUT / "tiny_shrunk.onnx", options)
rewritten = onnx.load(str(OUT / "tiny_shrunk_rewritten.onnx"))
print("F. nodes after the rewrite:", [n.op_type for n in rewritten.graph.node])
show_weights(rewritten)
