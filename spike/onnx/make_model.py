"""スパイクB用のダミーモデルを作る。

本番と同じ形（42 -> 128 -> 128 -> 1、Gemm と Relu のみ、動的バッチ）だけを再現する。
重みは乱数。ブラウザで「読めて動くか」を見るのが目的なので学習済みである必要はない。

torch は使っていない。torch を入れると 2GB 近く落ちるうえ、
ここで確かめたいのはブラウザ側であって PyTorch のエクスポートではないため。

    pip install onnx numpy
    python make_model.py
"""
import numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper

rng = np.random.default_rng(0)

def lin(name, i, o):
    w = (rng.standard_normal((o, i)) * (1.0 / np.sqrt(i))).astype(np.float32)
    b = np.zeros(o, dtype=np.float32)
    return [numpy_helper.from_array(w, name + "_w"), numpy_helper.from_array(b, name + "_b")]

init = lin("fc1", 42, 128) + lin("fc2", 128, 128) + lin("fc3", 128, 1)
nodes = [
    helper.make_node("Gemm", ["input", "fc1_w", "fc1_b"], ["h1"], transB=1, name="fc1"),
    helper.make_node("Relu", ["h1"], ["a1"], name="relu1"),
    helper.make_node("Gemm", ["a1", "fc2_w", "fc2_b"], ["h2"], transB=1, name="fc2"),
    helper.make_node("Relu", ["h2"], ["a2"], name="relu2"),
    helper.make_node("Gemm", ["a2", "fc3_w", "fc3_b"], ["output"], transB=1, name="fc3"),
]
graph = helper.make_graph(
    nodes, "wrist_depth_mlp",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 42])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 1])],
    initializer=init)
m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 9          # onnxruntime-web 1.23 が受け取れる上限に合わせる
onnx.checker.check_model(m)
onnx.save(m, "model.onnx")
print("saved model.onnx")
