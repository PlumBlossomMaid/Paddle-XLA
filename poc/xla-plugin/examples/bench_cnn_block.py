#!/usr/bin/env python3
"""CNN block on TPU: conv + bias + relu, per-op kernels vs one fused region.

The block is deliberately the smallest thing that Conv2D + BatchNorm folds
into in a real inference graph: conv2d, reshape of the bias, broadcast add,
relu. The per-op path dispatches four kernels; the fused path is one
StableHLO module and one PJRT Execute.

Usage (Colab TPU runtime):
    CUSTOM_DEVICE_ROOT=$PWD python3 examples/bench_cnn_block.py
"""

import time

import numpy as np
import paddle

PASSES = ",".join(
    [
        "tpu_op_marker_pass",
        "tpu_sub_graph_extract_pass",
        "tpu_replace_with_engine_op_pass",
    ]
)


def build(shape, weight_shape, bias_shape):
    main = paddle.static.Program()
    startup = paddle.static.Program()
    with paddle.static.program_guard(main, startup):
        x = paddle.static.data("x", shape, "float32")
        w = paddle.static.data("w", weight_shape, "float32")
        b = paddle.static.data("b", bias_shape, "float32")
        conv = paddle.nn.functional.conv2d(x, w, padding=1)
        out = paddle.nn.functional.relu(
            paddle.add(conv, paddle.reshape(b, [1, -1, 1, 1]))
        )
    return main, startup, out


def run(enabled, feed, warmup=3, iterations=20):
    paddle.set_flags({"FLAGS_enable_custom_engine": PASSES if enabled else ""})
    main, startup, out = build([4, 16, 16, 16], [32, 16, 3, 3], [32])
    exe = paddle.static.Executor(paddle.CustomPlace("tpu", 0))
    exe.run(startup)
    for _ in range(warmup):
        result = exe.run(main, feed=feed, fetch_list=[out])
    start = time.perf_counter()
    for _ in range(iterations):
        result = exe.run(main, feed=feed, fetch_list=[out])
    elapsed = (time.perf_counter() - start) / iterations
    return np.asarray(result[0]), elapsed * 1e3


def main():
    if not paddle.is_compiled_with_custom_device("tpu"):
        raise SystemExit("the tpu custom device is not available")
    paddle.enable_static()
    rng = np.random.default_rng(0)
    feed = {
        "x": rng.standard_normal([4, 16, 16, 16]).astype("float32"),
        "w": rng.standard_normal([32, 16, 3, 3]).astype("float32"),
        "b": rng.standard_normal([32]).astype("float32"),
    }
    per_op, per_op_ms = run(False, feed)
    fused, fused_ms = run(True, feed)
    error = float(np.abs(fused - per_op).max())
    print(f"per-op  4 kernels  {per_op_ms:6.3f} ms")
    print(f"fused   1 region   {fused_ms:6.3f} ms  ({per_op_ms / fused_ms:.2f}x)")
    print(f"max abs diff vs per-op: {error:.3e}")
    paddle.disable_static()


if __name__ == "__main__":
    main()
