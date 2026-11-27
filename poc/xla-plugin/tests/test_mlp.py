"""MLP forward pass on TPU: matmul + broadcast add + relu + matmul + add.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/test_mlp.py

Uses non-square shapes on purpose: square matrices mask transposed device
layouts (a lesson learned the hard way).
"""

import os
import sys
import time

import numpy as np
import paddle

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    paddle.set_device("tpu")
    rng = np.random.default_rng(0)

    batch, in_dim, hidden, out_dim = 8, 16, 32, 4
    x_np = rng.standard_normal((batch, in_dim), dtype="float32")
    w1_np = rng.standard_normal((in_dim, hidden), dtype="float32")
    b1_np = rng.standard_normal((hidden,), dtype="float32")
    w2_np = rng.standard_normal((hidden, out_dim), dtype="float32")
    b2_np = rng.standard_normal((out_dim,), dtype="float32")

    x = paddle.to_tensor(x_np)
    w1 = paddle.to_tensor(w1_np)
    b1 = paddle.to_tensor(b1_np)
    w2 = paddle.to_tensor(w2_np)
    b2 = paddle.to_tensor(b2_np)

    def forward():
        h = paddle.nn.functional.relu(paddle.add(paddle.matmul(x, w1), b1))
        return paddle.add(paddle.matmul(h, w2), b2)

    out = forward().numpy()

    ref = np.maximum(x_np.astype("float64") @ w1_np + b1_np, 0.0) @ w2_np + b2_np
    err = float(np.max(np.abs(out - ref)))
    print(f"MLP {batch}x{in_dim}->{hidden}->{out_dim}  max abs err = {err:.3e}")

    start = time.perf_counter()
    iters = 20
    for _ in range(iters):
        forward().numpy()
    per_iter = (time.perf_counter() - start) / iters * 1e3
    print(f"forward latency = {per_iter:.3f} ms/iter (5 ops, sync per iteration)")

    ok = err < 1e-2
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
