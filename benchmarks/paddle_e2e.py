"""End-to-end benchmark through Paddle's eager executor + custom_tpu plugin.

This is what a Paddle user actually pays: Python -> Paddle op -> plugin kernel
-> PJRT. Compare with benchmarks/pjrt_bench (raw TPU) to see this backend's
per-op overhead.

Usage:
    CUSTOM_DEVICE_ROOT=poc/xla-plugin python3 benchmarks/paddle_e2e.py \\
        [--json benchmarks/results/paddle_e2e.json]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("CUSTOM_DEVICE_ROOT", os.path.join(ROOT, "poc", "xla-plugin"))

import paddle  # noqa: E402


def timed(fn, warmup=1, iters=5):
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    paddle.set_device("tpu")
    results = []

    def record(name, details, value, unit):
        results.append(
            {"name": name, "details": details, "value": round(value, 4), "unit": unit}
        )
        print(f"{name:<28} {details:<26} {value:10.3f} {unit}", flush=True)

    # --- first-call compile latency (cold) --------------------------------
    a = paddle.to_tensor(np.ones(1024, dtype="float32"))
    b = paddle.to_tensor(np.ones(1024, dtype="float32"))
    start = time.perf_counter()
    paddle.add(a, b)
    record("paddle_add_cold", "f32 [1024] first call", (time.perf_counter() - start) * 1e3, "ms")

    ms = timed(lambda: paddle.add(a, b))
    record("paddle_add_hot", "f32 [1024]", ms * 1e6, "us")

    # --- elementwise bandwidth --------------------------------------------
    for numel in (1 << 20, 1 << 22):
        host = np.ones(numel, dtype="float32")
        x = paddle.to_tensor(host)
        y = paddle.to_tensor(host)
        ms = timed(lambda: paddle.add(x, y), warmup=1, iters=10)
        bytes_moved = 3 * numel * 4
        record(
            "paddle_add_bw",
            f"f32 {numel * 4 >> 20} MB/tensor",
            bytes_moved / (ms * 1e9),
            "GB/s",
        )
        record("paddle_add_ms", f"f32 {numel * 4 >> 20} MB/tensor", ms * 1e3, "ms")

    # --- matmul ------------------------------------------------------------
    rng = np.random.default_rng(0)
    for dim in (512, 1024, 2048):
        lhs = rng.random((dim, dim), dtype="float32")
        rhs = rng.random((dim, dim), dtype="float32")
        x = paddle.to_tensor(lhs)
        y = paddle.to_tensor(rhs)

        start = time.perf_counter()
        out = paddle.matmul(x, y)
        cold = (time.perf_counter() - start) * 1e3
        record("paddle_matmul_cold", f"f32 {dim}^3", cold, "ms")

        ms = timed(lambda: paddle.matmul(x, y), warmup=1, iters=5)
        flops = 2.0 * dim**3
        record("paddle_matmul", f"f32 {dim}^3", flops / (ms * 1e12), "TFLOPS")
        record("paddle_matmul_ms", f"f32 {dim}^3", ms * 1e3, "ms")

        err = float(np.max(np.abs(out.numpy() - lhs @ rhs)))
        record("paddle_matmul_maxerr", f"f32 {dim}^3", err, "abs")

    # --- tensor creation / copy -------------------------------------------
    host = np.ones(1 << 22, dtype="float32")  # 16 MiB
    ms = timed(lambda: paddle.to_tensor(host), warmup=1, iters=5)
    record("paddle_h2d", "f32 16 MiB", len(host) * 4 / (ms * 1e9), "GB/s")

    # --- precision tiers (accuracy vs throughput) -------------------------
    sys.path.insert(0, os.path.join(ROOT, "poc", "xla-plugin", "python"))
    import paddle_xla  # noqa: E402

    dim = 1024
    lhs = rng.random((dim, dim), dtype="float32")
    rhs = rng.random((dim, dim), dtype="float32")
    x = paddle.to_tensor(lhs)
    y = paddle.to_tensor(rhs)
    exact = lhs.astype("float64") @ rhs.astype("float64")
    for tier in ("highest", "high", "default"):
        with paddle_xla.matmul_precision(tier):
            ms = timed(lambda: paddle.matmul(x, y), warmup=1, iters=5)
            err = float(np.max(np.abs(paddle.matmul(x, y).numpy() - exact)))
        record("paddle_matmul_prec", f"f32 {dim}^3 %s" % tier, 2.0 * dim**3 / (ms * 1e12), "TFLOPS")
        record("paddle_matmul_prec_err", f"f32 {dim}^3 %s" % tier, err, "abs")

    payload = {
        "paddle": paddle.__version__,
        "device": paddle.get_device(),
        "matmul_precision": paddle_xla.get_matmul_precision(),
        "results": results,
    }
    text = json.dumps(payload, indent=2)
    if args.json:
        with open(args.json, "w") as fp:
            fp.write(text + "\n")
        print(f"\njson written to {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
