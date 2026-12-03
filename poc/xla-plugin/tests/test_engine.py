"""Custom Engine end-to-end test: fused subgraph vs per-op kernels.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/test_engine.py

Builds the same static program twice: once with the engine passes off (three
per-op kernels, three dispatches) and once with them on (one tpu engine op).
Checks the fused result against NumPy and against the per-op path, and prints
the timing ratio. Exits non-zero on mismatch.
"""

import sys
import time

import numpy as np
import paddle

from device_utils import num_devices

PASSES = ",".join(
    [
        "tpu_op_marker_pass",
        "tpu_sub_graph_extract_pass",
        "tpu_replace_with_engine_op_pass",
    ]
)


def build_program():
    main_program = paddle.static.Program()
    startup_program = paddle.static.Program()
    with paddle.static.program_guard(main_program, startup_program):
        x = paddle.static.data("x", [16, 32], "float32")
        y = paddle.static.data("y", [32, 32], "float32")
        b = paddle.static.data("b", [32], "float32")
        z = paddle.add(paddle.matmul(x, y), b)
        out = paddle.nn.functional.relu(z)
    return main_program, startup_program, out


def run_once(enabled, feed, warmup=3, iterations=20):
    paddle.set_flags(
        {"FLAGS_enable_custom_engine": PASSES if enabled else ""}
    )
    main_program, startup_program, out = build_program()
    place = paddle.CustomPlace("tpu", 0)
    exe = paddle.static.Executor(place)
    exe.run(startup_program)

    result = None
    # First calls pay for PJRT compilation and buffer uploads; measure steady
    # state so the ratio reflects dispatch, not compile.
    for _ in range(warmup):
        result = exe.run(main_program, feed=feed, fetch_list=[out])[0]
    start = time.perf_counter()
    for _ in range(iterations):
        result = exe.run(main_program, feed=feed, fetch_list=[out])[0]
    elapsed = time.perf_counter() - start
    return np.asarray(result), elapsed / iterations


def main():
    devices = num_devices()
    if devices < 1:
        print("SKIP test_engine: no TPU device visible")
        print("\nRESULT: PASS")
        return 0
    rng = np.random.default_rng(0)
    paddle.enable_static()
    feed = {
        "x": rng.standard_normal((16, 32)).astype("float32"),
        "y": rng.standard_normal((32, 32)).astype("float32"),
        "b": rng.standard_normal(32).astype("float32"),
    }
    expected = np.maximum(feed["x"] @ feed["y"] + feed["b"], 0)

    per_op, per_op_time = run_once(False, feed)
    fused, fused_time = run_once(True, feed)

    errors = []
    per_op_err = float(np.max(np.abs(per_op - expected)))
    fused_err = float(np.max(np.abs(fused - expected)))
    if per_op_err > 1e-4:
        errors.append(f"per-op path max abs error {per_op_err:.3e}")
    if fused_err > 1e-4:
        errors.append(f"fused path max abs error {fused_err:.3e}")
    if not np.allclose(fused, per_op, atol=1e-5, rtol=1e-5):
        errors.append("fused result differs from per-op result")

    print(f"     per-op  max abs error = {per_op_err:.3e}")
    print(f"     fused   max abs error = {fused_err:.3e}")
    print(
        "     timing  per-op = {:.3f} ms, fused = {:.3f} ms, speedup = {:.2f}x".format(
            per_op_time * 1e3, fused_time * 1e3, per_op_time / fused_time
        )
    )

    if errors:
        for message in errors:
            print("FAIL", message)
        print("\nRESULT: FAIL")
        return 1
    print("OK   fused matmul+add+relu matches numpy")
    print("OK   fused path matches per-op path")
    print("\nRESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
