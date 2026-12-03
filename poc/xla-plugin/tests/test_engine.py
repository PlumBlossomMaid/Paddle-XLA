"""Custom Engine end-to-end test: fused subgraph vs per-op kernels.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/test_engine.py

For each case, builds the same static program twice: once with the engine
passes off (per-op kernels) and once with them on (one tpu engine op). Checks
the fused result against NumPy and against the per-op path, and prints the
timing ratio. Exits non-zero on mismatch.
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


CASES = {
    # 2-D matmul: the shape the first fused graph used.
    "matmul2d": {"x": [16, 32], "y": [32, 32], "b": [32]},
    # Batched matmul, both operands rank 3 (attention Q@K^T shape).
    "matmul_batched": {"x": [2, 3, 4], "y": [2, 4, 5], "b": [5]},
    # Batched x times a 2-D weight (the (B, T, D) @ (D, H) MLP shape).
    "matmul_flat": {"x": [4, 3, 8], "y": [8, 5], "b": [5]},
}


def build_program(case):
    shapes = CASES[case]
    main_program = paddle.static.Program()
    startup_program = paddle.static.Program()
    with paddle.static.program_guard(main_program, startup_program):
        x = paddle.static.data("x", shapes["x"], "float32")
        y = paddle.static.data("y", shapes["y"], "float32")
        b = paddle.static.data("b", shapes["b"], "float32")
        z = paddle.add(paddle.matmul(x, y), b)
        out = paddle.nn.functional.relu(z)
    return main_program, startup_program, out


def run_once(case, enabled, feed, warmup=3, iterations=20):
    paddle.set_flags(
        {"FLAGS_enable_custom_engine": PASSES if enabled else ""}
    )
    main_program, startup_program, out = build_program(case)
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
    if num_devices() < 1:
        print("SKIP test_engine: no TPU device visible")
        print("\nRESULT: PASS")
        return 0
    rng = np.random.default_rng(0)
    paddle.enable_static()

    failures = 0
    for case, shapes in CASES.items():
        feed = {
            "x": rng.standard_normal(shapes["x"]).astype("float32"),
            "y": rng.standard_normal(shapes["y"]).astype("float32"),
            "b": rng.standard_normal(shapes["b"]).astype("float32"),
        }
        expected = np.maximum(feed["x"] @ feed["y"] + feed["b"], 0)

        per_op, per_op_time = run_once(case, False, feed)
        fused, fused_time = run_once(case, True, feed)

        per_op_err = float(np.max(np.abs(per_op - expected)))
        fused_err = float(np.max(np.abs(fused - expected)))
        print(f"{case}  x{shapes['x']} @ y{shapes['y']} + b{shapes['b']}")
        print(f"     per-op  max abs error = {per_op_err:.3e}")
        print(f"     fused   max abs error = {fused_err:.3e}")
        print(
            "     timing  per-op = {:.3f} ms, fused = {:.3f} ms, "
            "speedup = {:.2f}x".format(
                per_op_time * 1e3, fused_time * 1e3, per_op_time / fused_time
            )
        )
        if per_op_err > 1e-4:
            print(f"FAIL {case}: per-op path max abs error {per_op_err:.3e}")
            failures += 1
        if fused_err > 1e-4:
            print(f"FAIL {case}: fused path max abs error {fused_err:.3e}")
            failures += 1
        if not np.allclose(fused, per_op, atol=1e-5, rtol=1e-5):
            print(f"FAIL {case}: fused result differs from per-op result")
            failures += 1

    if failures:
        print("\nRESULT: FAIL")
        return 1
    print("OK   fused matmul+add+relu matches numpy in every case")
    print("OK   fused path matches per-op path in every case")
    print("\nRESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
