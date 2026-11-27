"""End-to-end check: Paddle eager ops on custom_tpu (PJRT -> libtpu -> TPU).

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/test_ops.py

Each op round-trips host -> PJRT_Buffer -> TPU -> host, so a passing run means
the plugin's allocator, copy path, kernel registration, HLO lowering and
executable cache all work together.
"""

import sys

import numpy as np
import paddle


def check(name, got, expected, rtol=1e-5, atol=1e-5):
    got = np.asarray(got)
    expected = np.asarray(expected)
    if got.shape != expected.shape:
        print(f"FAIL {name}: shape {got.shape} != {expected.shape}")
        return False
    if not np.allclose(got, expected, rtol=rtol, atol=atol):
        print(f"FAIL {name}:\n  got      {got.ravel()[:8]}\n  expected {expected.ravel()[:8]}")
        return False
    print(f"OK   {name}  shape={got.shape} dtype={got.dtype}")
    return True


def main():
    paddle.set_device("custom_tpu")
    print("paddle :", paddle.__version__)
    print("device :", paddle.get_device())

    ok = True

    # --- tensor round trip -------------------------------------------------
    host = np.array([1, 2, 3, 4], dtype="float32")
    x = paddle.to_tensor(host)
    ok &= check("to_tensor/numpy round trip", x.numpy(), host)

    # --- add ---------------------------------------------------------------
    a = paddle.to_tensor(host)
    b = paddle.to_tensor(np.array([10, 20, 30, 40], dtype="float32"))
    ok &= check("add f32", paddle.add(a, b).numpy(), host + np.array([10, 20, 30, 40]))

    # same shapes exercise the executable cache (no recompile expected)
    c = paddle.to_tensor(np.array([1.5, 2.5, 3.5, 4.5], dtype="float32"))
    ok &= check("add f32 (cache hit)", paddle.add(a, c).numpy(), host + np.array([1.5, 2.5, 3.5, 4.5]))

    # --- add, other shapes/dtypes (cache miss, new executable) -------------
    m = np.arange(6, dtype="float32").reshape(2, 3)
    n = np.arange(6, 6 + 6, dtype="float32").reshape(2, 3)
    ok &= check("add f32 2-D", paddle.add(paddle.to_tensor(m), paddle.to_tensor(n)).numpy(), m + n)

    i32 = np.array([1, 2, 3], dtype="int32")
    ok &= check("add i32", paddle.add(paddle.to_tensor(i32), paddle.to_tensor(i32)).numpy(), i32 + i32)

    # --- matmul ------------------------------------------------------------
    lhs = np.arange(6, dtype="float32").reshape(2, 3)
    rhs = np.arange(6, dtype="float32").reshape(3, 2)
    ok &= check(
        "matmul 2x3 @ 3x2",
        paddle.matmul(paddle.to_tensor(lhs), paddle.to_tensor(rhs)).numpy(),
        lhs @ rhs,
    )

    lhs = np.random.default_rng(0).random((4, 3), dtype="float32")
    rhs = np.random.default_rng(1).random((5, 3), dtype="float32")
    ok &= check(
        "matmul 4x3 @ 5x3 (transpose_y)",
        paddle.matmul(
            paddle.to_tensor(lhs), paddle.to_tensor(rhs), transpose_y=True
        ).numpy(),
        lhs @ rhs.T,
    )

    lhs = np.random.default_rng(2).random((3, 4), dtype="float32")
    rhs = np.random.default_rng(3).random((3, 5), dtype="float32")
    ok &= check(
        "matmul 3x4 @ 3x5 (transpose_x)",
        paddle.matmul(
            paddle.to_tensor(lhs), paddle.to_tensor(rhs), transpose_x=True
        ).numpy(),
        lhs.T @ rhs,
    )

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
