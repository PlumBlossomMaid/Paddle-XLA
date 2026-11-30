"""End-to-end checks for the Paddle TPU plugin.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/test_ops.py

Covers the tensor round trip, add, matmul (with transposes) and the runtime
precision switch. Kernels hand PJRT buffers to each other, so passing tests mean
data stays on the TPU between ops.
"""

import math
import os
import sys

import numpy as np
import paddle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
sys.path.insert(0, HERE)
import paddle_xla  # noqa: E402
from device_utils import num_devices  # noqa: E402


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


def conv1d_ref(x, w, stride=1, padding=0, dilation=1, groups=1):
    """Naive cross-correlation reference for channel-first 1-D convolution."""
    n, c, length = x.shape
    o, cg, k = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    out_len = (length + 2 * padding - dilation * (k - 1) - 1) // stride + 1
    out = np.zeros((n, o, out_len), dtype=x.dtype)
    per_group = o // groups
    for i in range(out_len):
        for j in range(k):
            patch = xp[:, :, i * stride + j * dilation]
            for gi in range(groups):
                out[:, gi * per_group : (gi + 1) * per_group, i] += (
                    patch[:, gi * cg : (gi + 1) * cg] @ w[gi * per_group : (gi + 1) * per_group, :, j].T
                )
    return out


def main():
    paddle.set_device("tpu")
    print("paddle :", paddle.__version__)
    print("device :", paddle.get_device())
    print("devices:", num_devices())
    print("matmul precision:", paddle_xla.get_matmul_precision())

    ok = True

    # --- tensor round trip -------------------------------------------------
    host = np.array([1, 2, 3, 4], dtype="float32")
    x = paddle.to_tensor(host)
    ok &= check("to_tensor/numpy round trip", x.numpy(), host)

    # --- add ---------------------------------------------------------------
    a = paddle.to_tensor(host)
    b = paddle.to_tensor(np.array([10, 20, 30, 40], dtype="float32"))
    ok &= check("add f32", paddle.add(a, b).numpy(), host + np.array([10, 20, 30, 40]))

    c = paddle.to_tensor(np.array([1.5, 2.5, 3.5, 4.5], dtype="float32"))
    ok &= check("add f32 (cache hit)", paddle.add(a, c).numpy(), host + np.array([1.5, 2.5, 3.5, 4.5]))

    # device-resident chain: no D2H between the two ops
    chained = paddle.add(paddle.add(a, b), c)
    ok &= check(
        "add chain f32",
        chained.numpy(),
        host + np.array([10, 20, 30, 40]) + np.array([1.5, 2.5, 3.5, 4.5]),
    )

    m = np.arange(6, dtype="float32").reshape(2, 3)
    n = np.arange(6, 6 + 6, dtype="float32").reshape(2, 3)
    ok &= check("add f32 2-D", paddle.add(paddle.to_tensor(m), paddle.to_tensor(n)).numpy(), m + n)

    i32 = np.array([1, 2, 3], dtype="int32")
    ok &= check("add i32", paddle.add(paddle.to_tensor(i32), paddle.to_tensor(i32)).numpy(), i32 + i32)

    # --- subtract / multiply / divide --------------------------------------
    row = np.array([1.0, 2.0, 3.0], dtype="float32")
    ok &= check(
        "subtract f32 broadcast",
        paddle.subtract(paddle.to_tensor(m), paddle.to_tensor(row)).numpy(),
        m - row,
    )
    ok &= check(
        "multiply f32 broadcast",
        paddle.multiply(paddle.to_tensor(m), paddle.to_tensor(row)).numpy(),
        m * row,
    )
    ok &= check(
        "divide f32 broadcast",
        paddle.divide(paddle.to_tensor(m + 1.0), paddle.to_tensor(row)).numpy(),
        (m + 1.0) / row,
    )
    ok &= check(
        "subtract i32",
        paddle.subtract(paddle.to_tensor(i32), paddle.to_tensor(np.array([1, 1, 1], dtype="int32"))).numpy(),
        i32 - 1,
    )
    # device-resident chain across the new kernels
    ok &= check(
        "chain (a - b) * c / d",
        paddle.divide(
            paddle.multiply(
                paddle.subtract(paddle.to_tensor(m), paddle.to_tensor(n)),
                paddle.to_tensor(np.float32(2.0)),
            ),
            paddle.to_tensor(np.float32(4.0)),
        ).numpy(),
        (m - n) * 2.0 / 4.0,
    )

    # --- scale -------------------------------------------------------------
    ok &= check(
        "scale (bias after)",
        paddle.scale(paddle.to_tensor(m), 2.0, bias=1.0, bias_after_scale=True).numpy(),
        m * 2.0 + 1.0,
    )
    ok &= check(
        "scale (bias before)",
        paddle.scale(paddle.to_tensor(m), 2.0, bias=1.0, bias_after_scale=False).numpy(),
        (m + 1.0) * 2.0,
    )

    # --- transpose ---------------------------------------------------------
    cube = np.arange(24, dtype="float32").reshape(2, 3, 4)
    ok &= check(
        "transpose 3-D [2,0,1]",
        paddle.transpose(paddle.to_tensor(cube), [2, 0, 1]).numpy(),
        cube.transpose(2, 0, 1),
    )
    ok &= check(
        "transpose i32 [1,0]",
        paddle.transpose(paddle.to_tensor(i32 * 2).reshape([1, 3]), [1, 0]).numpy(),
        (i32 * 2).reshape(1, 3).T,
    )

    # --- conv1d ------------------------------------------------------------
    rng = np.random.default_rng(5)
    for stride, padding, dilation, groups in [(1, 0, 1, 1), (2, 1, 1, 1), (1, 2, 2, 1), (1, 1, 1, 3)]:
        conv_x = rng.standard_normal((2, 3, 9)).astype("float32")
        conv_w = rng.standard_normal((6, 3 // groups, 3)).astype("float32")
        ok &= check(
            f"conv1d s{stride} p{padding} d{dilation} g{groups}",
            paddle.nn.functional.conv1d(
                paddle.to_tensor(conv_x),
                paddle.to_tensor(conv_w),
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ).numpy(),
            conv1d_ref(conv_x, conv_w, stride, padding, dilation, groups),
        )

    # conv2d with a 1x1 kernel is a pure channel mix, easy to cross-check
    conv2_x = rng.standard_normal((1, 3, 5, 4)).astype("float32")
    conv2_w = rng.standard_normal((2, 3, 1, 1)).astype("float32")
    ok &= check(
        "conv2d 1x1",
        paddle.nn.functional.conv2d(
            paddle.to_tensor(conv2_x), paddle.to_tensor(conv2_w)
        ).numpy(),
        np.einsum("nchw,oc->nohw", conv2_x, conv2_w[:, :, 0, 0]),
    )

    # --- softmax / gelu ----------------------------------------------------
    logits = rng.standard_normal((3, 5)).astype("float32")
    for axis in (-1, 0, 1):
        shifted = logits - logits.max(axis=axis, keepdims=True)
        expected = np.exp(shifted) / np.exp(shifted).sum(axis=axis, keepdims=True)
        ok &= check(
            f"softmax axis={axis}",
            paddle.nn.functional.softmax(paddle.to_tensor(logits), axis=axis).numpy(),
            expected,
        )

    erf = np.vectorize(math.erf)
    ok &= check(
        "gelu exact",
        paddle.nn.functional.gelu(paddle.to_tensor(logits)).numpy(),
        0.5 * logits * (1.0 + erf(logits / np.sqrt(2.0))),
    )
    approx_ref = 0.5 * logits * (
        1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (logits + 0.044715 * logits ** 3))
    )
    ok &= check(
        "gelu tanh approximation",
        paddle.nn.functional.gelu(paddle.to_tensor(logits), approximate=True).numpy(),
        approx_ref,
    )

    # --- layer_norm --------------------------------------------------------
    def layer_norm_ref(x, gamma, beta, eps, axis):
        axis %= x.ndim
        dims = tuple(range(axis, x.ndim))
        mean = x.mean(axis=dims, keepdims=True)
        var = x.var(axis=dims, keepdims=True)
        normalized = (x - mean) / np.sqrt(var + eps)
        shape = [1] * axis + list(x.shape[axis:])
        return normalized * gamma.reshape(shape) + beta.reshape(shape)

    hidden = rng.standard_normal((2, 3, 4)).astype("float32")
    for norm_axis in (-1, 1):
        layer = paddle.nn.LayerNorm(hidden.shape[norm_axis:], epsilon=1e-5)
        ok &= check(
            f"layer_norm axis={norm_axis}",
            layer(paddle.to_tensor(hidden)).numpy(),
            layer_norm_ref(
                hidden, layer.weight.numpy(), layer.bias.numpy(), 1e-5, norm_axis
            ),
        )

    plain = paddle.nn.LayerNorm(4, weight_attr=False, bias_attr=False)
    ok &= check(
        "layer_norm without affine",
        plain(paddle.to_tensor(hidden)).numpy(),
        layer_norm_ref(
            hidden, np.ones(4, dtype="float32"), np.zeros(4, dtype="float32"), 1e-5, -1
        ),
    )

    # --- block chain: conv -> layer_norm -> gelu -> matmul -> softmax -------
    block_x = rng.standard_normal((1, 8, 16)).astype("float32")
    block_w = rng.standard_normal((16, 8, 3)).astype("float32")
    proj = rng.standard_normal((16, 16)).astype("float32")
    conv_out = conv1d_ref(block_x, block_w, 1, 0, 1, 1)
    ln_b = layer_norm_ref(
        conv_out,
        np.ones(conv_out.shape[1:], dtype="float32"),
        np.zeros(conv_out.shape[1:], dtype="float32"),
        1e-5,
        1,
    )
    erf_v = np.vectorize(math.erf)
    g_b = 0.5 * ln_b * (1.0 + erf_v(ln_b / np.sqrt(2.0)))
    logits_b = np.einsum("nct,cd->ntd", g_b, proj)
    e_b = np.exp(logits_b - logits_b.max(axis=-1, keepdims=True))
    soft_b = e_b / e_b.sum(axis=-1, keepdims=True)

    t = paddle.to_tensor(block_x)
    t = paddle.nn.functional.conv1d(t, paddle.to_tensor(block_w))
    t = paddle.nn.functional.layer_norm(t, t.shape[1:])
    t = paddle.nn.functional.gelu(t)
    t = paddle.matmul(t.transpose([0, 2, 1]), paddle.to_tensor(proj))
    ok &= check("block chain conv-ln-gelu-matmul-softmax",
                paddle.nn.functional.softmax(t, axis=-1).numpy(), soft_b)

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

    # --- runtime precision switch -----------------------------------------
    rng = np.random.default_rng(11)
    lhs = rng.random((512, 512), dtype="float32")
    rhs = rng.random((512, 512), dtype="float32")
    x = paddle.to_tensor(lhs)
    y = paddle.to_tensor(rhs)
    exact = lhs.astype("float64") @ rhs.astype("float64")

    errors = {}
    for name in ("highest", "high", "default"):
        with paddle_xla.matmul_precision(name):
            got = paddle.matmul(x, y).numpy()
        errors[name] = float(np.abs(got - exact).max())
        print(f"     precision={name:<8} max abs error = {errors[name]:.3e}")

    if errors["highest"] < errors["high"] < errors["default"]:
        print("OK   precision tiers ordered by accuracy")
    else:
        print(f"FAIL precision tiers not ordered: {errors}")
        ok = False

    if errors["highest"] < 1e-2:
        print("OK   highest precision matches f32")
    else:
        print(f"FAIL highest precision error too large: {errors['highest']}")
        ok = False

    if errors["default"] < 1.0:
        print("OK   default precision stays within bf16 tolerance")
    else:
        print(f"FAIL default precision error too large: {errors['default']}")
        ok = False

    print("     precision restored to:", paddle_xla.get_matmul_precision())

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
