"""End-to-end checks for the Paddle TPU plugin (pytest).

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 -m pytest tests/test_ops.py -q

Covers the tensor round trip, elementwise ops, transpose, conv, softmax / gelu /
layer_norm, a multi-op chain and the runtime precision switch. Kernels hand
PJRT buffers to each other, so passing tests mean data stays on the TPU between
ops.
"""

import math
import os
import sys

import numpy as np
import paddle
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
sys.path.insert(0, HERE)
import paddle_xla  # noqa: E402
from device_utils import num_devices  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def device():
    if num_devices() < 1:
        pytest.skip("no TPU device visible")
    paddle.disable_static()
    paddle.set_device("tpu")
    return paddle.get_device()


def assert_close(name, got, expected, rtol=1e-5, atol=1e-5):
    got = np.asarray(got)
    expected = np.asarray(expected)
    assert got.shape == expected.shape, (
        f"{name}: shape {got.shape} != {expected.shape}"
    )
    assert np.allclose(got, expected, rtol=rtol, atol=atol), (
        f"{name}: max abs error "
        f"{float(np.abs(got - expected).max()):.3e}"
    )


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
                    patch[:, gi * cg : (gi + 1) * cg]
                    @ w[gi * per_group : (gi + 1) * per_group, :, j].T
                )
    return out


def layer_norm_ref(x, gamma, beta, eps, axis):
    axis %= x.ndim
    dims = tuple(range(axis, x.ndim))
    mean = x.mean(axis=dims, keepdims=True)
    var = x.var(axis=dims, keepdims=True)
    normalized = (x - mean) / np.sqrt(var + eps)
    shape = [1] * axis + list(x.shape[axis:])
    return normalized * gamma.reshape(shape) + beta.reshape(shape)


def test_round_trip():
    host = np.array([1, 2, 3, 4], dtype="float32")
    assert_close("to_tensor/numpy", paddle.to_tensor(host).numpy(), host)


def test_add():
    host = np.array([1, 2, 3, 4], dtype="float32")
    a = paddle.to_tensor(host)
    b = paddle.to_tensor(np.array([10, 20, 30, 40], dtype="float32"))
    c = paddle.to_tensor(np.array([1.5, 2.5, 3.5, 4.5], dtype="float32"))
    assert_close("add", paddle.add(a, b).numpy(), host + np.array([10, 20, 30, 40]))
    assert_close("add cache hit", paddle.add(a, c).numpy(), host + np.array([1.5, 2.5, 3.5, 4.5]))
    # device-resident chain: no D2H between the two ops
    assert_close(
        "add chain",
        paddle.add(paddle.add(a, b), c).numpy(),
        host + np.array([10, 20, 30, 40]) + np.array([1.5, 2.5, 3.5, 4.5]),
    )
    m = np.arange(6, dtype="float32").reshape(2, 3)
    n = np.arange(6, 12, dtype="float32").reshape(2, 3)
    assert_close("add 2-D", paddle.add(paddle.to_tensor(m), paddle.to_tensor(n)).numpy(), m + n)
    i32 = np.array([1, 2, 3], dtype="int32")
    assert_close(
        "add i32",
        paddle.add(paddle.to_tensor(i32), paddle.to_tensor(i32)).numpy(),
        i32 + i32,
    )


def test_elementwise_broadcast():
    m = np.arange(6, dtype="float32").reshape(2, 3)
    row = np.array([1.0, 2.0, 3.0], dtype="float32")
    assert_close(
        "subtract broadcast",
        paddle.subtract(paddle.to_tensor(m), paddle.to_tensor(row)).numpy(),
        m - row,
    )
    assert_close(
        "multiply broadcast",
        paddle.multiply(paddle.to_tensor(m), paddle.to_tensor(row)).numpy(),
        m * row,
    )
    assert_close(
        "divide broadcast",
        paddle.divide(paddle.to_tensor(m + 1.0), paddle.to_tensor(row)).numpy(),
        (m + 1.0) / row,
    )
    i32 = np.array([1, 2, 3], dtype="int32")
    assert_close(
        "subtract i32",
        paddle.subtract(
            paddle.to_tensor(i32), paddle.to_tensor(np.array([1, 1, 1], dtype="int32"))
        ).numpy(),
        i32 - 1,
    )
    n = np.arange(6, 12, dtype="float32").reshape(2, 3)
    assert_close(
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


def test_scale():
    m = np.arange(6, dtype="float32").reshape(2, 3)
    assert_close(
        "scale bias after",
        paddle.scale(paddle.to_tensor(m), 2.0, bias=1.0, bias_after_scale=True).numpy(),
        m * 2.0 + 1.0,
    )
    assert_close(
        "scale bias before",
        paddle.scale(paddle.to_tensor(m), 2.0, bias=1.0, bias_after_scale=False).numpy(),
        (m + 1.0) * 2.0,
    )


def test_transpose():
    cube = np.arange(24, dtype="float32").reshape(2, 3, 4)
    assert_close(
        "transpose 3-D",
        paddle.transpose(paddle.to_tensor(cube), [2, 0, 1]).numpy(),
        cube.transpose(2, 0, 1),
    )
    i32 = np.array([1, 2, 3], dtype="int32") * 2
    assert_close(
        "transpose i32",
        paddle.transpose(paddle.to_tensor(i32).reshape([1, 3]), [1, 0]).numpy(),
        i32.reshape(1, 3).T,
    )


@pytest.mark.parametrize(
    "stride,padding,dilation,groups",
    [(1, 0, 1, 1), (2, 1, 1, 1), (1, 2, 2, 1), (1, 1, 1, 3)],
)
def test_conv1d(stride, padding, dilation, groups):
    rng = np.random.default_rng(5)
    conv_x = rng.standard_normal((2, 3, 9)).astype("float32")
    conv_w = rng.standard_normal((6, 3 // groups, 3)).astype("float32")
    assert_close(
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


def test_conv2d_1x1():
    rng = np.random.default_rng(5)
    conv2_x = rng.standard_normal((1, 3, 5, 4)).astype("float32")
    conv2_w = rng.standard_normal((2, 3, 1, 1)).astype("float32")
    assert_close(
        "conv2d 1x1",
        paddle.nn.functional.conv2d(
            paddle.to_tensor(conv2_x), paddle.to_tensor(conv2_w)
        ).numpy(),
        np.einsum("nchw,oc->nohw", conv2_x, conv2_w[:, :, 0, 0]),
    )


@pytest.mark.parametrize("axis", [-1, 0, 1])
def test_softmax(axis):
    logits = np.random.default_rng(5).standard_normal((3, 5)).astype("float32")
    shifted = logits - logits.max(axis=axis, keepdims=True)
    expected = np.exp(shifted) / np.exp(shifted).sum(axis=axis, keepdims=True)
    assert_close(
        f"softmax axis={axis}",
        paddle.nn.functional.softmax(paddle.to_tensor(logits), axis=axis).numpy(),
        expected,
    )


def test_gelu():
    logits = np.random.default_rng(5).standard_normal((3, 5)).astype("float32")
    erf = np.vectorize(math.erf)
    assert_close(
        "gelu exact",
        paddle.nn.functional.gelu(paddle.to_tensor(logits)).numpy(),
        0.5 * logits * (1.0 + erf(logits / np.sqrt(2.0))),
    )
    approx_ref = 0.5 * logits * (
        1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (logits + 0.044715 * logits**3))
    )
    assert_close(
        "gelu tanh",
        paddle.nn.functional.gelu(paddle.to_tensor(logits), approximate=True).numpy(),
        approx_ref,
    )


@pytest.mark.parametrize("norm_axis", [-1, 1])
def test_layer_norm(norm_axis):
    hidden = np.random.default_rng(5).standard_normal((2, 3, 4)).astype("float32")
    layer = paddle.nn.LayerNorm(hidden.shape[norm_axis:], epsilon=1e-5)
    assert_close(
        f"layer_norm axis={norm_axis}",
        layer(paddle.to_tensor(hidden)).numpy(),
        layer_norm_ref(
            hidden, layer.weight.numpy(), layer.bias.numpy(), 1e-5, norm_axis
        ),
    )


def test_layer_norm_without_affine():
    hidden = np.random.default_rng(5).standard_normal((2, 3, 4)).astype("float32")
    plain = paddle.nn.LayerNorm(4, weight_attr=False, bias_attr=False)
    assert_close(
        "layer_norm without affine",
        plain(paddle.to_tensor(hidden)).numpy(),
        layer_norm_ref(
            hidden, np.ones(4, dtype="float32"), np.zeros(4, dtype="float32"), 1e-5, -1
        ),
    )


def test_block_chain():
    rng = np.random.default_rng(5)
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
    assert_close(
        "block chain conv-ln-gelu-matmul-softmax",
        paddle.nn.functional.softmax(t, axis=-1).numpy(),
        soft_b,
    )


def test_matmul_variants():
    lhs = np.arange(6, dtype="float32").reshape(2, 3)
    rhs = np.arange(6, dtype="float32").reshape(3, 2)
    assert_close(
        "matmul 2x3 @ 3x2",
        paddle.matmul(paddle.to_tensor(lhs), paddle.to_tensor(rhs)).numpy(),
        lhs @ rhs,
    )
    lhs = np.random.default_rng(0).random((4, 3), dtype="float32")
    rhs = np.random.default_rng(1).random((5, 3), dtype="float32")
    assert_close(
        "matmul transpose_y",
        paddle.matmul(paddle.to_tensor(lhs), paddle.to_tensor(rhs), transpose_y=True).numpy(),
        lhs @ rhs.T,
    )
    lhs = np.random.default_rng(2).random((3, 4), dtype="float32")
    rhs = np.random.default_rng(3).random((3, 5), dtype="float32")
    assert_close(
        "matmul transpose_x",
        paddle.matmul(paddle.to_tensor(lhs), paddle.to_tensor(rhs), transpose_x=True).numpy(),
        lhs.T @ rhs,
    )


def test_matmul_precision_tiers():
    rng = np.random.default_rng(11)
    lhs = rng.random((512, 512), dtype="float32")
    rhs = rng.random((512, 512), dtype="float32")
    x = paddle.to_tensor(lhs)
    y = paddle.to_tensor(rhs)
    exact = lhs.astype("float64") @ rhs.astype("float64")

    errors = {}
    for name in ("highest", "high", "default"):
        with paddle_xla.matmul_precision(name):
            errors[name] = float(np.abs(paddle.matmul(x, y).numpy() - exact).max())
    assert errors["highest"] < errors["high"] < errors["default"], errors
    assert errors["highest"] < 1e-2, errors
    assert errors["default"] < 1.0, errors
