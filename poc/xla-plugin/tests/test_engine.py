"""Custom Engine end-to-end test: fused subgraph vs per-op kernels.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 -m pytest tests/test_engine.py

For each case, builds the same static program twice: once with the engine
passes off (per-op kernels) and once with them on (one tpu engine op). Checks
the fused result against NumPy and against the per-op path, and prints the
timing ratio. Exits non-zero on mismatch.
"""

import math
import time

import numpy as np
import paddle
import pytest

from device_utils import num_devices

_erf = np.vectorize(math.erf)


def _conv2d_np(x, w, stride, pad_h, pad_w):
    """Reference conv with channel-first layout; the kernel dims come last."""
    xp = np.pad(x, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)))
    win = np.lib.stride_tricks.sliding_window_view(
        xp, w.shape[2:], axis=(2, 3)
    )[:, :, :: stride[0], :: stride[1]]
    return np.einsum("nchwuv,ocuv->nohw", win, w)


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
    # gelu after a linear layer (Transformer MLP activation).
    "gelu": {"x": [8, 16], "y": [16, 32], "b": [32]},
    # softmax over the last axis after a linear layer (attention scores).
    "softmax": {"x": [4, 8], "y": [8, 8], "b": [8]},
    # layer_norm over the last axis after a linear layer (three results).
    "layer_norm": {
        "x": [2, 4, 8],
        "y": [8, 8],
        "b": [8],
        "scale": [8],
        "bias": [8],
    },
    # One region yielding two values (relu and gelu of the same linear).
    "multi_out": {"x": [4, 8], "y": [8, 8], "b": [8]},
    # concat + relu: axis arrives as a constant AxisTensor; fusion-only.
    "concat": {
        "x": [2, 4],
        "y": [2, 4],
        "kind": "concat",
        "fused_only": True,
    },
    # pad + relu: no per-op pad kernel exists, so this case is fusion-only.
    "pad": {
        "x": [2, 3, 4],
        "kind": "pad",
        "fused_only": True,
        "paddings": [1, 0, 0, 0, 2, 1],
        "pad_value": 0.5,
    },
    # slice on two axes + relu: starts/ends are full_int_array constants.
    "slice": {
        "x": [3, 8],
        "kind": "slice",
        "fused_only": True,
        "axes": [0, 1],
        "starts": [1, 2],
        "ends": [3, 7],
    },
    # slice with decrease_axis: the squeezed dim comes back out of the reshape.
    "slice_squeeze": {
        "x": [1, 8],
        "kind": "slice_squeeze",
        "fused_only": True,
        "axes": [0, 1],
        "starts": [0, 1],
        "ends": [1, 5],
        "decrease_axis": [0],
    },
    # int64 input -> cast -> relu: the group mixes input element types.
    "cast_in": {
        "x": [2, 6],
        "kind": "cast_in",
        "fused_only": True,
        "x_dtype": "int64",
    },
    # matmul+add -> cast to f64: the widening cast stays out of the region
    # (its var would be typed from the arithmetic inside), so matmul+add fuse
    # and the per-op cast kernel produces the f64 result.
    "cast_out": {"x": [16, 8], "y": [8, 8], "b": [8], "kind": "cast_out"},
    # sigmoid has no StableHLO op; the emitter builds it from negate/exp/add.
    "sigmoid": {"x": [4, 6], "kind": "sigmoid"},
    # expand [1, 6] -> [4, 6] + relu: broadcast to a bigger rank-2 shape. No
    # per-op expand kernel exists, so this is fusion-only.
    "expand": {"x": [1, 6], "kind": "expand", "fused_only": True},
    # Unary/binary elementwise emitters in one region: exp, abs, sqrt, add,
    # maximum, minimum.
    "elementwise": {"x": [4, 6], "y": [4, 6], "kind": "elementwise"},
    # concat whose axis is a runtime tensor: the output shape is dynamic, so
    # nothing can be emitted. The extract pass must skip the group and let the
    # per-op concat kernel run; before the pre-check the group survived and
    # killed pd_op_to_kernel_pass.
    "concat_dynamic_axis": {
        "x": [2, 4],
        "y": [2, 4],
        "kind": "concat_dynamic_axis",
    },
    # split + relu: one op with three results feeding an elementwise add.
    "split": {"x": [2, 6], "kind": "split", "fused_only": True},
    # mean over the last axis, then relu.
    "mean": {"x": [2, 4, 6], "kind": "mean", "fused_only": True},
    # conv2d + bias + relu: the filter is a graph input, not a constant.
    "conv2d": {
        "x": [2, 3, 8, 8],
        "w": [4, 3, 3, 3],
        "b": [4],
        "kind": "conv2d",
    },
    # conv1d is pd_op.conv2d with a trailing 1 spatial dim; stride 2 + pad 1.
    "conv1d": {
        "x": [2, 4, 16],
        "w": [6, 4, 3],
        "kind": "conv1d",
    },
    # max pooling (2x2/2) after a conv: the classic CNN block. No per-op pool
    # kernel exists, so this case is fusion-only.
    "max_pool": {
        "x": [2, 3, 8, 8],
        "w": [4, 3, 3, 3],
        "kind": "max_pool",
        "fused_only": True,
    },
    # avg pooling with exclusive=False divides by the kernel size; with
    # exclusive=True it divides by the in-bounds element count.
    "avg_pool": {
        "x": [2, 3, 8, 8],
        "kind": "avg_pool",
        "fused_only": True,
    },
    # avg pooling with the default exclusive=True: divide by the count of
    # in-bounds elements, which the emitter builds as a second reduce_window.
    "avg_pool_exclusive": {
        "x": [2, 3, 8, 8],
        "kind": "avg_pool_exclusive",
        "fused_only": True,
    },
    # square has no StableHLO op; the emitter multiplies the value by itself.
    "square": {"x": [4, 6], "kind": "square", "fused_only": True},
    # erf/sin/cos: erf is chlo-only, sin/cos are direct renames.
    "erf_trig": {"x": [4, 6], "kind": "erf_trig"},
    # reduce max over the last axis (same reduce path as mean, init -FLT_MAX).
    "reduce_max": {"x": [2, 4, 6], "kind": "reduce_max", "fused_only": True},
    # where(greater_than(x, y), x, y*0.5) + relu: compare produces i1 inside
    # the region, which never crosses the boundary.
    "where": {"x": [4, 6], "y": [4, 6], "kind": "where", "fused_only": True},
    # scale (x*2 + 0.5) and floor in one region.
    "scale_floor": {"x": [4, 6], "kind": "scale_floor"},
    # sum over axis 1 with keepdim: same reduce machinery as mean, no divide.
    "sum": {
        "x": [2, 4, 6],
        "kind": "sum",
        "fused_only": True,
    },
    # divide was emitted but missing from the marker whitelist.
    "divide": {"x": [4, 6], "y": [4, 6], "kind": "divide"},
    # mean with keepdim, so the reduced axis comes back via a reshape.
    "mean_keepdim": {
        "x": [2, 4, 6],
        "kind": "mean_keepdim",
        "fused_only": True,
    },
    # Two linear+relu layers: one region of six ops, five graph inputs.
    "mlp2": {
        "x": [8, 16],
        "w1": [16, 32],
        "b1": [32],
        "w2": [32, 4],
        "b2": [4],
    },
}

CASES["gelu"]["kind"] = "gelu"
CASES["layer_norm"]["kind"] = "layer_norm"
CASES["multi_out"]["kind"] = "multi_out"
CASES["softmax"]["kind"] = "softmax"
CASES["mlp2"]["kind"] = "mlp2"


def build_program(case):
    shapes = CASES[case]
    main_program = paddle.static.Program()
    startup_program = paddle.static.Program()
    relu = paddle.nn.functional.relu
    with paddle.static.program_guard(main_program, startup_program):
        x = paddle.static.data(
            "x", shapes["x"], shapes.get("x_dtype", "float32")
        )
        if shapes.get("kind") == "mlp2":
            w1 = paddle.static.data("w1", shapes["w1"], "float32")
            b1 = paddle.static.data("b1", shapes["b1"], "float32")
            w2 = paddle.static.data("w2", shapes["w2"], "float32")
            b2 = paddle.static.data("b2", shapes["b2"], "float32")
            hidden = relu(paddle.add(paddle.matmul(x, w1), b1))
            out = relu(paddle.add(paddle.matmul(hidden, w2), b2))
        elif shapes.get("kind") == "sigmoid":
            out = relu(paddle.nn.functional.sigmoid(x))
        elif shapes.get("kind") == "max_pool":
            w = paddle.static.data("w", shapes["w"], "float32")
            conv = paddle.nn.functional.conv2d(x, w, padding=1)
            out = paddle.nn.functional.max_pool2d(conv, 2, 2)
        elif shapes.get("kind") == "avg_pool":
            out = paddle.nn.functional.avg_pool2d(
                x, 2, 2, padding=1, exclusive=False
            )
        elif shapes.get("kind") == "avg_pool_exclusive":
            out = paddle.nn.functional.avg_pool2d(x, 2, 2, padding=1)
        elif shapes.get("kind") == "square":
            out = relu(paddle.square(x) + paddle.abs(x))
        elif shapes.get("kind") == "erf_trig":
            trig = paddle.sin(x) + paddle.cos(x)
            out = paddle.erf(trig)
        elif shapes.get("kind") == "reduce_max":
            out = relu(paddle.max(x, axis=-1))
        elif shapes.get("kind") == "where":
            y = paddle.static.data("y", shapes["y"], "float32")
            mask = paddle.greater_than(x, y)
            out = relu(paddle.where(mask, x, y * 0.5))
        elif shapes.get("kind") == "scale_floor":
            out = relu(paddle.scale(paddle.floor(x), 2.0, 0.5))
        elif shapes.get("kind") == "sum":
            out = relu(paddle.sum(x, axis=[1], keepdim=True))
        elif shapes.get("kind") == "conv2d":
            w = paddle.static.data("w", shapes["w"], "float32")
            b = paddle.static.data("b", shapes["b"], "float32")
            conv = paddle.nn.functional.conv2d(x, w, padding=1)
            out = relu(paddle.add(conv, paddle.reshape(b, [1, -1, 1, 1])))
        elif shapes.get("kind") == "conv1d":
            # conv1d lowers to pd_op.conv2d with a trailing 1 spatial dim;
            # calling conv1d directly inserts an `assign` on the weight, which
            # the TPU kernels do not cover.
            w = paddle.static.data("w", shapes["w"], "float32")
            conv = paddle.nn.functional.conv2d(
                x.unsqueeze(-1),
                w.unsqueeze(-1),
                stride=[2, 1],
                padding=[1, 0],
            )
            out = relu(conv.squeeze(-1))
        elif shapes.get("kind") == "divide":
            y = paddle.static.data("y", shapes["y"], "float32")
            out = relu(paddle.divide(x, paddle.abs(y) + 0.5))
        elif shapes.get("kind") == "expand":
            out = relu(paddle.expand(x, shape=[4, 6]))
        elif shapes.get("kind") == "elementwise":
            y = paddle.static.data("y", shapes["y"], "float32")
            z = paddle.exp(x) + paddle.sqrt(paddle.abs(y))
            out = paddle.maximum(z, paddle.minimum(x, y))
        elif shapes.get("kind") == "concat":
            y = paddle.static.data("y", shapes["y"], "float32")
            out = relu(paddle.concat([x, y], axis=1))
        elif shapes.get("kind") == "concat_dynamic_axis":
            y = paddle.static.data("y", shapes["y"], "float32")
            axis = paddle.static.data("axis", [], "int32")
            out = relu(paddle.concat([x, y], axis=axis))
        elif shapes.get("kind") == "split":
            q, _k, v = paddle.split(x, 3, axis=-1)
            out = relu(paddle.add(q, v))
        elif shapes.get("kind") == "mean":
            out = relu(paddle.mean(x, axis=-1))
        elif shapes.get("kind") == "mean_keepdim":
            out = relu(paddle.mean(x, axis=[1], keepdim=True))
        elif shapes.get("kind") == "cast_in":
            out = relu(paddle.cast(x, "float32"))
        elif shapes.get("kind") == "cast_out":
            y = paddle.static.data("y", shapes["y"], "float32")
            b = paddle.static.data("b", shapes["b"], "float32")
            out = paddle.cast(paddle.add(paddle.matmul(x, y), b), "float64")
        elif shapes.get("kind") in ("slice", "slice_squeeze"):
            out = paddle.slice(
                x,
                axes=shapes["axes"],
                starts=shapes["starts"],
                ends=shapes["ends"],
            )
            drop = shapes.get("decrease_axis")
            if drop:
                out = paddle.squeeze(out, axis=drop)
            out = relu(out)
        elif shapes.get("kind") == "pad":
            out = paddle.nn.functional.pad(
                x,
                pad=[1, 0, 0, 0, 2, 1],
                mode="constant",
                value=shapes["pad_value"],
            )
            out = relu(out)
        else:
            y = paddle.static.data("y", shapes["y"], "float32")
            b = paddle.static.data("b", shapes["b"], "float32")
            z = paddle.add(paddle.matmul(x, y), b)
            if shapes.get("kind") == "multi_out":
                out = [
                    paddle.nn.functional.relu(z),
                    paddle.nn.functional.gelu(z),
                ]
            elif shapes.get("kind") == "gelu":
                out = paddle.nn.functional.gelu(z)
            elif shapes.get("kind") == "softmax":
                out = paddle.nn.functional.softmax(z, axis=-1)
            elif shapes.get("kind") == "layer_norm":
                scale = paddle.static.data(
                    "scale", shapes["scale"], "float32"
                )
                bias = paddle.static.data("bias", shapes["bias"], "float32")
                out = paddle.nn.functional.layer_norm(
                    z, shapes["bias"], weight=scale, bias=bias
                )
            else:
                out = relu(z)
    if not isinstance(out, list):
        out = [out]
    return main_program, startup_program, out


NON_TENSOR_KEYS = {
    "kind",
    "fused_only",
    "paddings",
    "pad_value",
    "axes",
    "starts",
    "ends",
    "decrease_axis",
    "x_dtype",
}


def make_feed(case, rng):
    if CASES[case].get("kind") == "concat_dynamic_axis":
        return {
            "x": rng.standard_normal(CASES[case]["x"]).astype("float32"),
            "y": rng.standard_normal(CASES[case]["y"]).astype("float32"),
            "axis": np.array(1, "int32"),
        }
    if CASES[case].get("x_dtype") == "int64":
        return {"x": rng.integers(-4, 5, size=CASES[case]["x"])}
    return {
        name: rng.standard_normal(dims).astype("float32")
        for name, dims in CASES[case].items()
        if name not in NON_TENSOR_KEYS
    }


def expected_output(case, feed):
    kind = CASES[case].get("kind")
    if kind in ("slice", "slice_squeeze"):
        index = [slice(None)] * len(CASES[case]["x"])
        for axis, begin, end in zip(
            CASES[case]["axes"], CASES[case]["starts"], CASES[case]["ends"]
        ):
            index[axis] = slice(begin, end)
        picked = feed["x"][tuple(index)]
        for axis in sorted(CASES[case].get("decrease_axis", []), reverse=True):
            picked = np.squeeze(picked, axis=axis)
        return [np.maximum(picked, 0)]
    if kind == "split":
        parts = np.split(feed["x"], 3, axis=-1)
        return [np.maximum(parts[0] + parts[2], 0)]
    if kind == "mean":
        return [np.maximum(feed["x"].mean(axis=-1), 0)]
    if kind == "mean_keepdim":
        return [np.maximum(feed["x"].mean(axis=1, keepdims=True), 0)]
    if kind == "max_pool":
        conv = _conv2d_np(feed["x"], feed["w"], (1, 1), 1, 1)
        win = np.lib.stride_tricks.sliding_window_view(conv, (2, 2), (2, 3))
        pooled = win[:, :, ::2, ::2].max(axis=(-2, -1))
        return [pooled]
    if kind == "avg_pool":
        pad = np.pad(feed["x"], ((0, 0), (0, 0), (1, 1), (1, 1)))
        win = np.lib.stride_tricks.sliding_window_view(pad, (2, 2), (2, 3))
        pooled = win[:, :, ::2, ::2].mean(axis=(-2, -1))
        return [pooled]
    if kind == "avg_pool_exclusive":
        pad = np.pad(feed["x"], ((0, 0), (0, 0), (1, 1), (1, 1)))
        ones = np.pad(
            np.ones_like(feed["x"]), ((0, 0), (0, 0), (1, 1), (1, 1))
        )
        sums = np.lib.stride_tricks.sliding_window_view(
            pad, (2, 2), (2, 3)
        )[:, :, ::2, ::2].sum(axis=(-2, -1))
        counts = np.lib.stride_tricks.sliding_window_view(
            ones, (2, 2), (2, 3)
        )[:, :, ::2, ::2].sum(axis=(-2, -1))
        return [sums / counts]
    if kind == "square":
        return [np.maximum(feed["x"] ** 2 + np.abs(feed["x"]), 0)]
    if kind == "erf_trig":
        trig = np.sin(feed["x"]) + np.cos(feed["x"])
        return [_erf(trig)]
    if kind == "reduce_max":
        return [np.maximum(feed["x"].max(axis=-1), 0)]
    if kind == "where":
        picked = np.where(feed["x"] > feed["y"], feed["x"], feed["y"] * 0.5)
        return [np.maximum(picked, 0)]
    if kind == "scale_floor":
        return [np.maximum(np.floor(feed["x"]) * 2.0 + 0.5, 0)]
    if kind == "sum":
        return [np.maximum(feed["x"].sum(axis=1, keepdims=True), 0)]
    if kind == "conv2d":
        conv = _conv2d_np(feed["x"], feed["w"], (1, 1), 1, 1)
        return [np.maximum(conv + feed["b"].reshape(1, -1, 1, 1), 0)]
    if kind == "conv1d":
        conv = _conv2d_np(
            feed["x"][:, :, :, None], feed["w"][:, :, :, None], (2, 1), 1, 0
        )
        return [np.maximum(conv[:, :, :, 0], 0)]
    if kind == "divide":
        return [np.maximum(feed["x"] / (np.abs(feed["y"]) + 0.5), 0)]
    if kind == "cast_in":
        return [np.maximum(feed["x"], 0).astype("float32")]
    if kind == "cast_out":
        return [(feed["x"] @ feed["y"] + feed["b"]).astype("float64")]
    if kind == "concat":
        merged = np.concatenate([feed["x"], feed["y"]], axis=1)
        return [np.maximum(merged, 0)]
    if kind == "sigmoid":
        return [np.maximum(1.0 / (1.0 + np.exp(-feed["x"])), 0)]
    if kind == "expand":
        return [np.maximum(np.broadcast_to(feed["x"], (4, 6)), 0)]
    if kind == "elementwise":
        z = np.exp(feed["x"]) + np.sqrt(np.abs(feed["y"]))
        return [np.maximum(z, np.minimum(feed["x"], feed["y"]))]
    if kind == "concat_dynamic_axis":
        merged = np.concatenate([feed["x"], feed["y"]], axis=1)
        return [np.maximum(merged, 0)]
    if kind == "pad":
        padded = np.pad(
            feed["x"],
            ((1, 0), (0, 0), (2, 1)),
            mode="constant",
            constant_values=CASES[case]["pad_value"],
        )
        return [np.maximum(padded, 0)]
    if kind == "mlp2":
        hidden = np.maximum(feed["x"] @ feed["w1"] + feed["b1"], 0)
        return [np.maximum(hidden @ feed["w2"] + feed["b2"], 0)]
    z = feed["x"] @ feed["y"] + feed["b"]
    if kind == "gelu":
        return [0.5 * z * (1.0 + _erf(z / np.sqrt(2.0)))]
    if kind == "softmax":
        shifted = np.exp(z - z.max(axis=-1, keepdims=True))
        return [shifted / shifted.sum(axis=-1, keepdims=True)]
    if kind == "layer_norm":
        mean = z.mean(axis=-1, keepdims=True)
        var = z.var(axis=-1, keepdims=True)
        norm = (z - mean) / np.sqrt(var + 1e-5)
        return [norm * feed["scale"] + feed["bias"]]
    if kind == "multi_out":
        return [
            np.maximum(z, 0),
            0.5 * z * (1.0 + _erf(z / np.sqrt(2.0))),
        ]
    return [np.maximum(z, 0)]


def run_once(case, enabled, feed, warmup=3, iterations=20):
    paddle.set_flags(
        {"FLAGS_enable_custom_engine": PASSES if enabled else ""}
    )
    main_program, startup_program, out = build_program(case)
    place = paddle.CustomPlace("tpu", 0)
    exe = paddle.static.Executor(place)
    exe.run(startup_program)

    # First calls pay for PJRT compilation and buffer uploads; measure steady
    # state so the ratio reflects dispatch, not compile.
    for _ in range(warmup):
        result = exe.run(main_program, feed=feed, fetch_list=out)
    start = time.perf_counter()
    for _ in range(iterations):
        result = exe.run(main_program, feed=feed, fetch_list=out)
    elapsed = time.perf_counter() - start
    return [np.asarray(item) for item in result], elapsed / iterations


@pytest.fixture(scope="module")
def device():
    if num_devices() < 1:
        pytest.skip("no TPU device visible")
    paddle.enable_static()
    yield None
    # Static mode is global; leaving it on breaks later dygraph tests.
    paddle.disable_static()


@pytest.mark.parametrize("case", list(CASES))
def test_fused_matches_numpy(device, case):
    rng = np.random.default_rng(0)
    feed = make_feed(case, rng)
    expected = expected_output(case, feed)
    fused, _ = run_once(case, True, feed)
    assert len(fused) == len(expected), "output count mismatch"
    error = max(
        float(np.max(np.abs(a - b))) for a, b in zip(fused, expected)
    )
    assert error <= 1e-4, f"{case}: fused vs numpy max abs error {error:.3e}"


@pytest.mark.parametrize(
    "case", [name for name in CASES if not CASES[name].get("fused_only")]
)
def test_fused_matches_per_op(device, case):
    rng = np.random.default_rng(0)
    feed = make_feed(case, rng)
    per_op, _ = run_once(case, False, feed)
    fused, _ = run_once(case, True, feed)
    assert len(fused) == len(per_op), "output count mismatch"
    for a, b in zip(fused, per_op):
        assert np.allclose(a, b, atol=1e-5, rtol=1e-5), (
            f"{case}: fused differs from per-op path"
        )
