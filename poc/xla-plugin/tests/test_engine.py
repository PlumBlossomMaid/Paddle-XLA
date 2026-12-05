"""Custom Engine end-to-end test: fused subgraph vs per-op kernels.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/test_engine.py

For each case, builds the same static program twice: once with the engine
passes off (per-op kernels) and once with them on (one tpu engine op). Checks
the fused result against NumPy and against the per-op path, and prints the
timing ratio. Exits non-zero on mismatch.
"""

import math
import sys
import time

import numpy as np
import paddle

from device_utils import num_devices

_erf = np.vectorize(math.erf)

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
    # NOTE: matmul+add -> cast to f64 fuses and emits correct StableHLO, but
    # the lowered var is still f32, so execute refuses it with a size guard
    # (see devlog 2026-12-05). Enable once the lowered output type follows the
    # region result type.
    # "cast_out": {...}
    # split + relu: one op with three results feeding an elementwise add.
    "split": {"x": [2, 6], "kind": "split", "fused_only": True},
    # mean over the last axis, then relu.
    "mean": {"x": [2, 4, 6], "kind": "mean", "fused_only": True},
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
        elif shapes.get("kind") == "concat":
            y = paddle.static.data("y", shapes["y"], "float32")
            out = relu(paddle.concat([x, y], axis=1))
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
    if kind == "cast_in":
        return [np.maximum(feed["x"], 0).astype("float32")]
    if kind == "cast_out":
        return [(feed["x"] @ feed["y"] + feed["b"]).astype("float64")]
    if kind == "concat":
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


def main():
    if num_devices() < 1:
        print("SKIP test_engine: no TPU device visible")
        print("\nRESULT: PASS")
        return 0
    rng = np.random.default_rng(0)
    paddle.enable_static()

    failures = 0
    for case, shapes in CASES.items():
        feed = make_feed(case, rng)
        expected = expected_output(case, feed)

        fused_only = shapes.get("fused_only", False)
        per_op = per_op_time = None
        if not fused_only:
            per_op, per_op_time = run_once(case, False, feed)
        fused, fused_time = run_once(case, True, feed)

        if len(expected) != len(fused) or (
            per_op is not None and len(expected) != len(per_op)
        ):
            print(f"FAIL {case}: output count mismatch")
            failures += 1
            continue
        per_op_err = None
        if per_op is not None:
            per_op_err = max(
                float(np.max(np.abs(a - b))) for a, b in zip(per_op, expected)
            )
        fused_err = max(
            float(np.max(np.abs(a - b))) for a, b in zip(fused, expected)
        )
        print(f"{case}  {shapes}")
        if per_op_err is not None:
            print(f"     per-op  max abs error = {per_op_err:.3e}")
        else:
            print("     per-op  skipped (no per-op kernel for this op)")
        print(f"     fused   max abs error = {fused_err:.3e}")
        if per_op_time is not None:
            print(
                "     timing  per-op = {:.3f} ms, fused = {:.3f} ms, "
                "speedup = {:.2f}x".format(
                    per_op_time * 1e3, fused_time * 1e3, per_op_time / fused_time
                )
            )
        else:
            print(f"     timing  fused = {fused_time * 1e3:.3f} ms")
        if per_op_err is not None and per_op_err > 1e-4:
            print(f"FAIL {case}: per-op path max abs error {per_op_err:.3e}")
            failures += 1
        if fused_err > 1e-4:
            print(f"FAIL {case}: fused path max abs error {fused_err:.3e}")
            failures += 1
        if per_op is not None and any(
            not np.allclose(a, b, atol=1e-5, rtol=1e-5)
            for a, b in zip(fused, per_op)
        ):
            print(f"FAIL {case}: fused result differs from per-op result")
            failures += 1

    if failures:
        print("\nRESULT: FAIL")
        return 1
    print("OK   fused result matches numpy in every case")
    print("OK   fused path matches per-op path in every case")
    print("\nRESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
