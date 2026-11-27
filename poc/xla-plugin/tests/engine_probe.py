"""Custom Engine probe: run a static graph through the TPU engine passes.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/engine_probe.py

It enables the three translate passes and runs a small static program. Expected
output at the current stage:

    [tpu-engine] grouping 3 ops: pd_op.matmul pd_op.add pd_op.relu
    [tpu-engine] replaced group with custom_engine.tpu_engine (3 inputs, 1 outputs)
    [tpu-engine] lowered -> custom_engine.tpu_engine (1 inputs, 1 outputs)
    [tpu-engine] graph_engine_build not implemented yet

`graph_engine_build` / `graph_engine_execute` are still stubs, so the fetched
value is not meaningful yet; see docs/devlog.md section "Custom Engine 起步".
"""

import os
import sys

import numpy as np
import paddle

PASSES = ",".join(
    [
        "tpu_op_marker_pass",
        "tpu_sub_graph_extract_pass",
        "tpu_replace_with_engine_op_pass",
    ]
)


def main():
    paddle.set_flags({"FLAGS_enable_custom_engine": PASSES})
    paddle.enable_static()

    place = paddle.CustomPlace("tpu", 0)
    main_program = paddle.static.Program()
    startup_program = paddle.static.Program()
    with paddle.static.program_guard(main_program, startup_program):
        x = paddle.static.data("x", [4, 8], "float32")
        y = paddle.static.data("y", [8, 8], "float32")
        b = paddle.static.data("b", [8], "float32")
        z = paddle.add(paddle.matmul(x, y), b)
        out = paddle.nn.functional.relu(z)

    exe = paddle.static.Executor(place)
    exe.run(startup_program)
    feed = {
        "x": np.ones((4, 8), "float32"),
        "y": np.ones((8, 8), "float32"),
        "b": np.zeros(8, "float32"),
    }
    try:
        result = exe.run(main_program, feed=feed, fetch_list=[out])[0]
        print("fetched value:", np.asarray(result).ravel()[:4])
        print("expected value (once build/execute land): 8.0")
    except Exception as exc:  # noqa: BLE001 - probe reports, does not gate
        print("execution failed:", type(exc).__name__, str(exc).splitlines()[0][:120])
    return 0


if __name__ == "__main__":
    sys.exit(main())
