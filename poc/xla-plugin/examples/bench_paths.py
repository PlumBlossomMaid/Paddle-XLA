#!/usr/bin/env python3
"""Latency of the MNIST MLP on four paths, normalised to the CPU backend.

    cpu-dygraph   nn.Layer in dygraph, CPU
    cpu-static    same layer through to_static(full_graph=True), CPU
    tpu-per-op    to_static on TPU, engine passes off (6 kernels)
    tpu-fused     to_static on TPU, engine passes on (1 region)

Both "forward only" (no host copy) and "forward + numpy()" (result downloaded)
are reported, because the TPU kernels leave their output on the device until
the host asks for it. Model: 784-128-10 MLP + softmax, batch 1000.

Usage:
    CUSTOM_DEVICE_ROOT=$PWD python3 examples/bench_paths.py
"""

import os
import sys
import time

import numpy as np
import paddle

from mnist_end_to_end import (  # noqa: E402  (same directory)
    BATCH,
    MNIST_DIR,
    MnistMLP,
    WithSoftmax,
    load_csv,
    to_static,
    train_cpu,
)

WARMUP = 5
ITERATIONS = 30


def measure(run):
    for _ in range(WARMUP):
        run()
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        run()
    return (time.perf_counter() - start) / ITERATIONS * 1e3


def weights_of(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def accuracy_of(run, images, labels):
    preds = []
    for start in range(0, len(images), BATCH):
        batch = images[start : start + BATCH]
        preds.append(np.asarray(run(batch)).argmax(1))
    return float((np.concatenate(preds) == labels).mean())


def main():
    train_x, train_y = load_csv(os.path.join(MNIST_DIR, "mnist_train_small.csv"))
    test_x, _test_y = load_csv(os.path.join(MNIST_DIR, "mnist_test.csv"))
    print(f"cpu cores: {os.cpu_count()}")

    trained = train_cpu(train_x, train_y)
    state = weights_of(trained)
    x_np = test_x[:BATCH]
    test_y = _test_y

    rows = []

    # 1) CPU, dygraph.
    paddle.set_device("cpu")
    paddle.disable_static()
    net = MnistMLP()
    net.set_state_dict(state)
    x = paddle.to_tensor(x_np)
    cpu_run = lambda b: net(paddle.to_tensor(b)).numpy()  # noqa: E731
    rows.append(
        (
            "cpu-dygraph",
            measure(lambda: net(x)),
            measure(lambda: net(x).numpy()),
            accuracy_of(cpu_run, test_x, test_y),
        )
    )

    # 2) CPU, the same program to_static produces.
    static_net = to_static(net, BATCH)
    static_run = lambda b: static_net(paddle.to_tensor(b)).numpy()  # noqa: E731
    rows.append(
        (
            "cpu-static",
            measure(lambda: static_net(x)),
            measure(lambda: static_net(x).numpy()),
            accuracy_of(static_run, test_x, test_y),
        )
    )

    # 3/4) TPU, per-op kernels and one fused region.
    for name, fused in (("tpu-per-op", False), ("tpu-fused", True)):
        paddle.set_flags({"FLAGS_enable_custom_engine": "" if not fused else ",".join(
            [
                "tpu_op_marker_pass",
                "tpu_sub_graph_extract_pass",
                "tpu_replace_with_engine_op_pass",
            ]
        )})
        paddle.set_device("tpu")
        # Load before wrapping: WithSoftmax prefixes the keys with "model.".
        inner = MnistMLP()
        inner.set_state_dict(state)
        model = WithSoftmax(inner)
        tpu = to_static(model, BATCH)
        tx = paddle.to_tensor(x_np)
        tpu_run = lambda b: tpu(paddle.to_tensor(b)).numpy()  # noqa: E731
        rows.append(
            (
                name,
                measure(lambda: tpu(tx)),
                measure(lambda: tpu(tx).numpy()),
                accuracy_of(tpu_run, test_x, test_y),
            )
        )

    cpu_forward = rows[0][1]
    cpu_total = rows[0][2]
    print()
    print(
        f"{'path':<13}{'acc':>7}{'fwd ms':>9}{'vs cpu':>8}"
        f"{'fwd+numpy':>11}{'vs cpu':>8}"
    )
    for name, forward, total, acc in rows:
        print(
            f"{name:<13}{acc:>7.4f}{forward:>9.3f}{cpu_forward / forward:>7.2f}x"
            f"{total:>11.3f}{cpu_total / total:>7.2f}x"
        )
    print("\nvs cpu = how many times faster than cpu-dygraph (cpu = 1.00x)")
    print("fwd ms = 1000 images, result left on the device; fwd+numpy adds the copy back")
    return 0


if __name__ == "__main__":
    sys.exit(main())
