"""Runs the MLP on the Paddle TPU plugin and dumps logits + timings.

Invoked by benchmarks/cross_framework.py in a separate process: torch and the
Paddle plugin each bring their own PJRT client, and keeping them apart avoids
two clients fighting over the same device.
"""

import json
import os
import sys
import time

import numpy as np
import paddle


def main():
    weights_path, images_path, out_path = sys.argv[1:4]
    weights = np.load(weights_path)
    images = np.load(images_path)
    labels = None

    paddle.set_device("tpu")
    w1 = paddle.to_tensor(weights["w1"])
    b1 = paddle.to_tensor(weights["b1"])
    w2 = paddle.to_tensor(weights["w2"])
    b2 = paddle.to_tensor(weights["b2"])

    batch = 1000

    def infer():
        out = []
        for start in range(0, len(images), batch):
            x = paddle.to_tensor(images[start : start + batch])
            h = paddle.nn.functional.relu(paddle.add(paddle.matmul(x, w1), b1))
            out.append(paddle.add(paddle.matmul(h, w2), b2).numpy())
        return np.concatenate(out, axis=0)

    t0 = time.perf_counter()
    logits = infer()  # first pass pays XLA compilation
    cold_ms = (time.perf_counter() - t0) * 1e3

    warm = []
    for _ in range(3):
        t0 = time.perf_counter()
        logits = infer()
        warm.append((time.perf_counter() - t0) * 1e3)

    np.savez(
        out_path,
        logits=logits,
        cold_ms=cold_ms,
        warm_ms=float(np.median(warm)),
    )
    print(json.dumps({"cold_ms": cold_ms, "warm_ms": float(np.median(warm))}))


if __name__ == "__main__":
    main()
