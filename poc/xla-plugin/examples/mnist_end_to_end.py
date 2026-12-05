#!/usr/bin/env python3
"""MNIST on TPU, end to end: per-op kernels vs one fused static graph.

The hello-world for this backend, built so both execution paths are measured
on the *same* program and the *same* weights:

  1. train a 784-128-10 MLP on the CPU backend (Paddle, dygraph),
  2. build one static program (matmul -> add -> relu -> matmul -> add -> softmax),
  3. run it with the custom engine passes off: six per-op kernels,
  4. run it with the passes on: the whole graph as one StableHLO module,
  5. compare logits, accuracy and steady-state latency.

Usage (Colab TPU runtime):
    CUSTOM_DEVICE_ROOT=$PWD python3 examples/mnist_end_to_end.py
    MNIST_DIR=/path/to/csv/dir CUSTOM_DEVICE_ROOT=$PWD python3 examples/mnist_end_to_end.py

Expects mnist_train_small.csv / mnist_test.csv (Colab's /content/sample_data).
Exit code 0 only if both paths agree and the accuracy is sane.
"""

import os
import sys
import time

import numpy as np
import paddle

HIDDEN = 128
BATCH = 1000
PASSES = ",".join(
    [
        "tpu_op_marker_pass",
        "tpu_sub_graph_extract_pass",
        "tpu_replace_with_engine_op_pass",
    ]
)
MNIST_DIR = os.environ.get("MNIST_DIR", "/content/sample_data")


def load_csv(path):
    if not os.path.exists(path):
        raise SystemExit(
            f"missing {path}; point MNIST_DIR at a directory holding "
            "mnist_train_small.csv and mnist_test.csv (Colab ships them in "
            "/content/sample_data)"
        )
    raw = np.loadtxt(path, delimiter=",", dtype=np.float32)
    return raw[:, 1:] / 255.0, raw[:, 0].astype("int64")


def train_cpu(images, labels, epochs=3, batch=128):
    paddle.set_device("cpu")
    paddle.seed(0)
    net = paddle.nn.Sequential(
        paddle.nn.Linear(images.shape[1], HIDDEN),
        paddle.nn.ReLU(),
        paddle.nn.Linear(HIDDEN, 10),
    )
    optimizer = paddle.optimizer.Adam(1e-3, parameters=net.parameters())
    loss_fn = paddle.nn.CrossEntropyLoss()
    x = paddle.to_tensor(images)
    y = paddle.to_tensor(labels)
    for epoch in range(epochs):
        perm = np.random.RandomState(epoch).permutation(len(images))
        total = 0.0
        for start in range(0, len(images), batch):
            idx = perm[start : start + batch]
            loss = loss_fn(net(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            total += float(loss) * len(idx)
        print(f"  cpu epoch {epoch + 1}: loss {total / len(images):.4f}")
    return [p.numpy().astype("float32") for p in net.parameters()]


def build_program(batch):
    """One static program; weights are feed targets so both paths get the same
    inputs (the upload cost is therefore part of both measurements)."""
    main = paddle.static.Program()
    startup = paddle.static.Program()
    relu = paddle.nn.functional.relu
    with paddle.static.program_guard(main, startup):
        x = paddle.static.data("x", [batch, 784], "float32")
        w1 = paddle.static.data("w1", [784, HIDDEN], "float32")
        b1 = paddle.static.data("b1", [HIDDEN], "float32")
        w2 = paddle.static.data("w2", [HIDDEN, 10], "float32")
        b2 = paddle.static.data("b2", [10], "float32")
        hidden = relu(paddle.add(paddle.matmul(x, w1), b1))
        logits = paddle.add(paddle.matmul(hidden, w2), b2)
        probs = paddle.nn.functional.softmax(logits, axis=-1)
    return main, startup, probs


def run_path(weights, images, fused):
    """Run the whole test set through one static program with the passes off
    (per-op kernels) or on (one fused graph). Returns everything the timing
    step needs."""
    paddle.set_flags({"FLAGS_enable_custom_engine": PASSES if fused else ""})
    paddle.enable_static()
    main, startup, probs = build_program(BATCH)
    exe = paddle.static.Executor(paddle.CustomPlace("tpu", 0))
    exe.run(startup)
    w1, b1, w2, b2 = weights

    def feed_of(start, count=BATCH):
        return {
            "x": images[start : start + count],
            "w1": w1,
            "b1": b1,
            "w2": w2,
            "b2": b2,
        }

    chunks = []
    for start in range(0, len(images), BATCH):
        count = min(BATCH, len(images) - start)
        out = exe.run(main, feed=feed_of(start, count), fetch_list=[probs])
        chunks.append(np.asarray(out[0]))
    return np.concatenate(chunks, axis=0), exe, main, probs, feed_of


def time_path(exe, main, probs, images, feed_of, warmup=3, iterations=20):
    for _ in range(warmup):
        exe.run(main, feed=feed_of(0), fetch_list=[probs])
    start = time.perf_counter()
    for _ in range(iterations):
        exe.run(main, feed=feed_of(0), fetch_list=[probs])
    return (time.perf_counter() - start) / iterations * 1e3


def ascii_digit(image):
    ramp = " .:-=+*#%@"
    rows = []
    for row in image.reshape(28, 28):
        rows.append("".join(ramp[min(int(v * 9.99), 9)] for v in row))
    return "\n".join(rows)


def main():
    train_x, train_y = load_csv(os.path.join(MNIST_DIR, "mnist_train_small.csv"))
    test_x, test_y = load_csv(os.path.join(MNIST_DIR, "mnist_test.csv"))
    print(f"mnist: train {train_x.shape}, test {test_x.shape}")

    print("training on cpu ...")
    weights = train_cpu(train_x, train_y)

    per_op_probs, exe, main_prog, probs, feed_of = run_path(weights, test_x, fused=False)
    per_op_acc = float((per_op_probs.argmax(1) == test_y).mean())
    per_op_ms = time_path(exe, main_prog, probs, test_x, feed_of)

    fused_probs, exe, main_prog, probs, feed_of = run_path(weights, test_x, fused=True)
    fused_acc = float((fused_probs.argmax(1) == test_y).mean())
    fused_ms = time_path(exe, main_prog, probs, test_x, feed_of)

    diff = float(np.max(np.abs(per_op_probs - fused_probs)))
    agree = float((per_op_probs.argmax(1) == fused_probs.argmax(1)).mean())

    print()
    print(f"{'path':<10}{'accuracy':>10}{'ms/1000 imgs':>15}")
    print(f"{'per-op':<10}{per_op_acc:>10.4f}{per_op_ms:>15.3f}")
    print(f"{'fused':<10}{fused_acc:>10.4f}{fused_ms:>15.3f}")
    print(f"fused speedup {per_op_ms / fused_ms:.2f}x")
    print(f"max |prob diff| {diff:.3e}, prediction agreement {agree:.6f}")

    rng = np.random.RandomState(7)
    print("\nthree test digits:")
    for index in rng.choice(len(test_x), 3, replace=False):
        got = int(fused_probs[index].argmax())
        print(f"\n#{index} predicted {got}, true {test_y[index]}")
        print(ascii_digit(test_x[index]))

    ok = (
        abs(per_op_acc - fused_acc) < 1e-9
        and agree == 1.0
        and diff < 1e-5
        and per_op_acc > 0.85
    )
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
