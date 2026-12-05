#!/usr/bin/env python3
"""MNIST on TPU, end to end, written the modern way: nn.Layer + to_static.

No `paddle.static.Executor` and no hand-written static program. The model is a
regular `nn.Layer`; `paddle.jit.to_static(..., full_graph=True)` turns it into a
PIR program (SOT) that both the training loop and the TPU inference use.

  1. train a 784-128-10 MLP on the CPU backend through the to_static program,
  2. rebuild the same layer on the TPU and wrap it with to_static again,
  3. run the test set with the custom engine passes off: six per-op kernels,
  4. run it with the passes on: the whole graph as one StableHLO module,
  5. compare probabilities, accuracy and steady-state latency.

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


class MnistMLP(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.fc1 = paddle.nn.Linear(784, HIDDEN)
        self.fc2 = paddle.nn.Linear(HIDDEN, 10)

    def forward(self, x):
        # logits, not probabilities: CrossEntropyLoss expects logits.
        return self.fc2(paddle.nn.functional.relu(self.fc1(x)))


class WithSoftmax(paddle.nn.Layer):
    """Inference wrapper: the softmax is part of the program that gets fused."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return paddle.nn.functional.softmax(self.model(x), axis=-1)


def load_csv(path):
    if not os.path.exists(path):
        raise SystemExit(
            f"missing {path}; point MNIST_DIR at a directory holding "
            "mnist_train_small.csv and mnist_test.csv (Colab ships them in "
            "/content/sample_data)"
        )
    raw = np.loadtxt(path, delimiter=",", dtype=np.float32)
    return raw[:, 1:] / 255.0, raw[:, 0].astype("int64")


def to_static(model, batch):
    """full_graph=True is what makes this a static program: without it
    to_static keeps a dygraph fallback and the engine passes never run."""
    return paddle.jit.to_static(
        model,
        full_graph=True,
        input_spec=[paddle.static.InputSpec([batch, 784], "float32")],
    )


def train_cpu(images, labels, epochs=3, batch=128):
    paddle.set_device("cpu")
    paddle.disable_static()
    paddle.seed(0)

    model = to_static(MnistMLP(), batch)
    optimizer = paddle.optimizer.Adam(1e-3, parameters=model.parameters())
    loss_fn = paddle.nn.CrossEntropyLoss()
    x = paddle.to_tensor(images)
    y = paddle.to_tensor(labels)
    for epoch in range(epochs):
        perm = np.random.RandomState(epoch).permutation(len(images))
        total = 0.0
        for start in range(0, len(images), batch):
            idx = perm[start : start + batch]
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            total += float(loss) * len(idx)
        print(f"  cpu epoch {epoch + 1} (to_static): loss {total / len(images):.4f}")
    return model


def tpu_model(trained):
    """Move the trained weights to the TPU and wrap the layer for inference."""
    state = {name: value.clone() for name, value in trained.state_dict().items()}
    paddle.set_device("tpu")
    model = MnistMLP()
    model.set_state_dict(state)
    return to_static(WithSoftmax(model), BATCH)


def predict(model, images):
    chunks = []
    for start in range(0, len(images), BATCH):
        batch = images[start : start + BATCH]
        chunks.append(model(paddle.to_tensor(batch)).numpy())
    return np.concatenate(chunks, axis=0)


def time_model(model, images, warmup=3, iterations=20):
    x = paddle.to_tensor(images[:BATCH])
    for _ in range(warmup):
        model(x)
    start = time.perf_counter()
    for _ in range(iterations):
        model(x)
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

    print("training on cpu through the to_static program ...")
    trained = train_cpu(train_x, train_y)

    results = {}
    for name, fused in (("per-op", False), ("fused", True)):
        paddle.set_flags({"FLAGS_enable_custom_engine": PASSES if fused else ""})
        model = tpu_model(trained)
        probs = predict(model, test_x)
        ms = time_model(model, test_x)
        results[name] = (probs, ms)

    (per_op_probs, per_op_ms) = results["per-op"]
    (fused_probs, fused_ms) = results["fused"]
    per_op_acc = float((per_op_probs.argmax(1) == test_y).mean())
    fused_acc = float((fused_probs.argmax(1) == test_y).mean())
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
