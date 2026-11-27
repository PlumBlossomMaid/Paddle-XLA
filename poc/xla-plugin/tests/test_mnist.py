"""Real-model check: train a small MLP on CPU, run the same weights on TPU.

Usage:
    CUSTOM_DEVICE_ROOT=$(dirname $PWD) python3 tests/test_mnist.py

This is the end-to-end validation the per-op tests cannot give: realistic
non-square shapes (784x128, 128x10), thousands of rows, and a comparison against
the CPU backend's own logits and accuracy.
"""

import os
import sys
import time

import numpy as np
import paddle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/content/sample_data"
HIDDEN = 128


def load_csv(path):
    raw = np.loadtxt(path, delimiter=",", dtype="float32")
    labels = raw[:, 0].astype("int64")
    images = raw[:, 1:] / 255.0
    return images, labels


def train_cpu(images, labels, epochs=3, batch=128):
    paddle.set_device("cpu")
    paddle.seed(0)
    net = paddle.nn.Sequential(
        paddle.nn.Linear(images.shape[1], HIDDEN),
        paddle.nn.ReLU(),
        paddle.nn.Linear(HIDDEN, 10),
    )
    optimizer = paddle.optimizer.Adam(learning_rate=1e-3, parameters=net.parameters())
    loss_fn = paddle.nn.CrossEntropyLoss()

    x = paddle.to_tensor(images)
    y = paddle.to_tensor(labels)
    n = len(images)
    for epoch in range(epochs):
        perm = np.random.RandomState(epoch).permutation(n)
        total = 0.0
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            logits = net(x[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            total += float(loss) * len(idx)
        print(f"  cpu epoch {epoch + 1}: loss {total / n:.4f}")
    return [p.numpy() for p in net.parameters()]


def logits_cpu(weights, images):
    w1, b1, w2, b2 = weights
    x = paddle.to_tensor(images)
    h = paddle.nn.functional.relu(
        paddle.add(paddle.matmul(x, paddle.to_tensor(w1)), paddle.to_tensor(b1))
    )
    return paddle.add(paddle.matmul(h, paddle.to_tensor(w2)), paddle.to_tensor(b2)).numpy()


def logits_tpu(weights, images, batch=1000):
    w1, b1, w2, b2 = weights
    w1_t, b1_t = paddle.to_tensor(w1), paddle.to_tensor(b1)
    w2_t, b2_t = paddle.to_tensor(w2), paddle.to_tensor(b2)
    out = []
    for start in range(0, len(images), batch):
        x = paddle.to_tensor(images[start : start + batch])
        h = paddle.nn.functional.relu(
            paddle.add(paddle.matmul(x, w1_t), b1_t)
        )
        out.append(paddle.add(paddle.matmul(h, w2_t), b2_t).numpy())
    return np.concatenate(out, axis=0)


def accuracy(logits, labels):
    return float((logits.argmax(axis=1) == labels).mean())


def main():
    print("loading mnist ...")
    train_x, train_y = load_csv(os.path.join(DATA, "mnist_train_small.csv"))
    test_x, test_y = load_csv(os.path.join(DATA, "mnist_test.csv"))
    print(f"train {train_x.shape}  test {test_x.shape}")

    print("training on cpu ...")
    weights = train_cpu(train_x, train_y)

    t0 = time.perf_counter()
    cpu_logits = logits_cpu(weights, test_x)
    cpu_ms = (time.perf_counter() - t0) * 1e3
    cpu_acc = accuracy(cpu_logits, test_y)

    print("running inference on tpu ...")
    paddle.set_device("tpu")
    t0 = time.perf_counter()
    tpu_logits = logits_tpu(weights, test_x)   # first pass pays XLA compilation
    cold_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    tpu_logits_warm = logits_tpu(weights, test_x)   # executables are cached now
    warm_ms = (time.perf_counter() - t0) * 1e3
    tpu_acc = accuracy(tpu_logits_warm, test_y)

    diff = float(np.max(np.abs(tpu_logits_warm - cpu_logits)))
    same_pred = float((tpu_logits_warm.argmax(1) == cpu_logits.argmax(1)).mean())
    same_cold = float((tpu_logits.argmax(1) == tpu_logits_warm.argmax(1)).mean())
    print(f"cold/warm prediction agreement {same_cold:.6f}")

    print(f"cpu accuracy {cpu_acc:.4f} ({cpu_ms:.0f} ms)")
    print(f"tpu accuracy {tpu_acc:.4f} (cold {cold_ms:.0f} ms / warm {warm_ms:.0f} ms)")
    print(f"max |logit diff| {diff:.3e}, prediction agreement {same_pred:.6f}")

    ok = abs(tpu_acc - cpu_acc) < 1e-6 and diff < 1e-2 and same_pred > 0.999
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
