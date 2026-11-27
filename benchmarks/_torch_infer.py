"""Trains the MLP on torch-cpu, then runs it on torch-cpu and torch-tpu.

Done in a child process so the parent never imports torch (importing torch
registers its TPU backend and would claim the device).
"""

import sys
import time

import numpy as np
import torch

HIDDEN = 128
EPOCHS = 3
BATCH = 128


def load_csv(path):
    raw = np.loadtxt(path, delimiter=",", dtype="float32")
    return raw[:, 1:] / 255.0, raw[:, 0].astype("int64")


def train(train_x, train_y):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(train_x.shape[1], HIDDEN),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, 10),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    x = torch.from_numpy(train_x)
    y = torch.from_numpy(train_y)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(x))
        for start in range(0, len(x), BATCH):
            idx = perm[start : start + BATCH]
            loss = loss_fn(net(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {
        "w1": net[0].weight.detach().numpy().T.astype("float32"),
        "b1": net[0].bias.detach().numpy().astype("float32"),
        "w2": net[2].weight.detach().numpy().T.astype("float32"),
        "b2": net[2].bias.detach().numpy().astype("float32"),
    }


def run(weights, images, device, batch=1000):
    w1 = torch.from_numpy(weights["w1"]).to(device)
    b1 = torch.from_numpy(weights["b1"]).to(device)
    w2 = torch.from_numpy(weights["w2"]).to(device)
    b2 = torch.from_numpy(weights["b2"]).to(device)
    out = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start : start + batch]).to(device)
        h = torch.relu(x @ w1 + b1)
        out.append((h @ w2 + b2).cpu().numpy())
    if device.type != "cpu":
        torch.accelerator.synchronize()
    return np.concatenate(out, axis=0)


def main():
    weights_path, images_path, out_path = sys.argv[1:4]
    train_x, train_y = load_csv("/content/sample_data/mnist_train_small.csv")
    images = np.load(images_path)

    weights = train(train_x, train_y)
    np.savez(weights_path, **weights)

    t0 = time.perf_counter()
    cpu_logits = run(weights, images, torch.device("cpu"))
    cpu_ms = (time.perf_counter() - t0) * 1e3

    tpu_device = torch.device("tpu")
    t0 = time.perf_counter()
    tpu_logits = run(weights, images, tpu_device)
    cold_ms = (time.perf_counter() - t0) * 1e3

    warm = []
    for _ in range(3):
        t0 = time.perf_counter()
        tpu_logits = run(weights, images, tpu_device)
        warm.append((time.perf_counter() - t0) * 1e3)

    np.savez(
        out_path,
        cpu_logits=cpu_logits,
        tpu_logits=tpu_logits,
        cpu_ms=cpu_ms,
        cold_ms=cold_ms,
        warm_ms=float(np.median(warm)),
    )
    print(f"torch side ok: cpu {cpu_ms:.0f} ms, tpu cold {cold_ms:.0f} / warm {np.median(warm):.1f} ms")


if __name__ == "__main__":
    main()
