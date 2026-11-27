"""Cross-framework acceptance: torch (CPU + TPU) vs the Paddle TPU plugin.

Usage:
    python3 benchmarks/cross_framework.py [--gate] [--json out.json]

Runs three backends on the same MLP, weights and test set:

    torch-cpu    reference numerics (f32)
    torch-tpu    PyTorch's native TPU backend (its f32 matmul is bf16!)
    paddle-tpu   this plugin (HIGHEST precision by default)

Each backend runs in its own process: torch and Paddle bring separate PJRT
clients, and one process cannot hold the TPU twice.

Gates: with --gate, accuracy must match torch-cpu (|Δacc| < 1e-3, prediction
agreement > 99.9%, max logit diff < 1e-2). Performance parity is the Phase 3
(Custom Engine) target, so it is reported rather than enforced.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HIDDEN = 128
EPOCHS = 3
BATCH = 128


def load_csv(path):
    raw = np.loadtxt(path, delimiter=",", dtype="float32")
    return raw[:, 1:] / 255.0, raw[:, 0].astype("int64")


def accuracy(logits, labels):
    return float((logits.argmax(axis=1) == labels).mean())


def run_side(script_name, weights_path, images_path, out_path):
    env = dict(os.environ)
    env.setdefault("CUSTOM_DEVICE_ROOT", os.path.join(ROOT, "poc", "xla-plugin"))
    subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, script_name),
            weights_path,
            images_path,
            out_path,
        ],
        check=True,
        env=env,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    train_x, train_y = load_csv("/content/sample_data/mnist_train_small.csv")
    test_x, test_y = load_csv("/content/sample_data/mnist_test.csv")

    with tempfile.TemporaryDirectory() as tmp:
        weights_path = os.path.join(tmp, "weights.npz")
        images_path = os.path.join(tmp, "images.npy")
        torch_out = os.path.join(tmp, "torch.npz")
        paddle_out = os.path.join(tmp, "paddle.npz")
        np.save(images_path, test_x)

        print("running torch (cpu + tpu) ...", flush=True)
        run_side("_torch_infer.py", weights_path, images_path, torch_out)
        print("running paddle-tpu ...", flush=True)
        run_side("_paddle_infer.py", weights_path, images_path, paddle_out)

        torch_result = np.load(torch_out)
        paddle_result = np.load(paddle_out)

    cpu_logits = torch_result["cpu_logits"]
    torch_logits = torch_result["tpu_logits"]
    paddle_logits = paddle_result["logits"]

    rows = [
        ("torch-cpu", cpu_logits, float(torch_result["cpu_ms"]), float(torch_result["cpu_ms"])),
        ("torch-tpu", torch_logits, float(torch_result["cold_ms"]), float(torch_result["warm_ms"])),
        ("paddle-tpu", paddle_logits, float(paddle_result["cold_ms"]), float(paddle_result["warm_ms"])),
    ]

    print()
    print(f"{'backend':<11} {'acc':>7} {'max|d| vs cpu':>14} {'agree':>8} {'cold ms':>9} {'warm ms':>9}")
    for name, logits, cold, warm in rows:
        diff = float(np.max(np.abs(logits - cpu_logits)))
        agree = float((logits.argmax(1) == cpu_logits.argmax(1)).mean())
        print(f"{name:<11} {accuracy(logits, test_y):>7.4f} {diff:>14.3e} {agree:>8.4f} {cold:>9.1f} {warm:>9.1f}")

    payload = {
        "accuracy": {name: accuracy(logits, test_y) for name, logits, _, _ in rows},
        "max_logit_diff_vs_cpu": {name: float(np.max(np.abs(logits - cpu_logits))) for name, logits, _, _ in rows},
        "prediction_agreement_vs_cpu": {name: float((logits.argmax(1) == cpu_logits.argmax(1)).mean()) for name, logits, _, _ in rows},
        "cold_ms": {name: cold for name, _, cold, _ in rows},
        "warm_ms": {name: warm for name, _, _, warm in rows},
    }
    payload["warm_ratio_paddle_vs_torch_tpu"] = payload["warm_ms"]["paddle-tpu"] / payload["warm_ms"]["torch-tpu"]

    if args.json:
        with open(args.json, "w") as fp:
            json.dump(payload, fp, indent=2)
        print(f"\njson written to {args.json}")

    acc = payload["accuracy"]
    ok = (
        abs(acc["paddle-tpu"] - acc["torch-cpu"]) < 1e-3
        and payload["prediction_agreement_vs_cpu"]["paddle-tpu"] > 0.999
        and payload["max_logit_diff_vs_cpu"]["paddle-tpu"] < 1e-2
    )
    print()
    print(f"precision gate (paddle-tpu vs torch-cpu): {'PASS' if ok else 'FAIL'}")
    print(
        f"perf: paddle-tpu warm {payload['warm_ms']['paddle-tpu']:.1f} ms vs "
        f"torch-tpu {payload['warm_ms']['torch-tpu']:.1f} ms "
        f"({payload['warm_ratio_paddle_vs_torch_tpu']:.2f}x). "
        "Parity is the Phase 3 target, not a Phase 1 gate."
    )
    return 0 if (ok or not args.gate) else 1


if __name__ == "__main__":
    sys.exit(main())
