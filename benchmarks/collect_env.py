"""Collects the environment facts next to a benchmark run.

Every number reported by benchmarks/*.json is only meaningful together with
this snapshot, so run this in the same session as the benchmarks.

Usage: python3 benchmarks/collect_env.py [--json out.json]
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

TPU_ENV_KEYS = [
    "TPU_ACCELERATOR_TYPE",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
    "TPU_WORKER_ID",
    "TPU_SKIP_MDS_QUERY",
    "PJRT_DEVICE",
    "XRT_TPU_CONFIG",
    "COLAB_RELEASE_TAG",
]


def run(cmd):
    try:
        out = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=30
        )
        return (out.stdout or out.stderr).strip()
    except Exception as exc:  # noqa: BLE001 - environment probing must not fail
        return f"<error: {exc}>"


def meminfo():
    info = {}
    try:
        with open("/proc/meminfo") as fp:
            for line in fp:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = int(rest.strip().split()[0]) // 1024
    except OSError:
        return {"MemTotalMiB": 0, "MemAvailableMiB": 0}
    return {
        "MemTotalMiB": info.get("MemTotal", 0),
        "MemAvailableMiB": info.get("MemAvailable", 0),
    }


def cpu_model():
    try:
        with open("/proc/cpuinfo") as fp:
            for line in fp:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def pip_version(package):
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:  # noqa: BLE001
        return None


def libtpu_info():
    try:
        import libtpu

        path = os.path.join(os.path.dirname(libtpu.__file__), "libtpu.so")
        return {
            "path": path,
            "size_bytes": os.path.getsize(path),
            "pip_version": pip_version("libtpu"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    snapshot = {
        "utc_time": run("date -u +%Y-%m-%dT%H:%M:%SZ"),
        "os": run("cat /etc/os-release | tr '\\n' ' '"),
        "kernel": platform.release(),
        "glibc": run("ldd --version | head -1"),
        "python": sys.version.split()[0],
        "compilers": {
            "gcc": run("gcc --version | head -1"),
            "g++": run("g++ --version | head -1"),
            "cmake": run("cmake --version | head -1"),
        },
        "cpu": {
            "model": cpu_model(),
            "logical_cores": os.cpu_count(),
        },
        "memory": meminfo(),
        "disk_free_gb": round(shutil.disk_usage("/content").free / (1024**3), 2),
        "tpu_env": {key: os.environ.get(key) for key in TPU_ENV_KEYS},
        "libtpu": libtpu_info(),
        "packages": {
            "paddlepaddle": pip_version("paddlepaddle"),
            "numpy": pip_version("numpy"),
            "jax": pip_version("jax"),
            "jaxlib": pip_version("jaxlib"),
            "torch": pip_version("torch"),
        },
    }

    text = json.dumps(snapshot, indent=2, ensure_ascii=False)
    if args.json:
        with open(args.json, "w") as fp:
            fp.write(text + "\n")
        print(f"env snapshot written to {args.json}")
    else:
        print(text)


if __name__ == "__main__":
    main()
