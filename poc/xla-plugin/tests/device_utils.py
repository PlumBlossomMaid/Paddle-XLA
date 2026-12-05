"""Device helpers shared by the tests.

The plugin exports ``pxla_tpu_device_count`` so a single-chip VM (Colab free
tier, v5e-1) can skip multi-device checks instead of failing. Nothing here
imports jax/tensorflow: two PJRT clients in one process fight over the device.
"""

import ctypes
import os


def _plugin_path():
    root = os.environ.get(
        "CUSTOM_DEVICE_ROOT",
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    return os.path.join(root, "libpaddle-custom-tpu.so")


def num_devices():
    """Number of devices visible to the PJRT client (0 when unusable)."""
    try:
        lib = ctypes.CDLL(_plugin_path())
    except OSError:
        return 0  # not built here (CI), so tests skip instead of failing
    lib.pxla_tpu_device_count.restype = ctypes.c_int
    return lib.pxla_tpu_device_count()


def require_devices(count, what="this check"):
    """True if at least ``count`` devices are visible; prints a SKIP otherwise."""
    found = num_devices()
    if found < count:
        print(f"SKIP {what}: needs {count} TPU device(s), found {found}")
        return False
    return True
