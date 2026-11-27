"""Runtime knobs for the Paddle TPU plugin.

The plugin is a shared library loaded by Paddle, so the knobs are exposed as
plain C symbols and reached through ctypes. This means precision can be changed
while the process is running, without reloading Paddle or rebuilding the plugin:

    import paddle_xla
    paddle_xla.set_matmul_precision("high")

    with paddle_xla.matmul_precision("default"):
        y = paddle.matmul(a, b)   # faster, bf16-level accuracy

Precision tiers (see docs/devlog.md for measured numbers on TPU v5e-1):

    highest  3-pass bf16 emulation, ~1e-7 relative error, ~29 TFLOPS
    high     2-pass,                  ~1e-5,                    ~56 TFLOPS
    default  1-pass (bf16 inputs),    ~1e-3..1e-5,             ~138 TFLOPS

The default is "highest" so results match Paddle's CPU/GPU f32 semantics. Set
PXLA_MATMUL_PRECISION in the environment to change the startup value.

Device naming: the plugin registers as "tpu", matching how every Paddle
accelerator backend names itself (sdaa / npu / mlu / musa / intel_gpu ...).
`set_device()` also accepts "xla" for people coming from torch-xla.
"""

import ctypes
import os

_NAME = "libpaddle-custom-tpu.so"


def _find_library():
    candidates = []
    root = os.environ.get("CUSTOM_DEVICE_ROOT")
    if root:
        candidates.append(os.path.join(root, _NAME))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(os.path.dirname(here), _NAME))
    for path in candidates:
        if os.path.exists(path):
            return path
    raise RuntimeError(
        "cannot locate %s; set CUSTOM_DEVICE_ROOT to the plugin directory" % _NAME
    )


_lib = None


def _library():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(_find_library())
        _lib.pxla_set_matmul_precision.argtypes = [ctypes.c_char_p]
        _lib.pxla_set_matmul_precision.restype = ctypes.c_int
        _lib.pxla_get_matmul_precision.argtypes = []
        _lib.pxla_get_matmul_precision.restype = ctypes.c_char_p
        _lib.pxla_device_memory_stats.argtypes = [
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.POINTER(ctypes.c_longlong),
        ]
        _lib.pxla_device_memory_stats.restype = ctypes.c_int
    return _lib


def set_device(device="xla"):
    """Selects the TPU device; accepts "tpu", "tpu:0" and the alias "xla"."""
    import paddle

    name = str(device)
    if name.split(":", 1)[0] == "xla":
        name = "tpu" + name[3:]
    paddle.set_device(name)
    return paddle.get_device()


def memory_stats():
    """Returns {"bytes_limit": HBM bytes, "bytes_in_use": ...} from PJRT."""
    limit = ctypes.c_longlong(0)
    in_use = ctypes.c_longlong(0)
    if not _library().pxla_device_memory_stats(ctypes.byref(limit),
                                               ctypes.byref(in_use)):
        raise RuntimeError("backend does not report device memory stats")
    return {"bytes_limit": limit.value, "bytes_in_use": in_use.value}


def set_matmul_precision(name):
    """Sets matmul precision: "default", "high" or "highest"."""
    if not _library().pxla_set_matmul_precision(str(name).encode()):
        raise ValueError("unknown precision %r, expected default/high/highest" % name)


def get_matmul_precision():
    """Returns the precision currently in effect, e.g. "highest"."""
    return _library().pxla_get_matmul_precision().decode()


class matmul_precision:
    """Context manager that restores the previous precision on exit."""

    def __init__(self, name):
        self._name = name
        self._previous = None

    def __enter__(self):
        self._previous = get_matmul_precision()
        set_matmul_precision(self._name)
        return self

    def __exit__(self, exc_type, exc, tb):
        set_matmul_precision(self._previous)
        return False
