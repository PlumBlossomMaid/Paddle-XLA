"""Verify that Paddle loads the minimal tpu plugin.

Usage:
    PADDLE_INC=... bash build.sh
    CUSTOM_DEVICE_ROOT=$(pwd) python load_check.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("CUSTOM_DEVICE_ROOT", HERE)

import paddle  # noqa: E402
from paddle.base import core  # noqa: E402

types = core.get_all_custom_device_type()
print("paddle version:", paddle.__version__)
print("custom device types:", types)
if "tpu" in types:
    print("custom device count:", core.get_custom_device_count("tpu"))
    print("OK: tpu plugin loaded")
else:
    print("FAIL: tpu not loaded")
    sys.exit(1)
