"""Reports the device count and guards the multi-device checks.

Single-chip VMs (Colab free tier) must stay green: every multi-device check is
skipped, not failed. Run with CUSTOM_DEVICE_ROOT pointing at the plugin.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from device_utils import num_devices  # noqa: E402


def test_device_count():
    found = num_devices()
    print(f"tpu devices: {found}")
    if found < 1:
        # CI has no TPU: report the count and skip, like the other suites.
        pytest.skip("no TPU device visible")


def test_multi_device_collectives_entry_point():
    found = num_devices()
    if found < 2:
        pytest.skip("single-device VM: multi-device collectives")
    # Execution across several devices is not implemented yet: the runtime
    # picks devices()[0] and there is no sharding layer. This test documents
    # the intended entry point for that work.
    pytest.skip("sharded execution is not implemented yet")
