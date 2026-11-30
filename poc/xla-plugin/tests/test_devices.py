"""Reports the device count and guards the multi-device checks.

Single-chip VMs (Colab free tier) must stay green: every multi-device check is
skipped, not failed. Run with CUSTOM_DEVICE_ROOT pointing at the plugin.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from device_utils import num_devices, require_devices  # noqa: E402


def main():
    found = num_devices()
    print(f"tpu devices: {found}")

    if not require_devices(2, "multi-device collectives"):
        print("RESULT: PASS (single device, multi-device checks skipped)")
        return 0

    # Execution across several devices is not implemented yet: the runtime
    # currently picks devices()[0] and there is no sharding layer. This branch
    # documents the intended entry point for that work.
    print("multi-device detected; sharded execution is not implemented yet")
    print("RESULT: PASS (device count only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
