#!/usr/bin/env python3
"""List audio input devices so you can identify your USB interface.

Usage:
    python scripts/list_audio_devices.py

Output columns: idx | name | inputs | default_sr | host_api
The row marked with '*' is the current default input.
"""

from __future__ import annotations

import sys

import sounddevice as sd


def main() -> int:
    devices = sd.query_devices()
    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = None

    host_apis = {i: h["name"] for i, h in enumerate(sd.query_hostapis())}

    print(f"{'':2} {'idx':>3}  {'name':<40} {'in':>3} {'def_sr':>7}  host_api")
    print("-" * 80)
    for idx, d in enumerate(devices):
        if d["max_input_channels"] <= 0:
            continue
        mark = "*" if idx == default_in else " "
        print(
            f"{mark:2} {idx:>3}  {d['name'][:40]:<40} "
            f"{d['max_input_channels']:>3} {int(d['default_samplerate']):>7}  "
            f"{host_apis.get(d['hostapi'], '?')}"
        )
    print()
    print("Tip: pass --device <idx> or --device '<name>' to record scripts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
