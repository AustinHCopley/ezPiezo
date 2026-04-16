#!/usr/bin/env python3
"""Record audio from an interface and print the decoded chord.

End-to-end pipeline:  capture → CQT → ChordModel (pitch + bass heads) → decode.

Examples:
    python scripts/list_audio_devices.py                 # find your device
    python scripts/live_chord.py --device 11             # one capture
    python scripts/live_chord.py --device 11 --loop      # keep going
    python scripts/live_chord.py --device 11 --duration 2.0

The chord is reconstructed from pitch classes rather than the quality head,
so chords outside the training vocabulary can still be named correctly when
the pitch head gets the notes right.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from string_theory.capture.base import AudioFrame
from string_theory.capture.sounddevice import SoundDeviceSource
from string_theory.chords import decode_chord_label, decode_chord_label_soft
from string_theory.data.vocab import ROOTS, chord_label
from string_theory.features.cqt import TARGET_SAMPLE_RATE, waveform_to_cqt
from string_theory.models.crnn import ChordModel

DEFAULT_CHECKPOINT = "checkpoints/guitarset_pickup_mix/best.pt"


def _parse_device(spec: str | None) -> int | str | None:
    if spec is None:
        return None
    if spec.isdigit():
        return int(spec)
    return spec


def _load_model(ckpt_path: Path, device: torch.device) -> ChordModel:
    model = ChordModel().to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _predict(
    model: ChordModel,
    waveform: np.ndarray,
    sample_rate: int,
    device: torch.device,
    pitch_threshold: float,
    use_soft: bool,
) -> tuple[str, np.ndarray, int, str, str]:
    frame = AudioFrame(waveform=waveform, sample_rate=sample_rate, source_tag="live")
    cqt = waveform_to_cqt(frame)  # (144, T)
    x = torch.from_numpy(cqt).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,144,T)

    with torch.no_grad():
        out = model(x)

    pitch = torch.sigmoid(out["pitch"])[0].cpu().numpy()
    bass_pc = int(out["bass"][0].argmax().item())
    root_idx = int(out["root"][0].argmax().item())
    qual_idx = int(out["quality"][0].argmax().item())

    if use_soft:
        decoded = decode_chord_label_soft(pitch, bass_pc=bass_pc)
    else:
        decoded = decode_chord_label(pitch, bass_pc=bass_pc, threshold=pitch_threshold)
    head_label = chord_label(root_idx, qual_idx)
    bass_name = ROOTS[bass_pc]
    return decoded, pitch, bass_pc, bass_name, head_label


def _format_pitch(pitch: np.ndarray, threshold: float) -> str:
    active = [ROOTS[i] for i, p in enumerate(pitch) if p >= threshold]
    return " ".join(active) if active else "(none)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None,
                    help="Input device index or name (see scripts/list_audio_devices.py).")
    ap.add_argument("--duration", type=float, default=3.0, help="Capture length in seconds.")
    ap.add_argument("--sample-rate", type=int, default=TARGET_SAMPLE_RATE,
                    help="Capture sample rate (resampled internally if needed).")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                    help="Path to ChordModel weights.")
    ap.add_argument("--pitch-threshold", type=float, default=0.5,
                    help="Only used when --hard-decode is set.")
    ap.add_argument("--hard-decode", action="store_true",
                    help="Use the threshold-based decoder instead of the default soft decoder.")
    ap.add_argument("--loop", action="store_true", help="Keep recording until Ctrl-C.")
    ap.add_argument("--device-cpu", action="store_true", help="Force CPU inference.")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        return 2

    torch_device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.device_cpu else "cpu"
    )
    model = _load_model(ckpt, torch_device)
    print(f"loaded {ckpt} on {torch_device}")

    source = SoundDeviceSource(
        sample_rate=args.sample_rate,
        device=_parse_device(args.device),
        channels=1,
    )
    print(f"recording from device={args.device!r} @ {args.sample_rate} Hz, "
          f"{args.duration:.1f}s windows. Ctrl-C to stop.")

    try:
        while True:
            t0 = time.time()
            frame = source.record(args.duration)
            elapsed = time.time() - t0
            decoded, pitch, _, bass_name, head = _predict(
                model, frame.waveform, frame.sample_rate,
                torch_device, args.pitch_threshold,
                use_soft=not args.hard_decode,
            )
            notes = _format_pitch(pitch, args.pitch_threshold)
            print(
                f"[{elapsed:4.1f}s]  decoded: {decoded:<10}  "
                f"bass={bass_name:<2}  notes=[{notes}]  (head: {head})"
            )
            if not args.loop:
                break
    except KeyboardInterrupt:
        print("\nstopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
