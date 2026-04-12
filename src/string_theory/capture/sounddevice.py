from __future__ import annotations

import numpy as np
import sounddevice as sd

from .base import AudioFrame, ChordSource


class SoundDeviceSource(ChordSource):
    """Capture audio from any system input device (built-in mic, line-in, USB interface)."""

    def __init__(
        self,
        sample_rate: int = 22050,
        device: int | str | None = None,
        channels: int = 1,
        source_tag: str = "sounddevice",
    ):
        self.sample_rate = sample_rate
        self.device = device
        self.channels = channels
        self.source_tag = source_tag

    def record(self, duration_s: float) -> AudioFrame:
        n_samples = int(duration_s * self.sample_rate)
        waveform = sd.rec(
            n_samples,
            samplerate=self.sample_rate,
            channels=self.channels,
            device=self.device,
            dtype="float32",
            blocking=True,
        )
        waveform = waveform.squeeze()
        return AudioFrame(
            waveform=waveform,
            sample_rate=self.sample_rate,
            source_tag=self.source_tag,
        )

    @staticmethod
    def list_devices() -> sd.DeviceList:
        return sd.query_devices()
