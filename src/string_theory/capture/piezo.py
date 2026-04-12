from __future__ import annotations

import time

import numpy as np

from .base import AudioFrame, ChordSource


class PiezoSPISource(ChordSource):
    """Capture piezo vibration data via an MCP3008/3002-style ADC over SPI.

    Keeps the SPI handle open for the session lifetime and records as fast as
    Python + SPI allows, reporting the *actual* achieved sample rate so that
    the feature pipeline can resample to a canonical rate.
    """

    source_tag = "piezo"

    def __init__(
        self,
        channel: int = 0,
        bus: int = 0,
        device: int = 0,
        vref: float = 3.3,
        max_speed_hz: int = 1_000_000,
    ):
        try:
            import spidev  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "spidev is required for PiezoSPISource. "
                "Install with: pip install 'string-theory[rpi]'"
            ) from exc

        self.channel = channel
        self.vref = vref
        self._config = [0b01101000, 0] if channel == 0 else [0b01111000, 0]
        self._spi = spidev.SpiDev()
        self._spi.open(bus, device)
        self._spi.max_speed_hz = max_speed_hz

    def _read_sample(self) -> int:
        byt = self._spi.xfer2(self._config)
        return (byt[0] << 8) | byt[1]

    def record(self, duration_s: float) -> AudioFrame:
        samples: list[int] = []
        start = time.perf_counter()
        deadline = start + duration_s
        while time.perf_counter() < deadline:
            samples.append(self._read_sample())
        elapsed = time.perf_counter() - start

        waveform = np.asarray(samples, dtype=np.float32) * (self.vref / 1023.0)
        sample_rate = int(round(len(waveform) / elapsed))

        return AudioFrame(
            waveform=waveform,
            sample_rate=sample_rate,
            source_tag=self.source_tag,
        )

    def close(self) -> None:
        self._spi.close()
