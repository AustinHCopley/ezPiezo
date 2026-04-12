from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .base import AudioFrame, ChordSource


class FileSource(ChordSource):
    """Load waveforms from audio files (.wav, .flac, .ogg, etc.) or legacy .npz captures."""

    def __init__(self, path: str | Path, source_tag: str | None = None):
        self.path = Path(path)
        self.source_tag = source_tag or ("piezo_legacy" if self.path.suffix == ".npz" else "file")

    def record(self, duration_s: float | None = None) -> AudioFrame:
        if self.path.suffix == ".npz":
            return self._load_npz(duration_s)
        return self._load_audio(duration_s)

    def _load_audio(self, duration_s: float | None) -> AudioFrame:
        frames = int(duration_s * sf.info(str(self.path)).samplerate) if duration_s else -1
        waveform, sample_rate = sf.read(str(self.path), frames=frames, dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=-1)
        return AudioFrame(waveform=waveform, sample_rate=sample_rate, source_tag=self.source_tag)

    def _load_npz(self, duration_s: float | None) -> AudioFrame:
        data = np.load(self.path)
        time_arr = data["arr_0"]
        voltage = data["arr_1"]

        if len(time_arr) > 1 and time_arr[-1] > time_arr[0]:
            sample_rate = int(round(len(time_arr) / (time_arr[-1] - time_arr[0])))
        else:
            # legacy fallback: 3-second recordings with unknown rate
            sample_rate = int(len(voltage) / 3.0)

        waveform = voltage.astype(np.float32)
        if duration_s is not None:
            n = int(duration_s * sample_rate)
            waveform = waveform[:n]

        return AudioFrame(waveform=waveform, sample_rate=sample_rate, source_tag=self.source_tag)
