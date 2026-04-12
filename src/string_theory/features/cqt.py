from __future__ import annotations

import librosa
import numpy as np

from ..capture.base import AudioFrame

TARGET_SAMPLE_RATE = 22050
CQT_HOP_LENGTH = 512
CQT_N_BINS = 144  # 24 bins/octave * 6 octaves
CQT_BINS_PER_OCTAVE = 24
CQT_FMIN = float(librosa.note_to_hz("C2"))  # ~65 Hz, covers guitar low E with margin


def to_canonical(
    frame: AudioFrame,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample, center, and peak-normalize a waveform from any source."""
    waveform = frame.waveform.astype(np.float32)

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=0)

    waveform = waveform - waveform.mean()
    peak = np.abs(waveform).max()
    if peak > 0:
        waveform = waveform / peak

    if frame.sample_rate != target_sr:
        waveform = librosa.resample(
            waveform,
            orig_sr=frame.sample_rate,
            target_sr=target_sr,
        )

    return waveform


def waveform_to_cqt(
    frame: AudioFrame,
    target_sr: int = TARGET_SAMPLE_RATE,
    hop_length: int = CQT_HOP_LENGTH,
    n_bins: int = CQT_N_BINS,
    bins_per_octave: int = CQT_BINS_PER_OCTAVE,
    fmin: float = CQT_FMIN,
) -> np.ndarray:
    """Any source -> log-magnitude CQT, z-score normalized. Shape: (n_bins, n_frames)."""
    waveform = to_canonical(frame, target_sr=target_sr)

    cqt_complex = librosa.cqt(
        waveform,
        sr=target_sr,
        hop_length=hop_length,
        fmin=fmin,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
    )

    log_mag = librosa.amplitude_to_db(np.abs(cqt_complex), ref=np.max)

    mean = log_mag.mean()
    std = log_mag.std() + 1e-6
    return ((log_mag - mean) / std).astype(np.float32)


def waveform_to_chroma(
    frame: AudioFrame,
    target_sr: int = TARGET_SAMPLE_RATE,
    hop_length: int = CQT_HOP_LENGTH,
    n_chroma: int = 12,
) -> np.ndarray:
    """Any source -> CQT-based chromagram. Shape: (n_chroma, n_frames)."""
    waveform = to_canonical(frame, target_sr=target_sr)

    return librosa.feature.chroma_cqt(
        y=waveform,
        sr=target_sr,
        hop_length=hop_length,
        n_chroma=n_chroma,
    ).astype(np.float32)
