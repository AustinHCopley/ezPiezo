from pathlib import Path

import numpy as np
import pytest

from string_theory.capture.base import AudioFrame

DATA_RAW = Path("data/raw")


@pytest.fixture
def sample_npz_path():
    p = DATA_RAW / "AM50.npz"
    if not p.exists():
        pytest.skip("legacy npz data not present")
    return p


@pytest.fixture
def sine_frame():
    """A 2-second 440 Hz sine wave at 22050 Hz — known pitch for verifiable CQT output."""
    sr = 22050
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    waveform = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return AudioFrame(waveform=waveform, sample_rate=sr, source_tag="test_sine")


@pytest.fixture
def short_frame():
    """A very short frame to test padding behaviour."""
    sr = 22050
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False, dtype=np.float32)
    waveform = np.sin(2 * np.pi * 330 * t).astype(np.float32)
    return AudioFrame(waveform=waveform, sample_rate=sr, source_tag="test_short")


@pytest.fixture
def legacy_samples():
    """Build sample list from data/raw if available."""
    from string_theory.data.dataset import build_samples_from_dir

    if not DATA_RAW.exists():
        pytest.skip("legacy data not present")
    samples = build_samples_from_dir(DATA_RAW)
    if not samples:
        pytest.skip("no npz files found in data/raw")
    return samples
