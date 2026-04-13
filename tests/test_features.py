import librosa
import numpy as np
import pytest

from string_theory.capture.base import AudioFrame
from string_theory.features.cqt import (
    CQT_BINS_PER_OCTAVE,
    CQT_FMIN,
    CQT_N_BINS,
    TARGET_SAMPLE_RATE,
    to_canonical,
    waveform_to_chroma,
    waveform_to_cqt,
)


class TestToCanonical:
    def test_output_dtype(self, sine_frame):
        w = to_canonical(sine_frame)
        assert w.dtype == np.float32

    def test_peak_normalized(self, sine_frame):
        w = to_canonical(sine_frame)
        assert abs(np.abs(w).max() - 1.0) < 1e-5

    def test_zero_centered(self, sine_frame):
        w = to_canonical(sine_frame)
        assert abs(w.mean()) < 1e-3

    def test_resamples_to_target(self):
        sr = 8000
        waveform = np.sin(np.linspace(0, 2 * np.pi * 440, sr, dtype=np.float32))
        frame = AudioFrame(waveform=waveform, sample_rate=sr, source_tag="test")
        w = to_canonical(frame, target_sr=TARGET_SAMPLE_RATE)
        expected_len = int(len(waveform) * TARGET_SAMPLE_RATE / sr)
        assert abs(len(w) - expected_len) <= 2

    def test_no_resample_when_matching(self, sine_frame):
        w = to_canonical(sine_frame, target_sr=sine_frame.sample_rate)
        assert len(w) == len(sine_frame.waveform)

    def test_silent_input_no_crash(self):
        frame = AudioFrame(
            waveform=np.zeros(1000, dtype=np.float32),
            sample_rate=22050,
            source_tag="silence",
        )
        w = to_canonical(frame)
        assert np.all(w == 0)


class TestWaveformToCQT:
    def test_output_shape(self, sine_frame):
        cqt = waveform_to_cqt(sine_frame)
        assert cqt.shape[0] == CQT_N_BINS
        assert cqt.shape[1] > 0

    def test_output_dtype(self, sine_frame):
        cqt = waveform_to_cqt(sine_frame)
        assert cqt.dtype == np.float32

    def test_z_normalized(self, sine_frame):
        cqt = waveform_to_cqt(sine_frame)
        assert abs(cqt.mean()) < 0.01
        assert abs(cqt.std() - 1.0) < 0.01

    def test_440hz_energy_at_a4(self, sine_frame):
        """A 440 Hz sine should have peak energy near the A4 CQT bin."""
        cqt = waveform_to_cqt(sine_frame)
        a4_hz = 440.0
        expected_bin = int(
            round(CQT_BINS_PER_OCTAVE * np.log2(a4_hz / CQT_FMIN))
        )
        mean_energy = cqt.mean(axis=1)
        peak_bin = int(np.argmax(mean_energy))
        assert abs(peak_bin - expected_bin) <= 2, (
            f"Expected peak near bin {expected_bin}, got {peak_bin}"
        )

    def test_legacy_npz_produces_valid_cqt(self, sample_npz_path):
        from string_theory.capture.file import FileSource

        frame = FileSource(sample_npz_path).record()
        cqt = waveform_to_cqt(frame)
        assert cqt.shape[0] == CQT_N_BINS
        assert not np.any(np.isnan(cqt))
        assert not np.any(np.isinf(cqt))


class TestWaveformToChroma:
    def test_output_shape(self, sine_frame):
        chroma = waveform_to_chroma(sine_frame)
        assert chroma.shape[0] == 12
        assert chroma.shape[1] > 0

    def test_output_dtype(self, sine_frame):
        chroma = waveform_to_chroma(sine_frame)
        assert chroma.dtype == np.float32

    def test_440hz_peak_at_a(self, sine_frame):
        """440 Hz = A4, so chroma bin index 9 (A) should dominate."""
        chroma = waveform_to_chroma(sine_frame)
        mean_chroma = chroma.mean(axis=1)
        peak_class = int(np.argmax(mean_chroma))
        assert peak_class == 9, f"Expected A (9), got {peak_class}"
