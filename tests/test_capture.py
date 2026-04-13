import numpy as np
import pytest

from string_theory.capture.base import AudioFrame, ChordSource
from string_theory.capture.file import FileSource


class TestAudioFrame:
    def test_fields(self, sine_frame):
        assert isinstance(sine_frame.waveform, np.ndarray)
        assert isinstance(sine_frame.sample_rate, int)
        assert isinstance(sine_frame.source_tag, str)

    def test_waveform_dtype(self, sine_frame):
        assert sine_frame.waveform.dtype == np.float32

    def test_waveform_1d(self, sine_frame):
        assert sine_frame.waveform.ndim == 1


class TestFileSourceNpz:
    def test_loads_legacy_npz(self, sample_npz_path):
        src = FileSource(sample_npz_path)
        frame = src.record()
        assert isinstance(frame, AudioFrame)
        assert frame.waveform.ndim == 1
        assert frame.waveform.dtype == np.float32
        assert frame.sample_rate > 0
        assert len(frame.waveform) > 0

    def test_source_tag_legacy(self, sample_npz_path):
        src = FileSource(sample_npz_path)
        frame = src.record()
        assert frame.source_tag == "piezo_legacy"

    def test_custom_source_tag(self, sample_npz_path):
        src = FileSource(sample_npz_path, source_tag="custom")
        frame = src.record()
        assert frame.source_tag == "custom"

    def test_duration_truncates(self, sample_npz_path):
        src = FileSource(sample_npz_path)
        full = src.record()
        short = src.record(duration_s=1.0)
        assert len(short.waveform) < len(full.waveform)
        expected_n = int(1.0 * short.sample_rate)
        assert len(short.waveform) == expected_n

    def test_inferred_sample_rate_reasonable(self, sample_npz_path):
        src = FileSource(sample_npz_path)
        frame = src.record()
        assert 1000 < frame.sample_rate < 50000


class TestChordSourceABC:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            ChordSource()

    def test_context_manager(self, sample_npz_path):
        with FileSource(sample_npz_path) as src:
            frame = src.record()
            assert len(frame.waveform) > 0
