import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from string_theory.data.dataset import (
    BINS_PER_SEMITONE,
    GuitarSetDataset,
    guitarset_train_val_split,
    pitch_shift_cqt,
)
from string_theory.data.guitarset import (
    ChordEvent,
    GuitarSetClip,
    NoteEvent,
    chord_at,
    discover_clips,
    parse_jams,
    pitch_classes_in_window,
)
from string_theory.data.vocab import NO_CHORD, QUALITIES, ROOTS


def _minimal_jams(
    duration: float = 4.0,
    chords: list[tuple[float, float, str]] | None = None,
    notes_by_string: dict[int, list[tuple[float, float, float]]] | None = None,
) -> dict:
    """Build a minimal JAMS-shaped dict for testing.

    chords: list of (time, duration, harte_symbol)
    notes_by_string: {string_idx: [(time, duration, midi), ...]}
    """
    chords = chords or []
    notes_by_string = notes_by_string or {}
    jams = {
        "file_metadata": {"duration": duration},
        "annotations": [
            {
                "namespace": "chord",
                "data": [
                    {"time": t, "duration": d, "value": v, "confidence": 1.0}
                    for t, d, v in chords
                ],
            }
        ],
    }
    for s_idx, events in notes_by_string.items():
        jams["annotations"].append(
            {
                "namespace": "note_midi",
                "sandbox": {"string_index": s_idx},
                "data": [
                    {"time": t, "duration": d, "value": midi, "confidence": 1.0}
                    for t, d, midi in events
                ],
            }
        )
    return jams


class TestParseJams:
    def test_parses_chords(self, tmp_path):
        path = tmp_path / "x.jams"
        path.write_text(json.dumps(_minimal_jams(
            chords=[(0.0, 2.0, "A:maj"), (2.0, 2.0, "D:min7")],
        )))
        chords, notes, dur = parse_jams(path)
        assert dur == 4.0
        assert len(chords) == 2
        assert ROOTS[chords[0].root] == "A" and QUALITIES[chords[0].quality] == "maj"
        assert ROOTS[chords[1].root] == "D" and QUALITIES[chords[1].quality] == "min7"
        assert notes == []

    def test_parses_notes_across_strings(self, tmp_path):
        path = tmp_path / "x.jams"
        path.write_text(json.dumps(_minimal_jams(
            notes_by_string={
                0: [(0.0, 1.0, 40.0)],
                5: [(0.0, 1.0, 64.0)],
            },
        )))
        _, notes, _ = parse_jams(path)
        assert len(notes) == 2
        string_idxs = {n.string_idx for n in notes}
        assert string_idxs == {0, 5}

    def test_handles_no_chord_symbol(self, tmp_path):
        path = tmp_path / "x.jams"
        path.write_text(json.dumps(_minimal_jams(chords=[(0.0, 1.0, "N")])))
        chords, _, _ = parse_jams(path)
        assert chords[0].root == NO_CHORD
        assert chords[0].quality == NO_CHORD


class TestChordAt:
    def test_finds_covering_chord(self):
        chords = [
            ChordEvent(0.0, 2.0, 9, 0),
            ChordEvent(2.0, 2.0, 0, 1),
        ]
        assert chord_at(chords, 0.0) == (9, 0)
        assert chord_at(chords, 1.99) == (9, 0)
        assert chord_at(chords, 2.0) == (0, 1)
        assert chord_at(chords, 3.9) == (0, 1)

    def test_outside_returns_no_chord(self):
        chords = [ChordEvent(1.0, 1.0, 9, 0)]
        assert chord_at(chords, 0.5) == (NO_CHORD, NO_CHORD)
        assert chord_at(chords, 2.5) == (NO_CHORD, NO_CHORD)


class TestPitchClassesInWindow:
    def test_amaj_triad(self):
        # A=69, C#=61, E=64 → pitch classes 9, 1, 4
        notes = [
            NoteEvent(0.0, 1.0, 69, 0),
            NoteEvent(0.0, 1.0, 61, 1),
            NoteEvent(0.0, 1.0, 64, 2),
        ]
        pcs, bass = pitch_classes_in_window(notes, 0.0, 1.0)
        expected = np.zeros(12, dtype=np.float32)
        expected[[1, 4, 9]] = 1.0
        np.testing.assert_array_equal(pcs, expected)
        assert bass == 1  # C# is lowest

    def test_partial_overlap_counts(self):
        notes = [NoteEvent(0.5, 1.0, 60, 0)]
        pcs, bass = pitch_classes_in_window(notes, 0.0, 1.0)
        assert pcs[0] == 1.0
        assert bass == 0

    def test_non_overlapping_excluded(self):
        notes = [NoteEvent(2.0, 1.0, 60, 0)]
        pcs, bass = pitch_classes_in_window(notes, 0.0, 1.0)
        assert pcs.sum() == 0
        assert bass == -1

    def test_bass_is_lowest_midi_pc(self):
        notes = [
            NoteEvent(0.0, 1.0, 72, 0),  # C5
            NoteEvent(0.0, 1.0, 40, 1),  # E2 — lowest
            NoteEvent(0.0, 1.0, 55, 2),  # G3
        ]
        _, bass = pitch_classes_in_window(notes, 0.0, 1.0)
        assert bass == 4  # E


class TestDiscoverClips:
    def test_raises_on_missing_layout(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            discover_clips(tmp_path)

    def test_finds_paired_clip(self, tmp_path):
        (tmp_path / "annotation").mkdir()
        (tmp_path / "audio_mono-mic").mkdir()

        jams_path = tmp_path / "annotation" / "clip1.jams"
        jams_path.write_text(json.dumps(_minimal_jams(
            chords=[(0.0, 1.0, "A:maj")],
        )))
        (tmp_path / "audio_mono-mic" / "clip1_mic.wav").write_bytes(b"")

        clips = discover_clips(tmp_path, variant="mic")
        assert len(clips) == 1
        assert clips[0].clip_id == "clip1"
        assert len(clips[0].chords) == 1

    def test_skips_clip_without_audio(self, tmp_path):
        (tmp_path / "annotation").mkdir()
        (tmp_path / "audio_mono-mic").mkdir()
        (tmp_path / "annotation" / "orphan.jams").write_text(
            json.dumps(_minimal_jams())
        )
        clips = discover_clips(tmp_path, variant="mic")
        assert clips == []

    def test_unknown_variant_raises(self, tmp_path):
        with pytest.raises(ValueError):
            discover_clips(tmp_path, variant="bogus")


@pytest.fixture
def synthetic_clip(tmp_path):
    """Build a GuitarSetClip with a real wav file on disk for dataset tests."""
    sr = 22050
    duration = 6.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    wav = 0.3 * np.sin(2 * np.pi * 440 * t)  # A4 sine
    audio_path = tmp_path / "synth.wav"
    sf.write(audio_path, wav, sr)

    chords = [
        ChordEvent(time=0.0, duration=3.0, root=9, quality=0),  # A:maj
        ChordEvent(time=3.0, duration=3.0, root=2, quality=1),  # D:min
    ]
    notes = [
        NoteEvent(time=0.0, duration=3.0, midi=69, string_idx=0),   # A
        NoteEvent(time=0.0, duration=3.0, midi=73, string_idx=1),   # C#
        NoteEvent(time=0.0, duration=3.0, midi=76, string_idx=2),   # E
        NoteEvent(time=3.0, duration=3.0, midi=62, string_idx=0),   # D
        NoteEvent(time=3.0, duration=3.0, midi=65, string_idx=1),   # F
        NoteEvent(time=3.0, duration=3.0, midi=69, string_idx=2),   # A
    ]
    return GuitarSetClip(
        clip_id="synth", audio_path=audio_path, duration=duration,
        chords=chords, notes=notes,
    )


class TestGuitarSetDataset:
    def test_produces_items(self, synthetic_clip, tmp_path):
        ds = GuitarSetDataset(
            [synthetic_clip], cache_dir=tmp_path / "cache",
            window_frames=64, hop_frames=32,
        )
        assert len(ds) > 0
        cqt, pitch_mh, bass_pc, root, quality = ds[0]
        assert cqt.shape == (1, 144, 64)
        assert pitch_mh.shape == (12,)
        assert pitch_mh.dtype.is_floating_point
        assert isinstance(bass_pc, int)
        assert isinstance(root, int)
        assert isinstance(quality, int)

    def test_first_window_matches_amaj(self, synthetic_clip, tmp_path):
        ds = GuitarSetDataset(
            [synthetic_clip], cache_dir=tmp_path / "cache",
            window_frames=64, hop_frames=64,
        )
        _, pitch_mh, bass_pc, root, quality = ds[0]
        assert ROOTS[root] == "A" and QUALITIES[quality] == "maj"
        # A=9, C#=1, E=4 from the fixture
        assert pitch_mh[9] == 1.0
        assert pitch_mh[1] == 1.0
        assert pitch_mh[4] == 1.0
        assert bass_pc == 9  # A is lowest MIDI in A:maj region

    def test_second_section_matches_dmin(self, synthetic_clip, tmp_path):
        ds = GuitarSetDataset(
            [synthetic_clip], cache_dir=tmp_path / "cache",
            window_frames=64, hop_frames=64,
        )
        # find a window whose center lands in [3, 6)
        for i in range(len(ds)):
            clip_idx, start = ds.index[i]
            t_center = (start + 32) / (22050 / 512)
            if t_center >= 3.0:
                _, _, _, root, quality = ds[i]
                assert ROOTS[root] == "D" and QUALITIES[quality] == "min"
                return
        pytest.fail("no window fell in D:min section")

    def test_caching(self, synthetic_clip, tmp_path):
        cache = tmp_path / "cache"
        ds1 = GuitarSetDataset([synthetic_clip], cache_dir=cache, window_frames=64)
        _ = ds1[0]
        assert any(cache.glob("*.npy"))

        ds2 = GuitarSetDataset([synthetic_clip], cache_dir=cache, window_frames=64)
        c1, p1, b1, r1, q1 = ds1[0]
        c2, p2, b2, r2, q2 = ds2[0]
        assert np.array_equal(c1.numpy(), c2.numpy())

    def test_exclude_no_chord(self, synthetic_clip, tmp_path):
        gapped = GuitarSetClip(
            clip_id=synthetic_clip.clip_id,
            audio_path=synthetic_clip.audio_path,
            duration=synthetic_clip.duration,
            chords=[ChordEvent(0.0, 2.0, 9, 0)],  # only first 2s labeled
            notes=synthetic_clip.notes,
        )
        full = GuitarSetDataset(
            [gapped], cache_dir=tmp_path / "c1", window_frames=64, hop_frames=32,
            include_no_chord=True,
        )
        filtered = GuitarSetDataset(
            [gapped], cache_dir=tmp_path / "c2", window_frames=64, hop_frames=32,
            include_no_chord=False,
        )
        assert len(filtered) < len(full)


class TestPitchShiftHelper:
    def test_zero_shift_is_identity(self):
        cqt = np.random.randn(144, 64).astype(np.float32)
        np.testing.assert_array_equal(pitch_shift_cqt(cqt, 0), cqt)

    def test_positive_shift_moves_energy_up(self):
        cqt = np.zeros((144, 10), dtype=np.float32)
        cqt[10, :] = 1.0
        shifted = pitch_shift_cqt(cqt, 3)
        assert shifted[10 + 3 * BINS_PER_SEMITONE, 0] == 1.0
        assert shifted[10, 0] == 0.0

    def test_negative_shift_moves_energy_down(self):
        cqt = np.zeros((144, 10), dtype=np.float32)
        cqt[50, :] = 1.0
        shifted = pitch_shift_cqt(cqt, -2)
        assert shifted[50 - 2 * BINS_PER_SEMITONE, 0] == 1.0


class TestPitchShiftAugmentation:
    def test_shift_transposes_pitch_and_root(self, synthetic_clip, tmp_path):
        # Force a fixed +5 semitone shift: A:maj (root=9) becomes D:maj (root=2).
        ds = GuitarSetDataset(
            [synthetic_clip], cache_dir=tmp_path / "c", window_frames=64, hop_frames=64,
            augment=True, pitch_shift_range=(5, 5), seed=0,
        )
        _, pitch_mh, bass_pc, root, quality = ds[0]
        assert ROOTS[root] == "D"
        assert QUALITIES[quality] == "maj"  # quality unchanged
        # A=9,C#=1,E=4 → +5 → D=2, F#=6, A=9
        assert pitch_mh[2] == 1.0
        assert pitch_mh[6] == 1.0
        assert pitch_mh[9] == 1.0
        assert bass_pc == (9 + 5) % 12  # D

    def test_negative_shift(self, synthetic_clip, tmp_path):
        ds = GuitarSetDataset(
            [synthetic_clip], cache_dir=tmp_path / "c", window_frames=64, hop_frames=64,
            augment=True, pitch_shift_range=(-3, -3), seed=0,
        )
        _, _, bass_pc, root, _ = ds[0]
        assert root == (9 - 3) % 12  # A - 3 = Gb
        assert bass_pc == (9 - 3) % 12

    def test_no_chord_sentinel_preserved(self, synthetic_clip, tmp_path):
        gapped = GuitarSetClip(
            clip_id=synthetic_clip.clip_id,
            audio_path=synthetic_clip.audio_path,
            duration=synthetic_clip.duration,
            chords=[],  # no chord annotations anywhere
            notes=[],
        )
        ds = GuitarSetDataset(
            [gapped], cache_dir=tmp_path / "c", window_frames=64, hop_frames=64,
            augment=True, pitch_shift_range=(4, 4), seed=0, include_no_chord=True,
        )
        _, _, bass_pc, root, quality = ds[0]
        # No notes in window → bass_pc stays -1; no chord → root/quality stay -1.
        assert bass_pc == -1
        assert root == -1
        assert quality == -1

    def test_augment_off_yields_unshifted(self, synthetic_clip, tmp_path):
        ds = GuitarSetDataset(
            [synthetic_clip], cache_dir=tmp_path / "c", window_frames=64, hop_frames=64,
            augment=False, pitch_shift_range=(5, 5), seed=0,
        )
        _, _, _, root, _ = ds[0]
        assert ROOTS[root] == "A"  # unshifted


class TestGuitarSetSplit:
    def test_split_disjoint(self, synthetic_clip):
        clips = [synthetic_clip] * 10
        # fake distinct clip_ids to check disjointness works on reference level
        clips = [
            GuitarSetClip(f"c{i}", synthetic_clip.audio_path, 6.0, [], [])
            for i in range(10)
        ]
        train, val = guitarset_train_val_split(clips, val_fraction=0.3, seed=0)
        train_ids = {c.clip_id for c in train}
        val_ids = {c.clip_id for c in val}
        assert train_ids.isdisjoint(val_ids)
        assert len(train) + len(val) == 10
