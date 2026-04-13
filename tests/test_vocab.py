import pytest

from string_theory.data.vocab import (
    NO_CHORD,
    N_QUALITIES,
    N_ROOTS,
    QUALITIES,
    ROOTS,
    ROOT_TO_IDX,
    chord_label,
    midi_to_pitch_class,
    parse_harte_chord,
    parse_legacy_filename,
    quality_name,
    root_name,
)


class TestRoots:
    def test_twelve_roots(self):
        assert N_ROOTS == 12

    def test_root_idx_roundtrip(self):
        for i, r in enumerate(ROOTS):
            assert ROOT_TO_IDX[r] == i
            assert root_name(i) == r


class TestQualities:
    def test_quality_count(self):
        assert N_QUALITIES == len(QUALITIES)

    def test_quality_idx_roundtrip(self):
        for i, q in enumerate(QUALITIES):
            assert quality_name(i) == q


class TestParseLegacy:
    @pytest.mark.parametrize(
        "filename, expected_root, expected_quality",
        [
            ("AM50", "A", "maj"),
            ("AM5", "A", "maj"),
            ("Am52", "A", "min"),
            ("AM73", "A", "maj7"),
            ("Am7", "A", "min7"),
            ("CM50", "C", "maj"),
            ("Cm50", "C", "min"),
            ("GM56", "G", "maj"),
            ("Gm56", "G", "min"),
        ],
    )
    def test_natural_roots(self, filename, expected_root, expected_quality):
        root_idx, quality_idx = parse_legacy_filename(filename)
        assert ROOTS[root_idx] == expected_root
        assert QUALITIES[quality_idx] == expected_quality

    @pytest.mark.parametrize(
        "filename, expected_root, expected_quality",
        [
            ("aM50", "Ab", "maj"),
            ("am51", "Ab", "min"),
            ("bM52", "Bb", "maj"),
            ("bm50", "Bb", "min"),
            ("dM51", "Db", "maj"),
            ("dm52", "Db", "min"),
            ("eM50", "Eb", "maj"),
            ("em51", "Eb", "min"),
            ("gM52", "Gb", "maj"),
            ("gm50", "Gb", "min"),
        ],
    )
    def test_flat_roots(self, filename, expected_root, expected_quality):
        root_idx, quality_idx = parse_legacy_filename(filename)
        assert ROOTS[root_idx] == expected_root
        assert QUALITIES[quality_idx] == expected_quality

    def test_invalid_root_raises(self):
        with pytest.raises(KeyError):
            parse_legacy_filename("XM50")

    def test_invalid_quality_raises(self):
        with pytest.raises(KeyError):
            parse_legacy_filename("AX50")


class TestChordLabel:
    def test_format(self):
        assert chord_label(0, 0) == "C maj"
        assert chord_label(9, 3) == "A min7"
        assert chord_label(6, 1) == "Gb min"

    def test_all_combos_produce_string(self):
        for r in range(N_ROOTS):
            for q in range(N_QUALITIES):
                label = chord_label(r, q)
                assert isinstance(label, str)
                assert len(label) > 0


class TestParseHarte:
    @pytest.mark.parametrize(
        "symbol, expected_root, expected_quality",
        [
            ("A:maj", "A", "maj"),
            ("C:min", "C", "min"),
            ("G:7", "G", "dom7"),
            ("D:min7", "D", "min7"),
            ("F:maj7", "F", "maj7"),
            ("B:dim", "B", "dim"),
            ("E:aug", "E", "aug"),
            ("D:sus4", "D", "sus4"),
            ("A:sus2", "A", "sus2"),
        ],
    )
    def test_basic_shorthands(self, symbol, expected_root, expected_quality):
        r, q = parse_harte_chord(symbol)
        assert ROOTS[r] == expected_root
        assert QUALITIES[q] == expected_quality

    @pytest.mark.parametrize(
        "symbol, expected_root",
        [
            ("C#:maj", "Db"),
            ("D#:min", "Eb"),
            ("F#:7", "Gb"),
            ("G#:maj7", "Ab"),
            ("A#:min7", "Bb"),
        ],
    )
    def test_sharps_map_to_flats(self, symbol, expected_root):
        r, _ = parse_harte_chord(symbol)
        assert ROOTS[r] == expected_root

    def test_bare_root_is_major(self):
        r, q = parse_harte_chord("A")
        assert ROOTS[r] == "A" and QUALITIES[q] == "maj"

    def test_no_chord(self):
        assert parse_harte_chord("N") == (NO_CHORD, NO_CHORD)
        assert parse_harte_chord("X") == (NO_CHORD, NO_CHORD)
        assert parse_harte_chord("") == (NO_CHORD, NO_CHORD)

    def test_strips_slash_bass(self):
        r, q = parse_harte_chord("G:7/3")
        assert ROOTS[r] == "G" and QUALITIES[q] == "dom7"

    def test_strips_added_tones(self):
        r, q = parse_harte_chord("C:maj(9)")
        assert ROOTS[r] == "C" and QUALITIES[q] == "maj"

    def test_unknown_shorthand_is_no_chord(self):
        assert parse_harte_chord("C:bogus") == (NO_CHORD, NO_CHORD)


class TestMidiToPitchClass:
    @pytest.mark.parametrize(
        "midi, pc_name",
        [(60, "C"), (61, "Db"), (69, "A"), (64, "E"), (48, "C"), (72, "C")],
    )
    def test_known_notes(self, midi, pc_name):
        assert ROOTS[midi_to_pitch_class(midi)] == pc_name
