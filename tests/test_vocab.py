import pytest

from string_theory.data.vocab import (
    N_QUALITIES,
    N_ROOTS,
    QUALITIES,
    ROOTS,
    ROOT_TO_IDX,
    chord_label,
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
