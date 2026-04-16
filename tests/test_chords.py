import numpy as np
import pytest

from string_theory.chords import (
    decode_chord,
    decode_chord_label,
    decode_chord_label_soft,
    decode_chord_soft,
)
from string_theory.data.vocab import (
    NO_CHORD,
    QUALITIES,
    ROOTS,
    ROOT_TO_IDX,
    QUALITY_TO_IDX,
)


def _mh(*pcs: int) -> np.ndarray:
    arr = np.zeros(12, dtype=np.float32)
    for p in pcs:
        arr[p % 12] = 1.0
    return arr


class TestTriads:
    @pytest.mark.parametrize(
        "pcs, root, quality",
        [
            ((0, 4, 7), "C", "maj"),
            ((9, 1, 4), "A", "maj"),    # A C# E
            ((9, 0, 4), "A", "min"),    # A C E
            ((2, 5, 9), "D", "min"),    # D F A
            ((7, 11, 2), "G", "maj"),   # G B D
        ],
    )
    def test_triads_decoded(self, pcs, root, quality):
        r, q = decode_chord(_mh(*pcs))
        assert ROOTS[r] == root
        assert QUALITIES[q] == quality


class TestSevenths:
    def test_dom7(self):
        # G7 = G B D F
        r, q = decode_chord(_mh(7, 11, 2, 5))
        assert ROOTS[r] == "G" and QUALITIES[q] == "dom7"

    def test_maj7(self):
        # Cmaj7 = C E G B
        r, q = decode_chord(_mh(0, 4, 7, 11))
        assert ROOTS[r] == "C" and QUALITIES[q] == "maj7"

    def test_min7(self):
        # Dm7 = D F A C
        r, q = decode_chord(_mh(2, 5, 9, 0))
        assert ROOTS[r] == "D" and QUALITIES[q] == "min7"


class TestSpecials:
    def test_dim(self):
        # Bdim = B D F
        r, q = decode_chord(_mh(11, 2, 5))
        assert ROOTS[r] == "B" and QUALITIES[q] == "dim"

    def test_aug(self):
        # Caug = C E G#
        r, q = decode_chord(_mh(0, 4, 8))
        assert QUALITIES[q] == "aug"

    def test_sus4(self):
        # Dsus4 = D G A
        r, q = decode_chord(_mh(2, 7, 9))
        assert ROOTS[r] == "D" and QUALITIES[q] == "sus4"

    def test_sus2(self):
        # Asus2 = A B E — same pc set as Esus4, so bass disambiguates.
        r, q = decode_chord(_mh(9, 11, 4), bass_pc=9)
        assert ROOTS[r] == "A" and QUALITIES[q] == "sus2"


class TestBassBias:
    def test_bass_disambiguates_sus(self):
        # Asus2 and Esus4 have identical pc sets; bass picks the root.
        pcs = _mh(9, 11, 4)
        r_a, q_a = decode_chord(pcs, bass_pc=9)
        r_e, q_e = decode_chord(pcs, bass_pc=4)
        assert ROOTS[r_a] == "A" and QUALITIES[q_a] == "sus2"
        assert ROOTS[r_e] == "E" and QUALITIES[q_e] == "sus4"

    def test_bass_negative_one_ignored(self):
        r, q = decode_chord(_mh(0, 4, 7), bass_pc=-1)
        assert ROOTS[r] == "C" and QUALITIES[q] == "maj"


class TestSilence:
    def test_empty_is_no_chord(self):
        assert decode_chord(np.zeros(12, dtype=np.float32)) == (NO_CHORD, NO_CHORD)

    def test_single_note_is_no_chord(self):
        assert decode_chord(_mh(0)) == (NO_CHORD, NO_CHORD)

    def test_label_no_chord(self):
        assert decode_chord_label(np.zeros(12, dtype=np.float32)) == "N"


class TestInputForms:
    def test_accepts_iterable_of_pcs(self):
        r, q = decode_chord([0, 4, 7])
        assert ROOTS[r] == "C" and QUALITIES[q] == "maj"

    def test_threshold_filters_weak_activations(self):
        arr = np.zeros(12, dtype=np.float32)
        arr[[0, 4, 7]] = 0.9
        arr[11] = 0.2  # below threshold — should not turn Cmaj into Cmaj7
        r, q = decode_chord(arr, threshold=0.5)
        assert QUALITIES[q] == "maj"

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            decode_chord(np.zeros(10, dtype=np.float32))


class TestLabel:
    def test_label_formats(self):
        assert decode_chord_label(_mh(0, 4, 7)) == "C maj"
        assert decode_chord_label(_mh(9, 0, 4), bass_pc=9) == "A min"


class TestSoftDecoder:
    def _probs(self, members: tuple[int, ...], hi: float = 0.9, lo: float = 0.05) -> np.ndarray:
        arr = np.full(12, lo, dtype=np.float32)
        for m in members:
            arr[m % 12] = hi
        return arr

    def test_clean_cmaj(self):
        r, q = decode_chord_soft(self._probs((0, 4, 7)))
        assert ROOTS[r] == "C" and QUALITIES[q] == "maj"

    def test_clean_dom7(self):
        r, q = decode_chord_soft(self._probs((7, 11, 2, 5)))
        assert ROOTS[r] == "G" and QUALITIES[q] == "dom7"

    def test_noisy_triad_still_recovers(self):
        # 5th is uncertain (0.4); the log-likelihood should still prefer Cmaj
        # over alternatives because the other non-member probs remain low.
        p = self._probs((0, 4))
        p[7] = 0.4
        r, q = decode_chord_soft(p)
        assert ROOTS[r] == "C" and QUALITIES[q] == "maj"

    def test_silence_below_threshold(self):
        p = np.full(12, 0.1, dtype=np.float32)
        assert decode_chord_soft(p) == (NO_CHORD, NO_CHORD)

    def test_single_loud_note_is_no_chord(self):
        p = np.full(12, 0.05, dtype=np.float32)
        p[0] = 0.95
        assert decode_chord_soft(p) == (NO_CHORD, NO_CHORD)

    def test_label_wrapper(self):
        assert decode_chord_label_soft(self._probs((0, 4, 7))) == "C maj"
        assert decode_chord_label_soft(np.full(12, 0.05, dtype=np.float32)) == "N"

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            decode_chord_soft(np.zeros(10, dtype=np.float32))

    def test_bass_nudges_equivocal_case(self):
        # Asus2 / Esus4 share pc sets — bass picks the root.
        p = self._probs((9, 11, 4))
        r_a, q_a = decode_chord_soft(p, bass_pc=9)
        r_e, q_e = decode_chord_soft(p, bass_pc=4)
        assert ROOTS[r_a] == "A" and QUALITIES[q_a] == "sus2"
        assert ROOTS[r_e] == "E" and QUALITIES[q_e] == "sus4"


class TestRobustness:
    def test_extra_note_does_not_override_close_triad(self):
        # C major triad + a stray Db that doesn't fit any close template.
        r, q = decode_chord(_mh(0, 4, 7, 1), bass_pc=0)
        assert ROOTS[r] == "C" and QUALITIES[q] == "maj"

    def test_missing_fifth_still_picks_major(self):
        # Just C and E: open to interpretation but should land on something with 0 and 4.
        r, q = decode_chord(_mh(0, 4))
        tmpl_pcs = {
            "maj":  {0, 4, 7}, "maj7": {0, 4, 7, 11}, "dom7": {0, 4, 7, 10},
            "aug":  {0, 4, 8},
        }
        assert 0 in tmpl_pcs[QUALITIES[q]] and 4 in tmpl_pcs[QUALITIES[q]]
        assert ROOTS[r] == "C"
