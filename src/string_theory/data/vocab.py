from __future__ import annotations

ROOTS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

ROOT_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(ROOTS)}

ROOT_ALIASES: dict[str, str] = {
    "C#": "Db",
    "D#": "Eb",
    "F#": "Gb",
    "G#": "Ab",
    "A#": "Bb",
}

QUALITIES = ["maj", "min", "maj7", "min7", "dom7", "dim", "aug", "sus2", "sus4"]

QUALITY_TO_IDX: dict[str, int] = {q: i for i, q in enumerate(QUALITIES)}

N_ROOTS = len(ROOTS)
N_QUALITIES = len(QUALITIES)

# legacy filename convention from the piezo recording scripts:
#   first char: root letter (uppercase = natural, lowercase = flat)
#   second char: 'M' = major, 'm' = minor
#   third char: '5' = triad, '7' = seventh
#   rest: repetition number (optional)

_LEGACY_ROOT_MAP: dict[str, str] = {
    "A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "F": "F", "G": "G",
    "a": "Ab", "b": "Bb", "d": "Db", "e": "Eb", "g": "Gb",
}

_LEGACY_QUALITY_MAP: dict[str, str] = {
    "M5": "maj",
    "m5": "min",
    "M7": "maj7",
    "m7": "min7",
}


def parse_legacy_filename(name: str) -> tuple[int, int]:
    """Parse a legacy npz filename (without extension) into (root_idx, quality_idx).

    >>> parse_legacy_filename("AM50")
    (9, 0)
    >>> parse_legacy_filename("am52")
    (8, 1)
    """
    root_char = name[0]
    quality_key = name[1:3]

    root_name = _LEGACY_ROOT_MAP[root_char]
    quality_name = _LEGACY_QUALITY_MAP[quality_key]

    return ROOT_TO_IDX[root_name], QUALITY_TO_IDX[quality_name]


def chord_label(root_idx: int, quality_idx: int) -> str:
    """Produce a human-readable chord label like 'A maj7'."""
    return f"{ROOTS[root_idx]} {QUALITIES[quality_idx]}"


def root_name(idx: int) -> str:
    return ROOTS[idx]


def quality_name(idx: int) -> str:
    return QUALITIES[idx]
