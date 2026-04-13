"""GuitarSet loader.

GuitarSet (Xi et al., ISMIR 2018) is ~3 hours of solo guitar recordings with
hexaphonic pickup, reference microphone, and dense JAMS annotations covering
chord symbols and per-string MIDI notes.  We treat it as the "clean" reference
data for training and evaluating the pitch-class + chord heads.

JAMS files are JSON; we parse them directly to avoid the extra `jams`
dependency for the two namespaces we care about (``chord`` and ``note_midi``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vocab import NO_CHORD, midi_to_pitch_class, parse_harte_chord


AUDIO_VARIANTS: dict[str, tuple[str, str]] = {
    "mic": ("audio_mono-mic", "_mic.wav"),
    "pickup_mix": ("audio_mono-pickup_mix", "_mix.wav"),
    "hex_debleeded": ("audio_hex-pickup_debleeded", "_hex_cln.wav"),
    "hex_original": ("audio_hex-pickup_original", "_hex.wav"),
}


@dataclass
class ChordEvent:
    time: float
    duration: float
    root: int
    quality: int

    @property
    def end(self) -> float:
        return self.time + self.duration


@dataclass
class NoteEvent:
    time: float
    duration: float
    midi: float
    string_idx: int

    @property
    def end(self) -> float:
        return self.time + self.duration


@dataclass
class GuitarSetClip:
    clip_id: str
    audio_path: Path
    duration: float
    chords: list[ChordEvent]
    notes: list[NoteEvent]


def _extract_annotations(jams_obj: dict, namespace: str) -> list[dict]:
    return [a for a in jams_obj.get("annotations", []) if a.get("namespace") == namespace]


def parse_jams(path: Path) -> tuple[list[ChordEvent], list[NoteEvent], float]:
    """Parse a JAMS file and return (chords, notes, duration_seconds).

    GuitarSet stores two chord annotations (performed + inferred) and six
    note_midi annotations (one per string).  We prefer the first chord
    annotation and merge all note annotations, tagging each with its string.
    """
    with open(path) as f:
        obj = json.load(f)

    duration = float(obj.get("file_metadata", {}).get("duration", 0.0))

    chords: list[ChordEvent] = []
    chord_anns = _extract_annotations(obj, "chord")
    if chord_anns:
        for d in chord_anns[0].get("data", []):
            root, quality = parse_harte_chord(d["value"])
            chords.append(
                ChordEvent(
                    time=float(d["time"]),
                    duration=float(d["duration"]),
                    root=root,
                    quality=quality,
                )
            )

    notes: list[NoteEvent] = []
    for ann in _extract_annotations(obj, "note_midi"):
        sandbox = ann.get("sandbox", {}) or {}
        string_idx = int(sandbox.get("string_index", -1))
        for d in ann.get("data", []):
            notes.append(
                NoteEvent(
                    time=float(d["time"]),
                    duration=float(d["duration"]),
                    midi=float(d["value"]),
                    string_idx=string_idx,
                )
            )

    return chords, notes, duration


def discover_clips(
    root: str | Path,
    variant: str = "mic",
) -> list[GuitarSetClip]:
    """Scan a GuitarSet root directory, pair audio with JAMS, return clips.

    Expected layout (Zenodo release):

        <root>/annotation/<id>.jams
        <root>/audio_mono-mic/<id>_mic.wav
        <root>/audio_mono-pickup_mix/<id>_mix.wav
        <root>/audio_hex-pickup_debleeded/<id>_hex_cln.wav
    """
    if variant not in AUDIO_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {list(AUDIO_VARIANTS)}")

    root = Path(root)
    audio_subdir, suffix = AUDIO_VARIANTS[variant]
    audio_dir = root / audio_subdir
    ann_dir = root / "annotation"

    if not audio_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(
            f"GuitarSet layout not found under {root}: "
            f"expected {audio_dir} and {ann_dir}"
        )

    clips: list[GuitarSetClip] = []
    for jams_path in sorted(ann_dir.glob("*.jams")):
        clip_id = jams_path.stem
        audio_path = audio_dir / f"{clip_id}{suffix}"
        if not audio_path.exists():
            continue
        chords, notes, duration = parse_jams(jams_path)
        clips.append(
            GuitarSetClip(
                clip_id=clip_id,
                audio_path=audio_path,
                duration=duration,
                chords=chords,
                notes=notes,
            )
        )
    return clips


def chord_at(chords: list[ChordEvent], t: float) -> tuple[int, int]:
    """Return the (root, quality) for the chord covering time ``t``.

    If no chord event covers ``t``, returns (NO_CHORD, NO_CHORD).
    """
    for c in chords:
        if c.time <= t < c.end:
            return c.root, c.quality
    return NO_CHORD, NO_CHORD


def pitch_classes_in_window(
    notes: list[NoteEvent],
    t_start: float,
    t_end: float,
) -> tuple[np.ndarray, int]:
    """Compute a 12-dim multi-hot pitch-class vector and bass pitch class.

    A note counts as active in [t_start, t_end) if its interval overlaps at all.
    Bass is the pitch class of the lowest-MIDI active note; ``-1`` if silent.
    """
    multihot = np.zeros(12, dtype=np.float32)
    min_midi: float | None = None
    for n in notes:
        if n.end <= t_start or n.time >= t_end:
            continue
        pc = midi_to_pitch_class(round(n.midi))
        multihot[pc] = 1.0
        if min_midi is None or n.midi < min_midi:
            min_midi = n.midi
    bass_pc = midi_to_pitch_class(round(min_midi)) if min_midi is not None else -1
    return multihot, bass_pc
