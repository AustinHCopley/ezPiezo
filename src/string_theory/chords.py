"""Reconstruct a chord label from a set of pitch classes.

The model emits a 12-way pitch-class multi-hot (which notes are sounding) plus
an optional bass pitch class. We map that back to a (root, quality) pair by
template-matching against the chord vocabulary. This decouples chord naming
from the quality head, so rare/out-of-vocab qualities can still be recovered
when the pitch head gets the notes right.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .data.vocab import (
    NO_CHORD,
    N_ROOTS,
    QUALITIES,
    QUALITY_TO_IDX,
    chord_label,
)

# Semitone offsets from the root for each quality in vocab.
_QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj":  (0, 4, 7),
    "min":  (0, 3, 7),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
    "dim":  (0, 3, 6),
    "aug":  (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
}


def _template(root: int, quality: str) -> frozenset[int]:
    return frozenset((root + i) % 12 for i in _QUALITY_INTERVALS[quality])


# (root_idx, quality_idx, pc_set) precomputed once.
_TEMPLATES: list[tuple[int, int, frozenset[int]]] = [
    (r, QUALITY_TO_IDX[q], _template(r, q))
    for r in range(N_ROOTS)
    for q in _QUALITY_INTERVALS
]


def _as_pc_set(
    pitches: np.ndarray | Iterable[int],
    threshold: float,
) -> set[int]:
    if isinstance(pitches, np.ndarray) and pitches.dtype != object:
        if pitches.shape != (12,):
            raise ValueError(f"expected shape (12,), got {pitches.shape}")
        return {int(i) for i in np.where(pitches >= threshold)[0]}
    return {int(p) % 12 for p in pitches}


def score_template(
    observed: set[int],
    template: frozenset[int],
    bass_pc: int | None,
    root: int,
) -> float:
    """Higher is better. Matches reward, missing/extras penalize, bass tie-breaks."""
    matches = len(observed & template)
    missing = len(template - observed)
    extras = len(observed - template)
    score = matches - missing - 0.5 * extras
    if bass_pc is not None and bass_pc >= 0:
        if bass_pc == root:
            score += 0.75
        elif bass_pc in template:
            score += 0.25
        else:
            score -= 0.25
    return score


def decode_chord(
    pitches: np.ndarray | Iterable[int],
    bass_pc: int | None = None,
    threshold: float = 0.5,
    min_notes: int = 2,
) -> tuple[int, int]:
    """Decode pitch-class evidence to (root_idx, quality_idx).

    Returns (NO_CHORD, NO_CHORD) when too few notes are present to name a chord.
    """
    observed = _as_pc_set(pitches, threshold)
    if len(observed) < min_notes:
        return NO_CHORD, NO_CHORD

    best_key = (-1e9, 0)
    best_rq = (NO_CHORD, NO_CHORD)
    for r, q, tmpl in _TEMPLATES:
        s = score_template(observed, tmpl, bass_pc, r)
        # Tie-break: prefer simpler triads (smaller template) over 7ths.
        key = (s, -len(tmpl))
        if key > best_key:
            best_key = key
            best_rq = (r, q)
    return best_rq


def decode_chord_label(
    pitches: np.ndarray | Iterable[int],
    bass_pc: int | None = None,
    threshold: float = 0.5,
    min_notes: int = 2,
) -> str:
    r, q = decode_chord(pitches, bass_pc=bass_pc, threshold=threshold, min_notes=min_notes)
    if r == NO_CHORD:
        return "N"
    return chord_label(r, q)


# --- Soft (probabilistic) decoder ------------------------------------------

# Log-likelihood scoring treats each of the 12 PC outputs as an independent
# Bernoulli: a template scores sum(log p_i) over its members plus
# sum(log(1-p_j)) over non-members. No threshold needed, and one uncertain
# bit can no longer flip the chord the way it can in the hard decoder.

_LOG_EPS = 1e-6


def score_template_soft(
    probs: np.ndarray,
    template: frozenset[int],
    bass_pc: int | None,
    root: int,
    bass_weight: float = 1.0,
) -> float:
    lp = np.log(np.clip(probs, _LOG_EPS, 1.0))
    lnp = np.log(np.clip(1.0 - probs, _LOG_EPS, 1.0))
    in_mask = np.zeros(12, dtype=bool)
    for pc in template:
        in_mask[pc] = True
    score = float(lp[in_mask].sum() + lnp[~in_mask].sum())
    if bass_pc is not None and bass_pc >= 0:
        if bass_pc == root:
            score += bass_weight * 1.5
        elif bass_pc in template:
            score += bass_weight * 0.5
        else:
            score -= bass_weight * 0.5
    return score


def decode_chord_soft(
    probs: np.ndarray,
    bass_pc: int | None = None,
    silence_threshold: float = 0.3,
    min_notes: int = 2,
    bass_weight: float = 1.0,
) -> tuple[int, int]:
    """Probabilistic template match over raw pitch-class probabilities.

    ``probs`` is a length-12 array of sigmoid outputs in [0, 1]. A chord is
    returned only if at least ``min_notes`` classes exceed ``silence_threshold``;
    otherwise (NO_CHORD, NO_CHORD). Ties prefer simpler (triad) templates.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape != (12,):
        raise ValueError(f"expected shape (12,), got {probs.shape}")

    if int((probs >= silence_threshold).sum()) < min_notes:
        return NO_CHORD, NO_CHORD

    best_key = (-1e18, 0)
    best_rq = (NO_CHORD, NO_CHORD)
    for r, q, tmpl in _TEMPLATES:
        s = score_template_soft(probs, tmpl, bass_pc, r, bass_weight=bass_weight)
        key = (s, -len(tmpl))
        if key > best_key:
            best_key = key
            best_rq = (r, q)
    return best_rq


def decode_chord_label_soft(
    probs: np.ndarray,
    bass_pc: int | None = None,
    silence_threshold: float = 0.3,
    min_notes: int = 2,
    bass_weight: float = 1.0,
) -> str:
    r, q = decode_chord_soft(
        probs, bass_pc=bass_pc,
        silence_threshold=silence_threshold, min_notes=min_notes,
        bass_weight=bass_weight,
    )
    if r == NO_CHORD:
        return "N"
    return chord_label(r, q)
