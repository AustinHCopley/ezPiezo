from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..capture.file import FileSource
from ..features.cqt import (
    CQT_BINS_PER_OCTAVE,
    CQT_HOP_LENGTH,
    CQT_N_BINS,
    TARGET_SAMPLE_RATE,
    waveform_to_cqt,
)
from .guitarset import (
    GuitarSetClip,
    chord_at,
    pitch_classes_in_window,
)
from .vocab import N_ROOTS, NO_CHORD, parse_legacy_filename


class ChordDataset(Dataset):
    """PyTorch dataset that produces (cqt, root_idx, quality_idx) tuples.

    Features are computed once and cached to disk.  During training, random
    pitch-shift augmentation is applied by rolling the CQT along the
    frequency axis — a semitone transposition in CQT space is a fixed bin
    shift, so this is exact and free.
    """

    def __init__(
        self,
        samples: list[tuple[Path, int, int]],
        cache_dir: Path | None = None,
        target_frames: int = 128,
        augment: bool = False,
        bins_per_octave: int = CQT_BINS_PER_OCTAVE,
    ):
        self.samples = samples
        self.target_frames = target_frames
        self.augment = augment
        self.bins_per_semitone = bins_per_octave // 12
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        path, root_idx, quality_idx = self.samples[idx]

        cqt = self._load_or_compute(path)
        cqt = self._pad_or_truncate(cqt)

        if self.augment:
            shift_semitones = torch.randint(-5, 7, (1,)).item()
            cqt = self._pitch_shift_cqt(cqt, shift_semitones)
            root_idx = (root_idx + shift_semitones) % N_ROOTS

        cqt_tensor = torch.from_numpy(cqt).unsqueeze(0)  # (1, n_bins, n_frames)
        return cqt_tensor, root_idx, quality_idx

    def _load_or_compute(self, path: Path) -> np.ndarray:
        if self.cache_dir is not None:
            cache_key = hashlib.md5(str(path).encode()).hexdigest()
            cache_path = self.cache_dir / f"{cache_key}.npy"
            if cache_path.exists():
                return np.load(cache_path)

        frame = FileSource(path).record()
        cqt = waveform_to_cqt(frame)

        if self.cache_dir is not None:
            np.save(cache_path, cqt)

        return cqt

    def _pad_or_truncate(self, cqt: np.ndarray) -> np.ndarray:
        n_frames = cqt.shape[1]
        if n_frames >= self.target_frames:
            return cqt[:, : self.target_frames]
        pad_width = self.target_frames - n_frames
        return np.pad(cqt, ((0, 0), (0, pad_width)), mode="constant")

    def _pitch_shift_cqt(self, cqt: np.ndarray, n_semitones: int) -> np.ndarray:
        shift = n_semitones * self.bins_per_semitone
        if shift == 0:
            return cqt
        shifted = np.zeros_like(cqt)
        if shift > 0:
            shifted[shift:, :] = cqt[:-shift, :]
        else:
            shifted[:shift, :] = cqt[-shift:, :]
        return shifted


def build_samples_from_dir(data_dir: str | Path) -> list[tuple[Path, int, int]]:
    """Scan a directory of legacy .npz files and return (path, root, quality) tuples."""
    data_dir = Path(data_dir)
    samples = []
    for p in sorted(data_dir.glob("*.npz")):
        try:
            root_idx, quality_idx = parse_legacy_filename(p.stem)
        except (KeyError, IndexError):
            continue
        samples.append((p, root_idx, quality_idx))
    return samples


def train_val_split(
    samples: list[tuple[Path, int, int]],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[Path, int, int]], list[tuple[Path, int, int]]]:
    """Stratified split by combined (root, quality) label."""
    from sklearn.model_selection import train_test_split

    labels = [r * 100 + q for _, r, q in samples]
    train, val = train_test_split(
        samples, test_size=val_fraction, random_state=seed, stratify=labels
    )
    return train, val


CQT_FRAMES_PER_SECOND = TARGET_SAMPLE_RATE / CQT_HOP_LENGTH  # ~43.07


class GuitarSetDataset(Dataset):
    """Dataset that windows GuitarSet clips into fixed-length CQT excerpts.

    Each item returns ``(cqt, pitch_multihot, bass_pc, root_idx, quality_idx)``.
    ``bass_pc`` and chord fields use ``-1`` to mark no-chord / silent windows.
    Cached CQTs are stored per clip and sliced at fetch time.

    Time augmentation: in training mode the window start is jittered by up
    to half a hop; pitch augmentation is not applied here (we preserve the
    pitch-class targets from GuitarSet rather than re-deriving after shift).
    """

    def __init__(
        self,
        clips: list[GuitarSetClip],
        cache_dir: Path | None = None,
        window_frames: int = 128,
        hop_frames: int = 64,
        augment: bool = False,
        include_no_chord: bool = True,
        seed: int = 0,
    ):
        self.clips = clips
        self.window_frames = window_frames
        self.hop_frames = hop_frames
        self.augment = augment
        self.cache_dir = cache_dir
        self.rng = np.random.default_rng(seed)

        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

        self.index: list[tuple[int, int]] = []
        for clip_idx, clip in enumerate(clips):
            total_frames = int(clip.duration * CQT_FRAMES_PER_SECOND)
            if total_frames < window_frames:
                continue
            for start in range(0, total_frames - window_frames + 1, hop_frames):
                center_s = (start + window_frames / 2) / CQT_FRAMES_PER_SECOND
                root, _ = chord_at(clip.chords, center_s)
                if not include_no_chord and root == NO_CHORD:
                    continue
                self.index.append((clip_idx, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
        clip_idx, start = self.index[idx]
        clip = self.clips[clip_idx]

        cqt = self._load_or_compute(clip)

        if self.augment:
            jitter = int(self.rng.integers(-self.hop_frames // 2, self.hop_frames // 2 + 1))
            start = max(0, min(cqt.shape[1] - self.window_frames, start + jitter))

        window = cqt[:, start : start + self.window_frames]
        if window.shape[1] < self.window_frames:
            pad = self.window_frames - window.shape[1]
            window = np.pad(window, ((0, 0), (0, pad)), mode="constant")

        t_start = start / CQT_FRAMES_PER_SECOND
        t_end = (start + self.window_frames) / CQT_FRAMES_PER_SECOND
        t_center = (t_start + t_end) / 2

        pitch_mh, bass_pc = pitch_classes_in_window(clip.notes, t_start, t_end)
        root, quality = chord_at(clip.chords, t_center)

        cqt_tensor = torch.from_numpy(window).unsqueeze(0)
        pitch_tensor = torch.from_numpy(pitch_mh)
        return cqt_tensor, pitch_tensor, bass_pc, root, quality

    def _load_or_compute(self, clip: GuitarSetClip) -> np.ndarray:
        if self.cache_dir is not None:
            cache_key = hashlib.md5(str(clip.audio_path).encode()).hexdigest()
            cache_path = self.cache_dir / f"{cache_key}.npy"
            if cache_path.exists():
                return np.load(cache_path)

        frame = FileSource(clip.audio_path).record()
        cqt = waveform_to_cqt(frame)

        if self.cache_dir is not None:
            np.save(cache_path, cqt)
        return cqt


def guitarset_train_val_split(
    clips: list[GuitarSetClip],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[GuitarSetClip], list[GuitarSetClip]]:
    """Split clips (not windows) so val windows are never from train clips."""
    from sklearn.model_selection import train_test_split

    train, val = train_test_split(clips, test_size=val_fraction, random_state=seed)
    return train, val
