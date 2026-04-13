from pathlib import Path

import numpy as np
import pytest
import torch

from string_theory.data.dataset import ChordDataset, build_samples_from_dir, train_val_split
from string_theory.data.vocab import N_QUALITIES, N_ROOTS, chord_label
from string_theory.features.cqt import CQT_N_BINS


class TestBuildSamples:
    def test_finds_all_files(self, legacy_samples):
        assert len(legacy_samples) == 282

    def test_sample_tuple_structure(self, legacy_samples):
        path, root, quality = legacy_samples[0]
        assert isinstance(path, Path)
        assert isinstance(root, int)
        assert isinstance(quality, int)

    def test_root_range(self, legacy_samples):
        roots = {r for _, r, _ in legacy_samples}
        assert all(0 <= r < N_ROOTS for r in roots)

    def test_quality_range(self, legacy_samples):
        qualities = {q for _, _, q in legacy_samples}
        assert all(0 <= q < N_QUALITIES for q in qualities)

    def test_all_twelve_roots_present(self, legacy_samples):
        roots = {r for _, r, _ in legacy_samples}
        assert len(roots) == 12


class TestTrainValSplit:
    def test_split_sizes(self, legacy_samples):
        train, val = train_val_split(legacy_samples, val_fraction=0.2)
        assert len(train) + len(val) == len(legacy_samples)
        assert 0.15 < len(val) / len(legacy_samples) < 0.25

    def test_no_overlap(self, legacy_samples):
        train, val = train_val_split(legacy_samples)
        train_paths = {str(p) for p, _, _ in train}
        val_paths = {str(p) for p, _, _ in val}
        assert train_paths.isdisjoint(val_paths)

    def test_deterministic(self, legacy_samples):
        t1, v1 = train_val_split(legacy_samples, seed=42)
        t2, v2 = train_val_split(legacy_samples, seed=42)
        assert [str(p) for p, _, _ in t1] == [str(p) for p, _, _ in t2]

    def test_different_seed_different_split(self, legacy_samples):
        t1, _ = train_val_split(legacy_samples, seed=42)
        t2, _ = train_val_split(legacy_samples, seed=99)
        paths1 = {str(p) for p, _, _ in t1}
        paths2 = {str(p) for p, _, _ in t2}
        assert paths1 != paths2


class TestChordDataset:
    @pytest.fixture
    def dataset(self, legacy_samples, tmp_path):
        samples = legacy_samples[:10]
        return ChordDataset(
            samples, cache_dir=tmp_path / "cache", target_frames=64, augment=False
        )

    @pytest.fixture
    def augmented_dataset(self, legacy_samples, tmp_path):
        samples = legacy_samples[:10]
        return ChordDataset(
            samples, cache_dir=tmp_path / "cache_aug", target_frames=64, augment=True
        )

    def test_len(self, dataset):
        assert len(dataset) == 10

    def test_getitem_shapes(self, dataset):
        cqt, root, quality = dataset[0]
        assert isinstance(cqt, torch.Tensor)
        assert cqt.shape == (1, CQT_N_BINS, 64)
        assert cqt.dtype == torch.float32

    def test_labels_valid(self, dataset):
        for i in range(len(dataset)):
            _, root, quality = dataset[i]
            assert 0 <= root < N_ROOTS
            assert 0 <= quality < N_QUALITIES

    def test_caching_creates_files(self, dataset, tmp_path):
        _ = dataset[0]
        cache_files = list((tmp_path / "cache").glob("*.npy"))
        assert len(cache_files) >= 1

    def test_cache_hit_matches(self, legacy_samples, tmp_path):
        samples = legacy_samples[:3]
        cache = tmp_path / "cache2"
        ds1 = ChordDataset(samples, cache_dir=cache, target_frames=64, augment=False)
        cqt1, r1, q1 = ds1[0]

        ds2 = ChordDataset(samples, cache_dir=cache, target_frames=64, augment=False)
        cqt2, r2, q2 = ds2[0]
        assert torch.equal(cqt1, cqt2)
        assert r1 == r2 and q1 == q2


class TestPitchShiftAugmentation:
    def test_augmented_root_stays_in_range(self, legacy_samples, tmp_path):
        ds = ChordDataset(
            legacy_samples[:20], cache_dir=tmp_path / "aug_cache",
            target_frames=64, augment=True,
        )
        torch.manual_seed(0)
        for i in range(20):
            _, root, quality = ds[i]
            assert 0 <= root < N_ROOTS

    def test_quality_unchanged_by_pitch_shift(self, legacy_samples, tmp_path):
        """Quality should never change regardless of pitch shift."""
        samples = legacy_samples[:5]
        cache = tmp_path / "pshift"
        original_qualities = [q for _, _, q in samples]

        ds = ChordDataset(samples, cache_dir=cache, target_frames=64, augment=True)
        torch.manual_seed(123)
        for i in range(5):
            _, _, quality = ds[i]
            assert quality == original_qualities[i]

    def test_shift_zero_is_identity(self):
        cqt = np.random.randn(144, 64).astype(np.float32)
        ds = ChordDataset([], target_frames=64, augment=False)
        shifted = ds._pitch_shift_cqt(cqt, 0)
        np.testing.assert_array_equal(cqt, shifted)

    def test_shift_up_zeros_bottom(self):
        cqt = np.ones((144, 64), dtype=np.float32)
        ds = ChordDataset([], target_frames=64, augment=False)
        shifted = ds._pitch_shift_cqt(cqt, 1)
        assert np.all(shifted[:2, :] == 0)
        assert np.all(shifted[2:, :] == 1)

    def test_shift_down_zeros_top(self):
        cqt = np.ones((144, 64), dtype=np.float32)
        ds = ChordDataset([], target_frames=64, augment=False)
        shifted = ds._pitch_shift_cqt(cqt, -1)
        assert np.all(shifted[-2:, :] == 0)
        assert np.all(shifted[:-2, :] == 1)


class TestPadTruncate:
    def test_truncate(self):
        cqt = np.ones((144, 200), dtype=np.float32)
        ds = ChordDataset([], target_frames=128, augment=False)
        result = ds._pad_or_truncate(cqt)
        assert result.shape == (144, 128)

    def test_pad(self):
        cqt = np.ones((144, 50), dtype=np.float32)
        ds = ChordDataset([], target_frames=128, augment=False)
        result = ds._pad_or_truncate(cqt)
        assert result.shape == (144, 128)
        assert np.all(result[:, :50] == 1)
        assert np.all(result[:, 50:] == 0)

    def test_exact_length_unchanged(self):
        cqt = np.ones((144, 128), dtype=np.float32)
        ds = ChordDataset([], target_frames=128, augment=False)
        result = ds._pad_or_truncate(cqt)
        np.testing.assert_array_equal(cqt, result)
