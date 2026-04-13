from pathlib import Path

import pytest
import torch

from string_theory.data.dataset import ChordDataset, build_samples_from_dir, train_val_split
from string_theory.data.vocab import N_QUALITIES, N_ROOTS
from string_theory.models.crnn import ChordModel
from string_theory.training.trainer import Metrics, TrainConfig, _resolve_device, _run_epoch


class TestTrainConfig:
    def test_defaults(self):
        c = TrainConfig()
        assert c.epochs > 0
        assert 0 < c.val_fraction < 1
        assert c.batch_size > 0
        assert c.lr > 0

    def test_override(self):
        c = TrainConfig(epochs=5, lr=0.01)
        assert c.epochs == 5
        assert c.lr == 0.01


class TestMetrics:
    def test_accuracy_zero_total(self):
        m = Metrics()
        assert m.root_acc == 0.0
        assert m.quality_acc == 0.0
        assert m.chord_acc == 0.0

    def test_accuracy_computation(self):
        m = Metrics(root_correct=8, quality_correct=6, chord_correct=4, total=10)
        assert m.root_acc == pytest.approx(0.8)
        assert m.quality_acc == pytest.approx(0.6)
        assert m.chord_acc == pytest.approx(0.4)

    def test_str_format(self):
        m = Metrics(loss=1.5, root_correct=5, quality_correct=3, chord_correct=2, total=10)
        s = str(m)
        assert "loss=" in s
        assert "root=" in s
        assert "qual" in s
        assert "chord=" in s


class TestResolveDevice:
    def test_cpu(self):
        d = _resolve_device("cpu")
        assert d == torch.device("cpu")

    def test_auto_returns_device(self):
        d = _resolve_device("auto")
        assert isinstance(d, torch.device)


class TestRunEpoch:
    @pytest.fixture
    def small_setup(self, legacy_samples, tmp_path):
        samples = legacy_samples[:20]
        train_s, val_s = train_val_split(samples, val_fraction=0.25, seed=0)
        cache = tmp_path / "epoch_cache"
        train_ds = ChordDataset(train_s, cache_dir=cache, target_frames=64, augment=True)
        val_ds = ChordDataset(val_s, cache_dir=cache, target_frames=64, augment=False)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=8, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8)
        model = ChordModel()
        config = TrainConfig()
        return model, train_loader, val_loader, config

    def test_train_epoch_returns_metrics(self, small_setup):
        model, train_loader, _, config = small_setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        m = _run_epoch(model, train_loader, config, torch.device("cpu"), optimizer)
        assert isinstance(m, Metrics)
        assert m.total > 0
        assert m.loss > 0

    def test_val_epoch_no_grad(self, small_setup):
        model, _, val_loader, config = small_setup
        m = _run_epoch(model, val_loader, config, torch.device("cpu"))
        assert m.total > 0
        for p in model.parameters():
            assert p.grad is None or p.grad.abs().sum() == 0

    def test_training_reduces_loss(self, small_setup):
        model, train_loader, _, config = small_setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        losses = []
        for _ in range(5):
            m = _run_epoch(model, train_loader, config, torch.device("cpu"), optimizer)
            losses.append(m.loss)

        assert losses[-1] < losses[0], (
            f"Loss did not decrease over 5 epochs: {losses}"
        )


class TestMultiHeadBatch:
    def test_run_epoch_accepts_guitarset_batch(self):
        """_run_epoch must handle (cqt, pitch, bass, root, quality) batches."""
        from torch.utils.data import TensorDataset

        torch.manual_seed(0)
        n = 16
        cqt = torch.randn(n, 1, 144, 64)
        pitch = (torch.rand(n, 12) > 0.5).float()
        bass = torch.randint(0, 12, (n,))
        root = torch.randint(0, 12, (n,))
        quality = torch.randint(0, 9, (n,))

        ds = TensorDataset(cqt, pitch, bass, root, quality)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)

        model = ChordModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        config = TrainConfig()

        m = _run_epoch(model, loader, config, torch.device("cpu"), optimizer)
        assert m.total == n
        assert m.loss > 0
        assert "pitch" in m.head_loss
        assert "bass" in m.head_loss

    def test_pitch_f1_and_bass_acc_update(self):
        from torch.utils.data import TensorDataset

        n = 8
        cqt = torch.randn(n, 1, 144, 64)
        pitch = (torch.rand(n, 12) > 0.5).float()
        bass = torch.randint(0, 12, (n,))
        root = torch.randint(0, 12, (n,))
        quality = torch.randint(0, 9, (n,))
        loader = torch.utils.data.DataLoader(
            TensorDataset(cqt, pitch, bass, root, quality), batch_size=8
        )
        model = ChordModel()
        m = _run_epoch(model, loader, TrainConfig(), torch.device("cpu"))
        assert m.bass_total == n
        assert 0.0 <= m.pitch_f1 <= 1.0
