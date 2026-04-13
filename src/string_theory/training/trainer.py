from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import ChordDataset, build_samples_from_dir, train_val_split
from ..data.vocab import N_QUALITIES, N_ROOTS, chord_label
from ..models.crnn import ChordModel


@dataclass
class TrainConfig:
    data_dir: str = "data/raw"
    cache_dir: str = "data/.cache"
    checkpoint_dir: str = "checkpoints"
    epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    root_loss_weight: float = 1.0
    quality_loss_weight: float = 1.0
    val_fraction: float = 0.2
    seed: int = 42
    patience: int = 15
    target_frames: int = 128
    device: str = "auto"


@dataclass
class Metrics:
    loss: float = 0.0
    root_loss: float = 0.0
    quality_loss: float = 0.0
    root_correct: int = 0
    quality_correct: int = 0
    chord_correct: int = 0
    total: int = 0

    @property
    def root_acc(self) -> float:
        return self.root_correct / self.total if self.total else 0.0

    @property
    def quality_acc(self) -> float:
        return self.quality_correct / self.total if self.total else 0.0

    @property
    def chord_acc(self) -> float:
        return self.chord_correct / self.total if self.total else 0.0

    def __str__(self) -> str:
        return (
            f"loss={self.loss:.4f}  "
            f"root={self.root_acc:.1%}  "
            f"quality={self.quality_acc:.1%}  "
            f"chord={self.chord_acc:.1%}"
        )


def _resolve_device(hint: str) -> torch.device:
    if hint == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(hint)


def _run_epoch(
    model: ChordModel,
    loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Metrics:
    training = optimizer is not None
    model.train() if training else model.eval()
    m = Metrics()

    ctx = torch.no_grad() if not training else torch.enable_grad()
    with ctx:
        for cqt, roots, qualities in loader:
            cqt = cqt.to(device)
            roots = roots.to(device, dtype=torch.long)
            qualities = qualities.to(device, dtype=torch.long)

            root_logits, quality_logits = model(cqt)

            root_loss = F.cross_entropy(root_logits, roots)
            quality_loss = F.cross_entropy(quality_logits, qualities)
            loss = config.root_loss_weight * root_loss + config.quality_loss_weight * quality_loss

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            root_pred = root_logits.argmax(dim=1)
            quality_pred = quality_logits.argmax(dim=1)
            batch_size = cqt.size(0)

            m.loss += loss.item() * batch_size
            m.root_loss += root_loss.item() * batch_size
            m.quality_loss += quality_loss.item() * batch_size
            m.root_correct += (root_pred == roots).sum().item()
            m.quality_correct += (quality_pred == qualities).sum().item()
            m.chord_correct += ((root_pred == roots) & (quality_pred == qualities)).sum().item()
            m.total += batch_size

    m.loss /= m.total
    m.root_loss /= m.total
    m.quality_loss /= m.total
    return m


def train(config: TrainConfig | None = None) -> ChordModel:
    config = config or TrainConfig()
    device = _resolve_device(config.device)
    print(f"Device: {device}")

    samples = build_samples_from_dir(config.data_dir)
    train_samples, val_samples = train_val_split(
        samples, val_fraction=config.val_fraction, seed=config.seed
    )
    print(f"Samples — train: {len(train_samples)}, val: {len(val_samples)}")

    cache_dir = Path(config.cache_dir)
    train_ds = ChordDataset(
        train_samples, cache_dir=cache_dir, target_frames=config.target_frames, augment=True
    )
    val_ds = ChordDataset(
        val_samples, cache_dir=cache_dir, target_frames=config.target_frames, augment=False
    )
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    model = ChordModel(n_roots=N_ROOTS, n_qualities=N_QUALITIES).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    ckpt_dir = Path(config.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_chord_acc = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        train_m = _run_epoch(model, train_loader, config, device, optimizer)
        val_m = _run_epoch(model, val_loader, config, device)
        scheduler.step()

        lr = scheduler.get_last_lr()[0]
        improved = ""
        if val_m.loss < best_val_loss:
            best_val_loss = val_m.loss
            best_chord_acc = val_m.chord_acc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
            improved = " *"
        else:
            epochs_without_improvement += 1

        print(
            f"[{epoch:3d}/{config.epochs}]  "
            f"train: {train_m}  |  val: {val_m}  |  lr={lr:.2e}{improved}"
        )

        if epochs_without_improvement >= config.patience:
            print(f"Early stopping at epoch {epoch} (patience={config.patience})")
            break

    print(f"\nBest val loss: {best_val_loss:.4f}  (chord acc: {best_chord_acc:.1%})")
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", weights_only=True))
    return model
