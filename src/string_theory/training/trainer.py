from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import (
    CQT_FRAMES_PER_SECOND,
    ChordDataset,
    GuitarSetDataset,
    build_samples_from_dir,
    guitarset_train_val_split,
    train_val_split,
)
from ..data.guitarset import chord_at, discover_clips
from ..data.vocab import NO_CHORD, N_QUALITIES, N_ROOTS, chord_label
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
    loss_weights: dict[str, float] = field(
        default_factory=lambda: {"root": 1.0, "quality": 1.0, "pitch": 1.0, "bass": 0.5}
    )
    # Optional inverse-frequency class weights for the quality head.
    # When None, quality uses unweighted cross-entropy.
    quality_class_weights: torch.Tensor | None = None
    val_fraction: float = 0.2
    seed: int = 42
    patience: int = 15
    target_frames: int = 128
    device: str = "auto"


@dataclass
class Metrics:
    loss: float = 0.0
    head_loss: dict[str, float] = field(default_factory=dict)
    root_correct: int = 0
    quality_correct: int = 0
    chord_correct: int = 0
    bass_correct: int = 0
    bass_total: int = 0
    pitch_tp: int = 0
    pitch_fp: int = 0
    pitch_fn: int = 0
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

    @property
    def bass_acc(self) -> float:
        return self.bass_correct / self.bass_total if self.bass_total else 0.0

    @property
    def pitch_f1(self) -> float:
        denom = 2 * self.pitch_tp + self.pitch_fp + self.pitch_fn
        return (2 * self.pitch_tp) / denom if denom else 0.0

    def __str__(self) -> str:
        parts = [f"loss={self.loss:.4f}"]
        if self.total:
            parts.append(f"root={self.root_acc:.1%}")
            parts.append(f"qual={self.quality_acc:.1%}")
            parts.append(f"chord={self.chord_acc:.1%}")
        if self.bass_total:
            parts.append(f"bass={self.bass_acc:.1%}")
        if self.pitch_tp + self.pitch_fp + self.pitch_fn:
            parts.append(f"pitchF1={self.pitch_f1:.1%}")
        return "  ".join(parts)


def _resolve_device(hint: str) -> torch.device:
    if hint == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(hint)


def _compute_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor | None],
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted multi-head loss, skipping heads without targets.

    Classification targets equal to NO_CHORD are masked out.
    """
    total = torch.zeros((), device=out["root"].device)
    parts: dict[str, float] = {}

    for head in ("root", "quality", "bass"):
        target = batch.get(head)
        if target is None:
            continue
        mask = target != NO_CHORD
        if not mask.any():
            continue
        logits = out[head][mask]
        labels = target[mask]
        ce_weight = batch.get(f"{head}_class_weight")
        loss = F.cross_entropy(logits, labels, weight=ce_weight)
        total = total + weights.get(head, 1.0) * loss
        parts[head] = loss.item()

    pitch_target = batch.get("pitch")
    if pitch_target is not None:
        loss = F.binary_cross_entropy_with_logits(out["pitch"], pitch_target)
        total = total + weights.get("pitch", 1.0) * loss
        parts["pitch"] = loss.item()

    return total, parts


def _update_metrics(m: Metrics, out: dict[str, torch.Tensor], batch: dict, batch_size: int) -> None:
    m.total += batch_size
    root_t = batch.get("root")
    qual_t = batch.get("quality")
    if root_t is not None and qual_t is not None:
        root_pred = out["root"].argmax(dim=1)
        qual_pred = out["quality"].argmax(dim=1)
        root_ok = root_pred == root_t
        qual_ok = qual_pred == qual_t
        valid = (root_t != NO_CHORD) & (qual_t != NO_CHORD)
        m.root_correct += (root_ok & valid).sum().item()
        m.quality_correct += (qual_ok & valid).sum().item()
        m.chord_correct += (root_ok & qual_ok & valid).sum().item()

    bass_t = batch.get("bass")
    if bass_t is not None:
        mask = bass_t != NO_CHORD
        if mask.any():
            bass_pred = out["bass"][mask].argmax(dim=1)
            m.bass_correct += (bass_pred == bass_t[mask]).sum().item()
            m.bass_total += mask.sum().item()

    pitch_t = batch.get("pitch")
    if pitch_t is not None:
        pitch_pred = (torch.sigmoid(out["pitch"]) > 0.5).float()
        m.pitch_tp += int(((pitch_pred == 1) & (pitch_t == 1)).sum().item())
        m.pitch_fp += int(((pitch_pred == 1) & (pitch_t == 0)).sum().item())
        m.pitch_fn += int(((pitch_pred == 0) & (pitch_t == 1)).sum().item())


def _to_batch_dict(raw, device: torch.device) -> dict[str, torch.Tensor | None]:
    """Normalize a DataLoader yield into a dict of tensors on device.

    Supports two schemas:
      - legacy ChordDataset: (cqt, root, quality)
      - GuitarSetDataset:    (cqt, pitch, bass, root, quality)
    """
    if len(raw) == 3:
        cqt, root, quality = raw
        return {
            "cqt": cqt.to(device),
            "root": root.to(device, dtype=torch.long),
            "quality": quality.to(device, dtype=torch.long),
            "pitch": None,
            "bass": None,
        }
    cqt, pitch, bass, root, quality = raw
    return {
        "cqt": cqt.to(device),
        "pitch": pitch.to(device, dtype=torch.float32),
        "bass": bass.to(device, dtype=torch.long),
        "root": root.to(device, dtype=torch.long),
        "quality": quality.to(device, dtype=torch.long),
    }


def _per_class_quality_counts(dataset: GuitarSetDataset, n_classes: int) -> torch.Tensor:
    """Count quality-label occurrences across all windows (no CQT load)."""
    counts = torch.zeros(n_classes, dtype=torch.float32)
    for clip_idx, start in dataset.index:
        clip = dataset.clips[clip_idx]
        t_center = (start + dataset.window_frames / 2) / CQT_FRAMES_PER_SECOND
        _, quality = chord_at(clip.chords, t_center)
        if quality >= 0:
            counts[quality] += 1
    return counts


def inverse_frequency_weights(counts: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency weighting normalized so mean weight == 1 over seen classes."""
    seen = counts > 0
    weights = torch.ones_like(counts)
    weights[seen] = counts[seen].sum() / (counts[seen] * seen.sum())
    return weights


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

    quality_w = config.quality_class_weights
    if quality_w is not None:
        quality_w = quality_w.to(device)

    ctx = torch.no_grad() if not training else torch.enable_grad()
    with ctx:
        for raw in loader:
            batch = _to_batch_dict(raw, device)
            if quality_w is not None:
                batch["quality_class_weight"] = quality_w
            out = model(batch["cqt"])

            loss, parts = _compute_losses(out, batch, config.loss_weights)

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            batch_size = batch["cqt"].size(0)
            m.loss += loss.item() * batch_size
            for k, v in parts.items():
                m.head_loss[k] = m.head_loss.get(k, 0.0) + v * batch_size
            _update_metrics(m, out, batch, batch_size)

    m.loss /= m.total
    for k in m.head_loss:
        m.head_loss[k] /= m.total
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


@dataclass
class GuitarSetTrainConfig(TrainConfig):
    guitarset_root: str = "data/guitarset"
    audio_variant: str = "mic"
    window_frames: int = 128
    hop_frames: int = 64
    include_no_chord: bool = True
    balance_quality: bool = False
    checkpoint_dir: str = "checkpoints/guitarset"
    cache_dir: str = "data/.cache/guitarset"


def train_guitarset(config: GuitarSetTrainConfig | None = None) -> ChordModel:
    config = config or GuitarSetTrainConfig()
    device = _resolve_device(config.device)
    print(f"Device: {device}")

    clips = discover_clips(config.guitarset_root, variant=config.audio_variant)
    if not clips:
        raise RuntimeError(f"No GuitarSet clips found under {config.guitarset_root}")

    train_clips, val_clips = guitarset_train_val_split(
        clips, val_fraction=config.val_fraction, seed=config.seed
    )
    print(f"Clips — train: {len(train_clips)}, val: {len(val_clips)}")

    cache_dir = Path(config.cache_dir)
    train_ds = GuitarSetDataset(
        train_clips, cache_dir=cache_dir,
        window_frames=config.window_frames, hop_frames=config.hop_frames,
        augment=True, include_no_chord=config.include_no_chord, seed=config.seed,
    )
    val_ds = GuitarSetDataset(
        val_clips, cache_dir=cache_dir,
        window_frames=config.window_frames, hop_frames=config.hop_frames,
        augment=False, include_no_chord=config.include_no_chord, seed=config.seed,
    )
    print(f"Windows — train: {len(train_ds)}, val: {len(val_ds)}")

    if config.balance_quality and config.quality_class_weights is None:
        counts = _per_class_quality_counts(train_ds, N_QUALITIES)
        config.quality_class_weights = inverse_frequency_weights(counts)
        print(
            "Quality class weights (inverse freq): "
            + ", ".join(f"{i}:{w:.2f}" for i, w in enumerate(config.quality_class_weights.tolist()))
        )

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    model = ChordModel().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    ckpt_dir = Path(config.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best = {}
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        train_m = _run_epoch(model, train_loader, config, device, optimizer)
        val_m = _run_epoch(model, val_loader, config, device)
        scheduler.step()

        lr = scheduler.get_last_lr()[0]
        improved = ""
        if val_m.loss < best_val_loss:
            best_val_loss = val_m.loss
            best = {"chord": val_m.chord_acc, "pitch_f1": val_m.pitch_f1, "bass": val_m.bass_acc}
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

    print(
        f"\nBest val loss: {best_val_loss:.4f}  "
        f"(chord acc: {best.get('chord', 0):.1%}, "
        f"pitch F1: {best.get('pitch_f1', 0):.1%}, "
        f"bass acc: {best.get('bass', 0):.1%})"
    )
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", weights_only=True))
    return model
