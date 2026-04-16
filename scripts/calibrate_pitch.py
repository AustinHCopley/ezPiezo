#!/usr/bin/env python3
"""Calibrate the pitch-head threshold against the GuitarSet val split.

For each candidate threshold, we compute:
  - global pitch F1 (micro-averaged over all 12 PC bits)
  - decoded chord accuracy  (root & quality match, ignoring no-chord windows)

We also report:
  - per-class pitch F1 at the best global threshold
  - the best per-class thresholds (each PC bit calibrated independently)
  - head-only chord accuracy as a baseline

Results are printed and saved to JSON so ``live_chord.py`` can load them.

Usage:
    python scripts/calibrate_pitch.py
    python scripts/calibrate_pitch.py --checkpoint checkpoints/guitarset_pickup_mix/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from string_theory.chords import decode_chord, decode_chord_soft
from string_theory.data.dataset import GuitarSetDataset, guitarset_train_val_split
from string_theory.data.guitarset import discover_clips
from string_theory.data.vocab import NO_CHORD
from string_theory.models.crnn import ChordModel


def _load_model(ckpt: Path, device: torch.device) -> ChordModel:
    m = ChordModel().to(device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    m.load_state_dict(state)
    m.eval()
    return m


def _collect(
    model: ChordModel,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    pitch_logits, pitch_true = [], []
    bass_pred, root_true, qual_true = [], [], []
    root_pred_head, qual_pred_head = [], []

    with torch.no_grad():
        for cqt, pitch, bass, root, quality in loader:
            out = model(cqt.to(device))
            pitch_logits.append(out["pitch"].cpu().numpy())
            pitch_true.append(pitch.numpy())
            bass_pred.append(out["bass"].argmax(dim=1).cpu().numpy())
            root_pred_head.append(out["root"].argmax(dim=1).cpu().numpy())
            qual_pred_head.append(out["quality"].argmax(dim=1).cpu().numpy())
            root_true.append(root.numpy())
            qual_true.append(quality.numpy())

    return {
        "pitch_prob": 1.0 / (1.0 + np.exp(-np.concatenate(pitch_logits))),
        "pitch_true": np.concatenate(pitch_true),
        "bass_pred": np.concatenate(bass_pred),
        "root_true": np.concatenate(root_true),
        "quality_true": np.concatenate(qual_true),
        "root_pred_head": np.concatenate(root_pred_head),
        "quality_pred_head": np.concatenate(qual_pred_head),
    }


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2 * tp) / denom if denom else 0.0


def _global_f1(pred: np.ndarray, true: np.ndarray) -> float:
    tp = int(((pred == 1) & (true == 1)).sum())
    fp = int(((pred == 1) & (true == 0)).sum())
    fn = int(((pred == 0) & (true == 1)).sum())
    return _f1(tp, fp, fn)


def _per_class_f1(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    out = np.zeros(12)
    for c in range(12):
        out[c] = _global_f1(pred[:, c], true[:, c])
    return out


def _decoded_chord_acc(
    pitch_pred: np.ndarray,
    bass_pred: np.ndarray,
    root_true: np.ndarray,
    quality_true: np.ndarray,
) -> float:
    """Only scored on windows with a labeled chord."""
    valid = (root_true != NO_CHORD) & (quality_true != NO_CHORD)
    if not valid.any():
        return 0.0
    correct = 0
    for i in np.where(valid)[0]:
        r_pred, q_pred = decode_chord(pitch_pred[i], bass_pc=int(bass_pred[i]))
        if r_pred == root_true[i] and q_pred == quality_true[i]:
            correct += 1
    return correct / int(valid.sum())


def _soft_decoded_chord_acc(
    pitch_prob: np.ndarray,
    bass_pred: np.ndarray,
    root_true: np.ndarray,
    quality_true: np.ndarray,
) -> float:
    valid = (root_true != NO_CHORD) & (quality_true != NO_CHORD)
    if not valid.any():
        return 0.0
    correct = 0
    for i in np.where(valid)[0]:
        r_pred, q_pred = decode_chord_soft(pitch_prob[i], bass_pc=int(bass_pred[i]))
        if r_pred == root_true[i] and q_pred == quality_true[i]:
            correct += 1
    return correct / int(valid.sum())


def _head_chord_acc(
    root_pred: np.ndarray,
    qual_pred: np.ndarray,
    root_true: np.ndarray,
    qual_true: np.ndarray,
) -> float:
    valid = (root_true != NO_CHORD) & (qual_true != NO_CHORD)
    if not valid.any():
        return 0.0
    ok = (root_pred[valid] == root_true[valid]) & (qual_pred[valid] == qual_true[valid])
    return float(ok.mean())


def _per_class_best_thresholds(
    pitch_prob: np.ndarray,
    pitch_true: np.ndarray,
    sweep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    best_t = np.full(12, 0.5)
    best_f1 = np.zeros(12)
    for c in range(12):
        for t in sweep:
            pred = (pitch_prob[:, c] >= t).astype(np.int32)
            f1 = _global_f1(pred, pitch_true[:, c].astype(np.int32))
            if f1 > best_f1[c]:
                best_f1[c] = f1
                best_t[c] = float(t)
    return best_t, best_f1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/guitarset_pickup_mix/best.pt")
    ap.add_argument("--guitarset-root", default="data/GuitarSet")
    ap.add_argument("--variant", default="pickup_mix")
    ap.add_argument("--cache-dir", default="data/.cache/guitarset")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--window-frames", type=int, default=128)
    ap.add_argument("--hop-frames", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--include-no-chord", action="store_true",
                    help="Include silent/no-chord windows in the val set.")
    ap.add_argument("--sweep-start", type=float, default=0.15)
    ap.add_argument("--sweep-end", type=float, default=0.75)
    ap.add_argument("--sweep-step", type=float, default=0.05)
    ap.add_argument("--output", default="calibration/pitch_thresholds.json")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = _load_model(ckpt, device)
    print(f"loaded {ckpt} on {device}")

    clips = discover_clips(args.guitarset_root, variant=args.variant)
    _, val_clips = guitarset_train_val_split(
        clips, val_fraction=args.val_fraction, seed=args.seed
    )
    print(f"val clips: {len(val_clips)}")

    ds = GuitarSetDataset(
        val_clips,
        cache_dir=Path(args.cache_dir),
        window_frames=args.window_frames,
        hop_frames=args.hop_frames,
        augment=False,
        include_no_chord=args.include_no_chord,
        seed=args.seed,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"val windows: {len(ds)}")

    print("running inference…")
    data = _collect(model, loader, device)
    prob = data["pitch_prob"]
    true = data["pitch_true"].astype(np.int32)

    sweep = np.arange(args.sweep_start, args.sweep_end + 1e-9, args.sweep_step)

    print("\n  thr    pitchF1   decodedChord")
    print("  " + "-" * 33)
    results = []
    for t in sweep:
        pred = (prob >= t).astype(np.int32)
        f1 = _global_f1(pred, true)
        acc = _decoded_chord_acc(
            pred, data["bass_pred"], data["root_true"], data["quality_true"],
        )
        results.append({"threshold": float(t), "pitch_f1": f1, "decoded_chord_acc": acc})
        print(f"  {t:4.2f}   {f1:6.1%}   {acc:6.1%}")

    best_f1_entry = max(results, key=lambda r: r["pitch_f1"])
    best_chord_entry = max(results, key=lambda r: r["decoded_chord_acc"])

    head_acc = _head_chord_acc(
        data["root_pred_head"], data["quality_pred_head"],
        data["root_true"], data["quality_true"],
    )
    soft_acc = _soft_decoded_chord_acc(
        prob, data["bass_pred"], data["root_true"], data["quality_true"],
    )

    print(f"\nbest global threshold by pitch-F1:       "
          f"{best_f1_entry['threshold']:.2f}  (F1 {best_f1_entry['pitch_f1']:.1%})")
    print(f"best global threshold by decoded-chord:  "
          f"{best_chord_entry['threshold']:.2f}  (acc {best_chord_entry['decoded_chord_acc']:.1%})")
    print(f"soft decoder (no threshold):             acc {soft_acc:.1%}")
    print(f"head-only chord accuracy (baseline):     {head_acc:.1%}")

    per_class_t, per_class_f1 = _per_class_best_thresholds(prob, true, sweep)

    best_t = float(best_chord_entry["threshold"])
    pred_best = (prob >= best_t).astype(np.int32)
    f1_at_best = _per_class_f1(pred_best, true)
    print(f"\nper-class F1 at global t={best_t:.2f}:")
    print("  pc  F1    per_class_best_t  per_class_best_F1")
    for c in range(12):
        print(f"  {c:>2}  {f1_at_best[c]:5.1%}       {per_class_t[c]:4.2f}            "
              f"{per_class_f1[c]:5.1%}")

    pred_pc = (prob >= per_class_t[None, :]).astype(np.int32)
    f1_pc = _global_f1(pred_pc, true)
    acc_pc = _decoded_chord_acc(
        pred_pc, data["bass_pred"], data["root_true"], data["quality_true"],
    )
    print(f"\nper-class thresholds aggregate: pitchF1 {f1_pc:.1%}  "
          f"decodedChord {acc_pc:.1%}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "checkpoint": str(ckpt),
        "variant": args.variant,
        "val_windows": len(ds),
        "sweep": results,
        "global_best_by_f1": best_f1_entry,
        "global_best_by_chord": best_chord_entry,
        "per_class_thresholds": per_class_t.tolist(),
        "per_class_f1": per_class_f1.tolist(),
        "per_class_aggregate": {"pitch_f1": f1_pc, "decoded_chord_acc": acc_pc},
        "head_chord_acc": head_acc,
        "soft_decoder_chord_acc": soft_acc,
    }, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
