from __future__ import annotations

import torch
import torch.nn as nn

from ..data.vocab import N_QUALITIES, N_ROOTS


def _conv_block(in_ch: int, out_ch: int, pool: tuple[int, int], dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(pool),
        nn.Dropout2d(dropout),
    )


class CRNN(nn.Module):
    """Three 2D-conv blocks followed by a bidirectional GRU and global average pooling.

    Input:  (B, 1, n_bins, n_frames)  — single-channel CQT
    Output: (B, embedding_dim)        — fixed-size chord embedding
    """

    def __init__(
        self,
        n_bins: int = 144,
        channels: tuple[int, ...] = (16, 32, 64),
        gru_hidden: int = 64,
        gru_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.conv = nn.Sequential(
            _conv_block(1, channels[0], pool=(2, 2), dropout=dropout),
            _conv_block(channels[0], channels[1], pool=(2, 2), dropout=dropout),
            _conv_block(channels[1], channels[2], pool=(2, 1), dropout=dropout),
        )

        gru_input_size = channels[2] * (n_bins // 8)

        self.gru = nn.GRU(
            input_size=gru_input_size,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.embedding_dim = gru_hidden * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n_bins, n_frames)
        h = self.conv(x)
        # h: (B, C, freq_bins_reduced, time_frames_reduced)
        b, c, f, t = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, t, c * f)
        # h: (B, T, C*F)
        h, _ = self.gru(h)
        # h: (B, T, 2*gru_hidden)
        return h.mean(dim=1)


class ChordModel(nn.Module):
    """Multi-task chord recognition model.

    Heads:
      - ``root``    — 12-class softmax over chord root
      - ``quality`` — N-class softmax over chord quality
      - ``pitch``   — 12 independent sigmoids over pitch-class presence
      - ``bass``    — 12-class softmax over lowest-note pitch class

    ``forward`` returns a dict of logits; consumers pick the heads they need.
    """

    def __init__(
        self,
        n_roots: int = N_ROOTS,
        n_qualities: int = N_QUALITIES,
        n_pitch_classes: int = 12,
        backbone: CRNN | None = None,
        **backbone_kwargs,
    ):
        super().__init__()
        self.backbone = backbone or CRNN(**backbone_kwargs)
        dim = self.backbone.embedding_dim

        self.root_head = nn.Linear(dim, n_roots)
        self.quality_head = nn.Linear(dim, n_qualities)
        self.pitch_head = nn.Linear(dim, n_pitch_classes)
        self.bass_head = nn.Linear(dim, n_pitch_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        embedding = self.backbone(x)
        return {
            "root": self.root_head(embedding),
            "quality": self.quality_head(embedding),
            "pitch": self.pitch_head(embedding),
            "bass": self.bass_head(embedding),
        }
