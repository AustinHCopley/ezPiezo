from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class AudioFrame:
    waveform: np.ndarray
    sample_rate: int
    source_tag: str


class ChordSource(ABC):

    source_tag: str = "unknown"

    @abstractmethod
    def record(self, duration_s: float) -> AudioFrame: ...

    def close(self) -> None:
        pass

    def __enter__(self) -> ChordSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
