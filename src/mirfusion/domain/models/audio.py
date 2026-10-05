"""Áudio PCM canônico antes do preprocessing específico de representação."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class AudioArtifact:
    """PCM float32 no formato (frames, channels), na taxa original.

    O checksum SHA-256 identifica os bytes do arquivo de origem.
    A duração é calculada dos frames para evitar metadados divergentes.
    """

    track_id: str
    samples: np.ndarray
    sample_rate: int
    source_path: Path
    checksum: str

    def __post_init__(self) -> None:
        if not isinstance(self.sample_rate, int) or isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError("sample_rate deve ser um inteiro positivo.")
        samples = np.array(self.samples, dtype=np.float32, copy=True)
        if samples.ndim != 2 or min(samples.shape) == 0:
            raise ValueError("samples deve ter formato (frames, channels) não vazio.")
        if not np.isfinite(samples).all():
            raise ValueError("samples deve conter somente valores finitos.")
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)

    @property
    def duration_seconds(self) -> float:
        return self.samples.shape[0] / self.sample_rate
