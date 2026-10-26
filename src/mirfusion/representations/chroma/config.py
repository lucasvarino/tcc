"""Configuração explícita do chromagram Constant-Q de 12 classes."""

from dataclasses import dataclass
import math
from typing import Literal


@dataclass(frozen=True)
class ChromaConfig:
    """Taxa nativa; afinação fixa em A440 por padrão, sem estimação implícita.

    tuning é o desvio em frações de um bin CQT. A normalização opera por
    frame, antes de qualquer matching; não é normalização de scores.
    """

    hop_length: int = 512
    fmin: float = 32.70319566257483  # C1
    n_octaves: int = 7
    bins_per_octave: int = 36
    tuning: float = 0.0
    norm: Literal["max", "l1", "l2"] | None = "max"
    threshold: float = 0.0

    def __post_init__(self) -> None:
        for name in ("hop_length", "n_octaves", "bins_per_octave"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} deve ser um inteiro positivo.")
        if self.bins_per_octave % 12:
            raise ValueError("bins_per_octave deve ser múltiplo de 12.")
        for name in ("fmin", "tuning", "threshold"):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} deve ser um número finito.")
        if self.fmin <= 0:
            raise ValueError("fmin deve ser positivo.")
        if self.threshold < 0:
            raise ValueError("threshold deve ser não negativo.")
        if self.norm not in ("max", "l1", "l2", None):
            raise ValueError("norm deve ser max, l1, l2 ou None.")
