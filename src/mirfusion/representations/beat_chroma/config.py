"""Configuração fixa de blocos tonais sincronizados por batidas."""

from dataclasses import dataclass, field
import math

from mirfusion.representations.chroma.config import ChromaConfig


@dataclass(frozen=True)
class BeatChromaConfig:
    chroma: ChromaConfig = field(default_factory=ChromaConfig)
    beats_per_block: int = 20
    frames_per_beat: int = 2
    tempo_biases: tuple[float, ...] = (60.0, 120.0, 180.0)
    beat_tightness: float = 100.0

    def __post_init__(self) -> None:
        for name in ("beats_per_block", "frames_per_beat"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} deve ser inteiro positivo.")
        biases = tuple(self.tempo_biases)
        if (not biases or len(set(biases)) != len(biases)
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) or value <= 0 for value in biases)):
            raise ValueError("tempo_biases devem ser positivos, finitos e únicos.")
        if isinstance(self.beat_tightness, bool) or not math.isfinite(self.beat_tightness) or self.beat_tightness <= 0:
            raise ValueError("beat_tightness deve ser positivo e finito.")
        object.__setattr__(self, "tempo_biases", biases)
