"""Parâmetros fixados antes da avaliação, baseados em Tralie/Bendich 2015."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MFCCSSMConfig:
    beats_per_block: int = 14
    image_size: int = 100
    windows_per_beat: int = 200
    tempo_biases: tuple[float, ...] = (60.0, 120.0, 180.0)
    beat_hop_length: int = 512
    beat_tightness: float = 100.0
    fft_batch_frames: int = 256

    def __post_init__(self) -> None:
        for name in ("beats_per_block", "image_size", "windows_per_beat", "beat_hop_length", "fft_batch_frames"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"{name} deve ser inteiro >=2.")
        biases = tuple(self.tempo_biases)
        if (not biases or len(set(biases)) != len(biases)
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in biases)):
            raise ValueError("tempo_biases devem ser positivos, finitos e únicos.")
        if isinstance(self.beat_tightness, bool) or not math.isfinite(self.beat_tightness) or self.beat_tightness <= 0:
            raise ValueError("beat_tightness deve ser positivo e finito.")
        object.__setattr__(self, "tempo_biases", biases)
