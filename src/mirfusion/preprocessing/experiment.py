"""Preprocessing compartilhado por branches, com reamostragem explícita."""

from dataclasses import dataclass, replace
import math
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from mirfusion.domain.models import AudioArtifact
from .pipeline import CanonicalPreprocessingConfig, CanonicalPreprocessor


@dataclass(frozen=True)
class PreprocessingConfig:
    mono: bool = True
    normalize_amplitude: bool = False
    sample_rate: int | None = None
    duration_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.mono) is not bool or type(self.normalize_amplitude) is not bool:
            raise ValueError("mono e normalize_amplitude devem ser booleanos.")
        if self.sample_rate is not None and (type(self.sample_rate) is not int or self.sample_rate < 1):
            raise ValueError("sample_rate deve ser inteiro positivo ou null (taxa nativa).")
        duration = self.duration_seconds
        if duration is not None and (isinstance(duration, bool) or not isinstance(duration, (int, float))
                                     or not math.isfinite(duration) or duration <= 0):
            raise ValueError("duration_seconds deve ser finito e positivo ou null (áudio completo).")


class ExperimentPreprocessor:
    def __init__(self, *, mono: bool = True, normalize_amplitude: bool = False,
                 sample_rate: int | None = None, duration_seconds: float | None = None) -> None:
        self.config = PreprocessingConfig(mono, normalize_amplitude, sample_rate, duration_seconds)
        self.canonical = CanonicalPreprocessor(CanonicalPreprocessingConfig(mono, normalize_amplitude))
        self.sample_rate, self.duration_seconds = sample_rate, duration_seconds

    def process(self, audio: AudioArtifact) -> AudioArtifact:
        # Recorte explícito no sinal original, antes de reamostrar.
        if self.duration_seconds is not None:
            frames = int(self.duration_seconds * audio.sample_rate)
            if frames < 1:
                raise ValueError("O recorte deve abranger ao menos um sample.")
            audio = replace(audio, samples=audio.samples[:frames])
        target = self.sample_rate
        if target is not None and target != audio.sample_rate:
            divisor = gcd(target, audio.sample_rate)
            samples = resample_poly(audio.samples.astype(np.float64), target // divisor,
                                    audio.sample_rate // divisor, axis=0, window=("kaiser", 5.0), padtype="constant")
            audio = replace(audio, samples=samples, sample_rate=target)
        return self.canonical.process(audio)
