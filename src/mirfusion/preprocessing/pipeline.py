"""Preprocessing canônico configurável, sem alterar a taxa de amostragem."""

from dataclasses import dataclass

import numpy as np

from mirfusion.domain.models import AudioArtifact


@dataclass(frozen=True)
class CanonicalPreprocessingConfig:
    """Normalização por pico é opcional e desativada por padrão."""

    mono: bool = True
    normalize_amplitude: bool = False

    def __post_init__(self) -> None:
        for name in ("mono", "normalize_amplitude"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} deve ser booleano.")


class CanonicalPreprocessor:
    """Converte canais pela média e, opcionalmente, normaliza por pico.

    Preserva frames, taxa e proveniência do arquivo. O checksum continua
    identificando o áudio de origem, não o sinal transformado; futuros caches
    devem incluir também a configuração de preprocessing.
    """

    def __init__(self, config: CanonicalPreprocessingConfig | None = None) -> None:
        self.config = config if config is not None else CanonicalPreprocessingConfig()

    def process(self, audio: AudioArtifact) -> AudioArtifact:
        samples = audio.samples
        if self.config.mono and samples.shape[1] > 1:
            samples = np.mean(samples, axis=1, keepdims=True, dtype=np.float64)
        if self.config.normalize_amplitude:
            peak = float(np.max(np.abs(samples)))
            if peak > 0:
                samples = samples.astype(np.float64) / peak
        return AudioArtifact(
            track_id=audio.track_id,
            samples=samples,
            sample_rate=audio.sample_rate,
            source_path=audio.source_path,
            checksum=audio.checksum,
        )
