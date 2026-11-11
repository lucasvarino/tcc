"""Contrato de encoder e adaptação de seus embeddings ao domínio."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from typing import Any, Protocol

import numpy as np

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from .config import MOVEConfig


class NeuralEmbeddingBackend(Protocol):
    @property
    def provenance(self) -> dict[str, Any]: ...

    def encode(self, audio: AudioArtifact) -> np.ndarray: ...


class NeuralEmbeddingExtractor:
    """Não treina o backend nem calcula scores; aceita backend injetado em testes."""

    name = "move_embedding"
    version = "0.1.0"

    def __init__(self, config: MOVEConfig | None = None,
                 backend: NeuralEmbeddingBackend | None = None) -> None:
        self.config = config or MOVEConfig()
        if backend is None:
            from .move import MOVEBackend
            backend = MOVEBackend(self.config)
        self.backend = backend

    @property
    def provenance(self) -> dict[str, Any]:
        return deepcopy(self.backend.provenance)

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact:
        values = np.asarray(self.backend.encode(audio))
        if values.ndim != 1 or values.size == 0:
            raise ValueError("O backend neural deve produzir um embedding vetorial não vazio.")
        pcm_identity = str(audio.sample_rate).encode() + b":" + audio.samples.tobytes()
        configuration = {"extractor": asdict(self.config), "backend": self.provenance,
                         "input_pcm_checksum": hashlib.sha256(pcm_identity).hexdigest()}
        digest = hashlib.sha256(json.dumps(configuration, sort_keys=True, separators=(",", ":"),
                                            allow_nan=False).encode()).hexdigest()
        return RepresentationArtifact(audio.track_id, self.name, self.version, values, digest, audio.checksum,
            {"configuration": configuration, "axes": ["embedding"], "frozen": True,
             "validation_status": "experimental_modern_frontend",
             "input_sample_rate": audio.sample_rate,
             "input_duration_seconds": audio.duration_seconds})
