"""Artefato compartilhado por extratores, matchers e repositórios."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, eq=False)
class RepresentationArtifact:
    """Representação numérica com identidade e proveniência da extração.

    Preserva shape e dtype: os eixos são definidos pelo extractor e interpretados
    pelo matcher. Aceita vetores e sequências, sem impor uma dimensão comum.
    Os valores são copiados e protegidos contra escritas acidentais; os metadados
    são copiados, mas permanecem editáveis, como nos demais modelos do domínio.

    audio_checksum identifica o arquivo original. extractor_config_hash deve
    identificar a configuração completa, incluindo preprocessing canônico e
    específico da representação. O cálculo desses hashes cabe ao produtor.
    """

    track_id: str
    representation_name: str
    representation_version: str
    values: np.ndarray
    extractor_config_hash: str
    audio_checksum: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "track_id", "representation_name", "representation_version",
            "extractor_config_hash", "audio_checksum",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} deve ser uma string não vazia.")

        values = np.array(self.values, copy=True)
        if values.ndim == 0 or values.size == 0:
            raise ValueError("values deve ser um array não vazio com pelo menos um eixo.")
        if values.dtype.kind not in "iuf":
            raise ValueError("values deve conter números reais inteiros ou de ponto flutuante.")
        if not np.isfinite(values).all():
            raise ValueError("values deve conter somente valores finitos.")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata deve ser um dicionário.")

        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
