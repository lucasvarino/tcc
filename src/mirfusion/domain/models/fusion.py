"""Entrada de fusão nomeada, independente de áudio e dos extratores."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real
from types import MappingProxyType


@dataclass(frozen=True)
class FusionInput:
    query_id: str
    candidate_id: str
    scores: Mapping[str, float]

    def __post_init__(self) -> None:
        for value in (self.query_id, self.candidate_id):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("IDs devem ser strings não vazias.")
        if not isinstance(self.scores, Mapping) or not self.scores:
            raise ValueError("Forneça scores nomeados não vazios.")
        values = dict(self.scores)
        for name, value in values.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Nome de branch inválido.")
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("Scores devem ser reais finitos.")
        object.__setattr__(self, "scores", MappingProxyType({key: float(value) for key, value in values.items()}))
