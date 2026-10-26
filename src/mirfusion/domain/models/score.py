"""Score bruto com semântica explícita, antes de normalização e fusão."""

from copy import deepcopy
from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Any


@dataclass(frozen=True)
class SimilarityScore:
    """Um score orientado query/candidato; não presume escala comum."""

    query_id: str
    candidate_id: str
    representation: str
    matcher: str
    raw_score: float
    higher_is_better: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("query_id", "candidate_id", "representation", "matcher"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} deve ser uma string não vazia.")
        if (
            not isinstance(self.raw_score, Real) or isinstance(self.raw_score, bool)
            or not math.isfinite(self.raw_score)
        ):
            raise ValueError("raw_score deve ser um número real finito.")
        if not isinstance(self.higher_is_better, bool):
            raise ValueError("higher_is_better deve ser booleano.")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata deve ser um dicionário.")
        object.__setattr__(self, "raw_score", float(self.raw_score))
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
