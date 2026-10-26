"""Similaridade de cosseno para vetores ou média temporal explícita."""

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from mirfusion.domain.models import RepresentationArtifact, SimilarityScore

from ._validation import pair_metadata, sequence_values, validate_pair, validate_time_axis


@dataclass(frozen=True)
class CosineConfig:
    pooling: Literal["none", "mean"] = "none"
    time_axis: int = 1

    def __post_init__(self) -> None:
        if self.pooling not in ("none", "mean"):
            raise ValueError("pooling deve ser none ou mean.")
        validate_time_axis(self.time_axis)


class CosineSimilarityMatcher:
    """Retorna cosseno em [-1, 1]; vetores nulos são indefinidos e rejeitados."""

    def __init__(self, config: CosineConfig | None = None) -> None:
        self.config = config if config is not None else CosineConfig()

    @property
    def name(self) -> str:
        return "cosine"

    @property
    def version(self) -> str:
        return "1.0.0"

    def _unit_vector(self, artifact: RepresentationArtifact) -> np.ndarray:
        if self.config.pooling == "mean":
            values = sequence_values(artifact, self.config.time_axis)
        else:
            if artifact.values.ndim != 1:
                raise ValueError("Cosseno requer vetores; configure pooling=mean para sequências.")
            values = artifact.values.astype(np.float64)
        # Escala antes de somar/quadrar para evitar overflow e underflow.
        scale = np.max(np.abs(values))
        if scale == 0:
            raise ValueError("Cosseno indefinido para vetor nulo.")
        values = values / scale
        vector = values.mean(axis=1) if self.config.pooling == "mean" else values
        norm = np.linalg.norm(vector)
        if norm == 0:
            raise ValueError("Cosseno indefinido para vetor nulo após pooling.")
        return vector / norm

    def score(self, query: RepresentationArtifact, candidate: RepresentationArtifact) -> SimilarityScore:
        validate_pair(query, candidate)
        query_vector = self._unit_vector(query)
        candidate_vector = self._unit_vector(candidate)
        if query_vector.shape != candidate_vector.shape:
            raise ValueError("Vetores devem ter a mesma dimensão de features.")
        value = float(np.clip(np.dot(query_vector, candidate_vector), -1.0, 1.0))
        return SimilarityScore(
            query_id=query.track_id, candidate_id=candidate.track_id,
            representation=query.representation_name, matcher=self.name,
            raw_score=value, higher_is_better=True,
            metadata={
                **pair_metadata(query, candidate), "matcher_version": self.version,
                "configuration": asdict(self.config), "numpy_version": np.__version__,
            },
        )
