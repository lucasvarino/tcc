"""Distância euclidiana quadrática, opcionalmente dividida pela dimensão."""

from dataclasses import asdict, dataclass
import numpy as np

from mirfusion.domain.models import RepresentationArtifact, SimilarityScore
from ._validation import pair_metadata, validate_pair


@dataclass(frozen=True)
class SquaredEuclideanConfig:
    divide_by_dimension: bool = True

    def __post_init__(self) -> None:
        if type(self.divide_by_dimension) is not bool:
            raise ValueError("divide_by_dimension deve ser booleano.")


class SquaredEuclideanMatcher:
    name = "squared_euclidean"
    version = "1.0.0"

    def __init__(self, config: SquaredEuclideanConfig | None = None) -> None:
        self.config = config or SquaredEuclideanConfig()

    def score(self, query: RepresentationArtifact, candidate: RepresentationArtifact) -> SimilarityScore:
        validate_pair(query, candidate)
        if query.values.ndim != 1 or candidate.values.shape != query.values.shape:
            raise ValueError("Distância euclidiana requer vetores de mesma dimensão.")
        delta = query.values.astype(np.float64) - candidate.values.astype(np.float64)
        value = float(np.dot(delta, delta))
        if self.config.divide_by_dimension:
            value /= len(delta)
        return SimilarityScore(query.track_id, candidate.track_id, query.representation_name,
            self.name, value, False, {**pair_metadata(query, candidate),
                "matcher_version": self.version, "configuration": asdict(self.config),
                "numpy_version": np.__version__})
