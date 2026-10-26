"""Alinhamento DTW global de sequências de representação."""

from dataclasses import asdict, dataclass
from typing import Literal

import librosa
import numpy as np
import scipy

from mirfusion.domain.models import RepresentationArtifact, SimilarityScore

from ._validation import pair_metadata, sequence_values, validate_pair, validate_time_axis


@dataclass(frozen=True)
class DTWConfig:
    time_axis: int = 1
    normalization: Literal["path_length", "none"] = "path_length"
    max_cells: int = 10_000_000

    def __post_init__(self) -> None:
        validate_time_axis(self.time_axis)
        if self.normalization not in ("path_length", "none"):
            raise ValueError("normalization deve ser path_length ou none.")
        if not isinstance(self.max_cells, int) or isinstance(self.max_cells, bool) or self.max_cells <= 0:
            raise ValueError("max_cells deve ser um inteiro positivo.")


class DTWMatcher:
    """Distância euclidiana acumulada em caminho global mínimo, menor é melhor.

    Passos (1,1), (0,1), (1,0), pesos unitários e sem restrição de banda.
    path_length divide o custo do caminho de custo total mínimo pelo seu
    comprimento; não otimiza diretamente o custo médio. Tempo/memória O(N*M).
    """

    def __init__(self, config: DTWConfig | None = None) -> None:
        self.config = config if config is not None else DTWConfig()

    @property
    def name(self) -> str:
        return "dtw"

    @property
    def version(self) -> str:
        return "1.0.0"

    def score(self, query: RepresentationArtifact, candidate: RepresentationArtifact) -> SimilarityScore:
        validate_pair(query, candidate)
        query_values = sequence_values(query, self.config.time_axis)
        candidate_values = sequence_values(candidate, self.config.time_axis)
        if query_values.shape[0] != candidate_values.shape[0]:
            raise ValueError("Sequências devem ter a mesma dimensão de features.")
        n, m = query_values.shape[1], candidate_values.shape[1]
        if n * m > self.config.max_cells:
            raise ValueError(
                f"DTW exige {n * m} células, excedendo max_cells={self.config.max_cells}. "
                "Reduza a resolução temporal explicitamente ou configure um limite maior."
            )
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                costs, path = librosa.sequence.dtw(
                    X=query_values, Y=candidate_values, metric="euclidean",
                    subseq=False, backtrack=True, global_constraints=False,
                )
        except librosa.util.exceptions.ParameterError as error:
            raise ValueError(f"DTW não conseguiu alinhar as sequências: {error}") from error
        total_cost = float(costs[-1, -1])
        if not np.isfinite(total_cost):
            raise ValueError("DTW produziu custo não finito; verifique a escala das features.")
        path_length = len(path)
        value = total_cost / path_length if self.config.normalization == "path_length" else total_cost
        return SimilarityScore(
            query_id=query.track_id, candidate_id=candidate.track_id,
            representation=query.representation_name, matcher=self.name,
            raw_score=value, higher_is_better=False,
            metadata={
                **pair_metadata(query, candidate), "matcher_version": self.version,
                "configuration": asdict(self.config), "metric": "euclidean",
                "total_cost": total_cost, "path_length": path_length,
                "query_frames": n, "candidate_frames": m,
                "subsequence": False, "global_constraints": False,
                "steps": [[1, 1], [0, 1], [1, 0]],
                "librosa_version": librosa.__version__, "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
            },
        )
