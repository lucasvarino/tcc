"""CSM, vizinhos mútuos e alinhamento local das equações 5–7 de Tralie 2015."""

from dataclasses import asdict, dataclass
import math

from numba import njit
import numpy as np

from mirfusion.domain.models import RepresentationArtifact, SimilarityScore
from ._validation import pair_metadata, validate_pair


def mutual_neighbors(distances: np.ndarray, fraction: float) -> np.ndarray:
    if (distances.ndim != 2 or not all(distances.shape) or not np.isfinite(distances).all()
            or isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 < fraction <= 1):
        raise ValueError("CSM deve ser finita e fraction deve estar em (0,1].")
    row_count = max(1, math.ceil(fraction * distances.shape[1]))
    column_count = max(1, math.ceil(fraction * distances.shape[0]))
    row_limit = np.partition(distances, row_count - 1, axis=1)[:, row_count - 1]
    column_limit = np.partition(distances, column_count - 1, axis=0)[column_count - 1, :]
    return (distances <= row_limit[:, None]) & (distances <= column_limit[None, :])


@njit(cache=True)
def _local_score(binary: np.ndarray) -> float:
    n, m = binary.shape
    rows = np.zeros((3, m + 1), dtype=np.float64)
    best = 0.0
    for i in range(1, n + 1):
        current = rows[i % 3]
        current[:] = 0
        for j in range(1, m + 1):
            matched = binary[i - 1, j - 1]
            reward = 1.0 if matched else -1.0
            previous_match = binary[i - 2, j - 2] if i >= 2 and j >= 2 else False
            gap = 0.0 if matched else (-0.5 if previous_match else -0.7)
            value = max(0.0, rows[(i - 1) % 3, j - 1] + reward + gap)
            if i >= 2:
                previous_match = binary[i - 3, j - 2] if i >= 3 and j >= 2 else False
                gap = 0.0 if matched else (-0.5 if previous_match else -0.7)
                value = max(value, rows[(i - 2) % 3, j - 1] + reward + gap)
            if j >= 2:
                previous_match = binary[i - 2, j - 3] if i >= 2 and j >= 3 else False
                gap = 0.0 if matched else (-0.5 if previous_match else -0.7)
                value = max(value, rows[(i - 1) % 3, j - 2] + reward + gap)
            current[j] = value
            best = max(best, value)
    return best


def constrained_smith_waterman(binary: np.ndarray) -> float:
    if binary.ndim != 2 or not all(binary.shape) or binary.dtype != np.bool_:
        raise ValueError("Alinhamento requer matriz booleana não vazia.")
    return float(_local_score(binary))


@dataclass(frozen=True)
class LocalAlignmentConfig:
    kappa: float = 0.1
    max_cells: int = 8_000_000

    def __post_init__(self) -> None:
        if isinstance(self.kappa, bool) or not math.isfinite(self.kappa) or not 0 < self.kappa <= 1:
            raise ValueError("kappa deve estar em (0,1].")
        if type(self.max_cells) is not int or self.max_cells < 1:
            raise ValueError("max_cells deve ser inteiro positivo.")


class LocalAlignmentMatcher:
    def __init__(self, config: LocalAlignmentConfig | None = None) -> None:
        self.config = config if config is not None else LocalAlignmentConfig()

    @property
    def name(self) -> str:
        return "ssm_local_alignment"

    @property
    def version(self) -> str:
        return "1.0.0"

    @staticmethod
    def _ranges(artifact: RepresentationArtifact) -> list[tuple[int, int]]:
        declared = artifact.metadata.get("tempo_ranges")
        if not isinstance(declared, list) or not declared:
            raise ValueError("Artefato deve declarar tempo_ranges.")
        result = []
        for item in declared:
            start, stop = item.get("start"), item.get("stop")
            if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(artifact.values):
                raise ValueError("Intervalo de blocos inválido.")
            if (start, stop) not in result:
                result.append((start, stop))
        covered = set(index for start, stop in result for index in range(start, stop))
        if len(covered) != len(artifact.values):
            raise ValueError("Intervalos não cobrem todos os blocos.")
        return result

    def score(self, query: RepresentationArtifact, candidate: RepresentationArtifact) -> SimilarityScore:
        validate_pair(query, candidate)
        if query.values.ndim != 2 or candidate.values.ndim != 2 or query.values.shape[1] != candidate.values.shape[1]:
            raise ValueError("SSMs empacotadas devem ter mesma dimensão.")
        qranges, cranges = self._ranges(query), self._ranges(candidate)
        if len(query.values) * len(candidate.values) > self.config.max_cells:
            raise ValueError("CSM excede max_cells; ajuste explicitamente o limite.")
        a = np.asarray(query.values, dtype=np.float32)
        b = np.asarray(candidate.values, dtype=np.float32)
        # Distância quadrática preserva os vizinhos da distância Frobenius;
        # não é necessário calcular sqrt antes da binarização por ordem.
        distances = a @ b.T
        distances *= -2
        distances += np.sum(a * a, axis=1)[:, None]
        distances += np.sum(b * b, axis=1)[None, :]
        np.maximum(distances, 0, out=distances)
        if not np.isfinite(distances).all():
            raise ValueError("CSM produziu distâncias não finitas.")
        best, best_ranges = -1.0, None
        for qstart, qstop in qranges:
            for cstart, cstop in cranges:
                binary = mutual_neighbors(distances[qstart:qstop, cstart:cstop], self.config.kappa)
                value = constrained_smith_waterman(binary)
                if value > best:
                    best, best_ranges = value, [[qstart, qstop], [cstart, cstop]]
        return SimilarityScore(query.track_id, candidate.track_id, query.representation_name, self.name,
                               best, True, {**pair_metadata(query, candidate), "matcher_version": self.version,
                                            "configuration": asdict(self.config), "best_block_ranges": best_ranges,
                                            "tempo_combinations": len(qranges) * len(cranges),
                                            "metric": "squared_frobenius_for_neighbor_order",
                                            "neighbor_rounding": "ceil_min_1_include_threshold_ties",
                                            "steps": [[1, 1], [2, 1], [1, 2]],
                                            "match": 1, "mismatch": -1, "gap_open": -0.5, "gap_extend": -0.7,
                                            "csm_dtype": "float32", "normalized_by_length": False})
