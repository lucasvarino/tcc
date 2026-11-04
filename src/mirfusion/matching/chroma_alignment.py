"""Transposição tonal global, cosseno entre blocos e alinhamento local."""

from dataclasses import asdict, dataclass
import math

import numpy as np

from mirfusion.domain.models import RepresentationArtifact, SimilarityScore
from ._validation import pair_metadata, validate_pair
from .local_alignment import constrained_smith_waterman, mutual_neighbors


def optimal_transposition(query: np.ndarray, candidate: np.ndarray) -> int:
    if (query.shape != (12,) or candidate.shape != (12,) or not np.isfinite(query).all()
            or not np.isfinite(candidate).all() or not np.any(query) or not np.any(candidate)):
        raise ValueError("Perfis tonais devem conter 12 valores finitos e sinal não nulo.")
    return int(np.argmax([np.dot(query, np.roll(candidate, shift)) for shift in range(12)]))


def _ranges(artifact: RepresentationArtifact) -> list[tuple[int, int]]:
    ranges = artifact.metadata.get("tempo_ranges")
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("Artefato deve declarar intervalos de tempo.")
    unique = []
    for item in ranges:
        start, stop = item.get("start"), item.get("stop")
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(artifact.values):
            raise ValueError("Intervalo de tempo inválido.")
        if (start, stop) not in unique:
            unique.append((start, stop))
    if set(i for start, stop in unique for i in range(start, stop)) != set(range(len(artifact.values))):
        raise ValueError("Intervalos não cobrem todos os blocos.")
    return unique


@dataclass(frozen=True)
class ChromaAlignmentConfig:
    kappa: float = .1
    transpose: bool = True
    max_cells: int = 32_000_000

    def __post_init__(self) -> None:
        if isinstance(self.kappa, bool) or not math.isfinite(self.kappa) or not 0 < self.kappa <= 1:
            raise ValueError("kappa deve estar em (0,1].")
        if type(self.transpose) is not bool or type(self.max_cells) is not int or self.max_cells < 1:
            raise ValueError("transpose deve ser booleano e max_cells inteiro positivo.")


class ChromaAlignmentMatcher:
    def __init__(self, config: ChromaAlignmentConfig | None = None) -> None:
        self.config = config if config is not None else ChromaAlignmentConfig()

    @property
    def name(self) -> str:
        return "chroma_local_alignment"

    @property
    def version(self) -> str:
        return "1.0.0"

    def score(self, query: RepresentationArtifact, candidate: RepresentationArtifact) -> SimilarityScore:
        validate_pair(query, candidate)
        shape = query.metadata.get("block_shape")
        if (not isinstance(shape, list) or len(shape) != 2 or type(shape[0]) is not int or shape[0] < 1
                or shape[1] != 12 or candidate.metadata.get("block_shape") != shape
                or query.values.ndim != 2 or candidate.values.ndim != 2
                or query.values.shape[1] != shape[0] * 12 or candidate.values.shape[1] != shape[0] * 12):
            raise ValueError("Blocos devem declarar e respeitar o formato tempo×12 classes.")
        qranges, cranges = _ranges(query), _ranges(candidate)
        if len(query.values) * len(candidate.values) > self.config.max_cells:
            raise ValueError("CSM excede max_cells.")
        shift = optimal_transposition(np.asarray(query.metadata.get("global_chroma")),
                                      np.asarray(candidate.metadata.get("global_chroma"))) if self.config.transpose else 0
        a = np.asarray(query.values, dtype=np.float32)
        b = np.roll(candidate.values.reshape(-1, *shape), shift, axis=2).reshape(candidate.values.shape).astype(np.float32)
        anorm, bnorm = np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(b, axis=1, keepdims=True)
        valid_a, valid_b = anorm[:, 0] > 0, bnorm[:, 0] > 0
        a = np.divide(a, anorm, out=np.zeros_like(a), where=anorm > 0)
        b = np.divide(b, bnorm, out=np.zeros_like(b), where=bnorm > 0)
        distances = np.clip(1 - a @ b.T, 0, 2)
        best, best_ranges = -1., None
        for qs, qe in qranges:
            for cs, ce in cranges:
                binary = mutual_neighbors(distances[qs:qe, cs:ce], self.config.kappa)
                # Blocos sem energia tonal não produzem matches por empate.
                binary &= valid_a[qs:qe, None] & valid_b[None, cs:ce]
                value = constrained_smith_waterman(binary)
                if value > best:
                    best, best_ranges = value, [[qs, qe], [cs, ce]]
        return SimilarityScore(query.track_id, candidate.track_id, query.representation_name, self.name, best, True,
                               {**pair_metadata(query, candidate), "matcher_version": self.version,
                                "configuration": asdict(self.config), "candidate_pitch_shift": shift,
                                "best_block_ranges": best_ranges, "tempo_combinations": len(qranges) * len(cranges),
                                "metric": "cosine_on_stacked_chroma_after_global_OTI",
                                "neighbor_rounding": "ceil_min_1_include_threshold_ties",
                                "silent_blocks": "cannot_match", "normalized_by_length": False})
