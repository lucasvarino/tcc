"""Registro explícito dos matchers disponíveis, sem condicionais no pipeline."""

from .chroma_alignment import ChromaAlignmentMatcher
from .cosine import CosineSimilarityMatcher
from .local_alignment import LocalAlignmentMatcher
from .dtw import DTWMatcher
from .euclidean import SquaredEuclideanMatcher, SquaredEuclideanConfig

MATCHER_REGISTRY = {
    "squared_euclidean": SquaredEuclideanMatcher,
    "chroma_local_alignment": ChromaAlignmentMatcher,
    "ssm_local_alignment": LocalAlignmentMatcher,
    "cosine": CosineSimilarityMatcher,
    "dtw": DTWMatcher,
}


from .cosine import CosineConfig
from .dtw import DTWConfig
from .chroma_alignment import ChromaAlignmentConfig
from .local_alignment import LocalAlignmentConfig

MATCHER_CONFIG_REGISTRY = {
    "squared_euclidean": SquaredEuclideanConfig,
    "cosine": CosineConfig,
    "dtw": DTWConfig,
    "chroma_local_alignment": ChromaAlignmentConfig,
    "ssm_local_alignment": LocalAlignmentConfig,
}
