"""Registro explícito dos matchers disponíveis, sem condicionais no pipeline."""

from .chroma_alignment import ChromaAlignmentMatcher
from .cosine import CosineSimilarityMatcher
from .local_alignment import LocalAlignmentMatcher
from .dtw import DTWMatcher

MATCHER_REGISTRY = {
    "chroma_local_alignment": ChromaAlignmentMatcher,
    "ssm_local_alignment": LocalAlignmentMatcher,
    "cosine": CosineSimilarityMatcher,
    "dtw": DTWMatcher,
}
