"""Registro explícito dos matchers disponíveis, sem condicionais no pipeline."""

from .cosine import CosineSimilarityMatcher
from .local_alignment import LocalAlignmentMatcher
from .dtw import DTWMatcher

MATCHER_REGISTRY = {
    "ssm_local_alignment": LocalAlignmentMatcher,
    "cosine": CosineSimilarityMatcher,
    "dtw": DTWMatcher,
}
