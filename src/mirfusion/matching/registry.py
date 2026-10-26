"""Registro explícito dos matchers disponíveis, sem condicionais no pipeline."""

from .cosine import CosineSimilarityMatcher
from .dtw import DTWMatcher

MATCHER_REGISTRY = {
    "cosine": CosineSimilarityMatcher,
    "dtw": DTWMatcher,
}
