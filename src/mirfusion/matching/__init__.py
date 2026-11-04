"""Comparação de artefatos, independente de extração, fusão e ranking."""

from .chroma_alignment import ChromaAlignmentConfig, ChromaAlignmentMatcher
from .cosine import CosineConfig, CosineSimilarityMatcher
from .dtw import DTWConfig, DTWMatcher
from .local_alignment import LocalAlignmentConfig, LocalAlignmentMatcher
from .registry import MATCHER_REGISTRY

__all__ = ["ChromaAlignmentConfig", "ChromaAlignmentMatcher", "LocalAlignmentConfig", "LocalAlignmentMatcher", "CosineConfig", "CosineSimilarityMatcher", "DTWConfig", "DTWMatcher", "MATCHER_REGISTRY"]
