"""Adaptadores concretos de persistência."""

from .evaluation_repository import FilesystemEvaluationRepository
from .numpy_repository import CachedRepresentationMapping, NumpyRepresentationRepository
from .parquet_repository import ParquetScoreRepository

__all__ = ["CachedRepresentationMapping", "NumpyRepresentationRepository", "ParquetScoreRepository", "FilesystemEvaluationRepository"]
