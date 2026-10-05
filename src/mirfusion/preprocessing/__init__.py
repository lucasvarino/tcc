"""Leitura de áudio e preparação para representações musicais."""

from .loader import AudioLoader
from .pipeline import CanonicalPreprocessingConfig, CanonicalPreprocessor

__all__ = ["AudioLoader", "CanonicalPreprocessingConfig", "CanonicalPreprocessor"]
