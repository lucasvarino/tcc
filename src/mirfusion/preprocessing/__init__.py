"""Leitura de áudio e preparação para representações musicais."""

from .experiment import ExperimentPreprocessor, PreprocessingConfig
from .loader import AudioLoader
from .pipeline import CanonicalPreprocessingConfig, CanonicalPreprocessor

__all__ = ["ExperimentPreprocessor", "PreprocessingConfig", "AudioLoader", "CanonicalPreprocessingConfig", "CanonicalPreprocessor"]
