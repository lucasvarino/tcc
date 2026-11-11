"""Representações neurais com dependências opcionais carregadas pelo backend."""

from .config import MOVEConfig
from .extractor import NeuralEmbeddingBackend, NeuralEmbeddingExtractor

__all__ = ["MOVEConfig", "NeuralEmbeddingBackend", "NeuralEmbeddingExtractor"]
