"""Extratores de representações musicais, independentes de matching e fusão."""

from .chroma import ChromaConfig, ChromaExtractor
from .mfcc import MFCCConfig, MFCCExtractor

__all__ = ["ChromaConfig", "ChromaExtractor", "MFCCConfig", "MFCCExtractor"]
