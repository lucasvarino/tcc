"""Extratores de representações musicais, independentes de matching e fusão."""

from .chroma import ChromaConfig, ChromaExtractor
from .mfcc_ssm import MFCCSSMConfig, MFCCSSMExtractor
from .mfcc import MFCCConfig, MFCCExtractor

__all__ = ["MFCCSSMConfig", "MFCCSSMExtractor", "ChromaConfig", "ChromaExtractor", "MFCCConfig", "MFCCExtractor"]
