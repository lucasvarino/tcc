"""Registro explícito de representações disponíveis."""

from .chroma import ChromaExtractor
from .mfcc import MFCCExtractor
from .mfcc_ssm import MFCCSSMExtractor

EXTRACTOR_REGISTRY = {
    "mfcc": MFCCExtractor,
    "chroma_cqt": ChromaExtractor,
    "mfcc_ssm": MFCCSSMExtractor,
}
