"""Registro explícito de representações disponíveis."""

from .beat_chroma import BeatChromaExtractor
from .chroma import ChromaExtractor
from .mfcc import MFCCExtractor
from .mfcc_ssm import MFCCSSMExtractor

EXTRACTOR_REGISTRY = {
    "beat_chroma_cqt": BeatChromaExtractor,
    "mfcc": MFCCExtractor,
    "chroma_cqt": ChromaExtractor,
    "mfcc_ssm": MFCCSSMExtractor,
}
