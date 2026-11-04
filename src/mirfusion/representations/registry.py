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


# Construtores de configurações ficam junto ao registro, fora do runner.
from .beat_chroma.config import BeatChromaConfig
from .chroma.config import ChromaConfig
from .mfcc.config import MFCCConfig
from .mfcc_ssm.config import MFCCSSMConfig


def _beat_chroma_config(**params) -> BeatChromaConfig:
    if "chroma" in params:
        if not isinstance(params["chroma"], dict):
            raise ValueError("beat_chroma.params.chroma deve ser um objeto.")
        params["chroma"] = ChromaConfig(**params["chroma"])
    return BeatChromaConfig(**params)


EXTRACTOR_CONFIG_REGISTRY = {
    "beat_chroma_cqt": _beat_chroma_config,
    "mfcc": MFCCConfig,
    "chroma_cqt": ChromaConfig,
    "mfcc_ssm": MFCCSSMConfig,
}
