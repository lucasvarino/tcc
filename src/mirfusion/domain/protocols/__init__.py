"""Interfaces dos componentes intercambiáveis do domínio."""

from .extractor import RepresentationExtractor
from .matcher import Matcher

__all__ = ["Matcher", "RepresentationExtractor"]
