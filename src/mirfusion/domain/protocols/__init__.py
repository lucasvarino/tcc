"""Interfaces dos componentes intercambiáveis do domínio."""

from .evaluator import Evaluator
from .fusion import FusionStrategy, ScoreTransformer
from .extractor import RepresentationExtractor
from .matcher import Matcher
from .repositories import EvaluationRepository, RepresentationRepository, ScoreRepository

__all__ = ["FusionStrategy", "ScoreTransformer", "RepresentationRepository", "EvaluationRepository", "Evaluator", "Matcher", "RepresentationExtractor", "ScoreRepository"]
