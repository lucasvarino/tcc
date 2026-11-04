"""Interfaces dos componentes intercambiáveis do domínio."""

from .evaluator import Evaluator
from .extractor import RepresentationExtractor
from .matcher import Matcher
from .repositories import EvaluationRepository, RepresentationRepository, ScoreRepository

__all__ = ["RepresentationRepository", "EvaluationRepository", "Evaluator", "Matcher", "RepresentationExtractor", "ScoreRepository"]
