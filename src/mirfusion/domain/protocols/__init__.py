"""Interfaces dos componentes intercambiáveis do domínio."""

from .evaluator import Evaluator
from .fusion import FusionStrategy, ScoreTransformer
from .extractor import RepresentationExtractor
from .matcher import Matcher
from .execution import AudioReader, AudioProcessor, ScorePredictor
from .repositories import EvaluationRepository, RepresentationRepository, ScoreRepository, ModelRepository, ExperimentRepository

__all__ = ["AudioReader", "AudioProcessor", "ScorePredictor", "ModelRepository", "ExperimentRepository", "FusionStrategy", "ScoreTransformer", "RepresentationRepository", "EvaluationRepository", "Evaluator", "Matcher", "RepresentationExtractor", "ScoreRepository"]
