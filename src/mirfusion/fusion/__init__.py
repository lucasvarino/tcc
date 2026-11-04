"""Transformação e fusão de scores, sem dependência de extratores."""

from .logistic_regression import LogisticRegressionFusion
from .mean import MeanFusion, WeightedMeanFusion
from .normalization import ScoreNormalizer
from .registry import FUSION_REGISTRY, NORMALIZER_REGISTRY
from .persistence import FittedScoreFusion, load_fold_model, load_fusion

__all__ = ["LogisticRegressionFusion", "MeanFusion", "WeightedMeanFusion", "ScoreNormalizer", "FUSION_REGISTRY", "NORMALIZER_REGISTRY",
           "FittedScoreFusion", "load_fold_model", "load_fusion"]
