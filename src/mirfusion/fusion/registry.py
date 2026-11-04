"""Fábricas explícitas; o executor depende somente dos contratos."""

from .logistic_regression import LogisticRegressionFusion
from .mean import MeanFusion, WeightedMeanFusion
from .normalization import ScoreNormalizer

FUSION_REGISTRY = {"mean": MeanFusion, "weighted_mean": WeightedMeanFusion, "logistic_regression": LogisticRegressionFusion}
NORMALIZER_REGISTRY = {name: (lambda method=name: ScoreNormalizer(method))
                       for name in ("identity", "standard", "minmax")}
