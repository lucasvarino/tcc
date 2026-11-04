"""Fábricas explícitas; o executor depende somente dos contratos."""

from .mean import MeanFusion, WeightedMeanFusion
from .normalization import ScoreNormalizer

FUSION_REGISTRY = {"mean": MeanFusion, "weighted_mean": WeightedMeanFusion}
NORMALIZER_REGISTRY = {name: (lambda method=name: ScoreNormalizer(method))
                       for name in ("identity", "standard", "minmax")}
