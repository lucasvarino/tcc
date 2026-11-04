"""Recarga de fusões com validação explícita das features disponíveis."""

from collections.abc import Sequence
import json
import joblib
from pathlib import Path

from mirfusion.domain.protocols import FusionStrategy
from mirfusion.domain.models import FusionInput
from .normalization import ScoreNormalizer
from .registry import FUSION_REGISTRY


def _restore_strategy(state: dict, available_features: Sequence[str]) -> FusionStrategy:
    if not isinstance(state, dict) or not {"strategy", "feature_order", "parameters"} <= set(state):
        raise ValueError("Estado de fusão inválido.")
    features = state["feature_order"]
    if (not isinstance(features, list) or len(set(available_features)) != len(available_features)
            or set(features) != set(available_features)):
        raise ValueError("Features disponíveis divergem de feature_order do modelo salvo.")
    if state["strategy"] not in FUSION_REGISTRY or not isinstance(state["parameters"], dict):
        raise ValueError("Estratégia ou parâmetros inválidos.")
    constructor = FUSION_REGISTRY[state["strategy"]]
    restore = getattr(constructor, "from_state", None)
    if restore is not None:
        return restore(state)
    if set(state) != {"strategy", "feature_order", "parameters"}:
        raise ValueError("Estado de fusão inválido.")
    return constructor(feature_order=features, **state["parameters"])


def load_fusion(path: Path, available_features: Sequence[str]) -> FusionStrategy:
    return _restore_strategy(_read_state(path), available_features)


class FittedScoreFusion:
    """Modelo de um fold: scores brutos → transformação salva → fusão."""

    def __init__(self, strategy: FusionStrategy, normalizers: dict[str, ScoreNormalizer]) -> None:
        self.strategy, self.normalizers = strategy, dict(normalizers)

    def predict_score(self, input: FusionInput) -> float:
        if set(input.scores) != set(self.normalizers):
            raise ValueError("Inputs disponíveis divergem do modelo salvo.")
        normalized = FusionInput(input.query_id, input.candidate_id,
                                 {name: normalizer.transform(input.scores[name]) for name, normalizer in self.normalizers.items()})
        return self.strategy.predict_score(normalized)


def load_fold_model(path: Path, available_features: Sequence[str]) -> FittedScoreFusion:
    state = _read_state(path)
    strategy = _restore_strategy(state["fusion"], available_features)
    if set(state["normalizers"]) != set(state["fusion"]["feature_order"]):
        raise ValueError("Normalizadores divergem das features do modelo salvo.")
    return FittedScoreFusion(strategy, {name: ScoreNormalizer.from_state(value) for name, value in state["normalizers"].items()})


def _read_state(path: Path) -> dict:
    if Path(path).suffix == ".joblib":
        return joblib.load(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))
