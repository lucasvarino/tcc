"""Média aritmética e soma ponderada de scores nomeados."""

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path

import numpy as np

from mirfusion.domain.models.fusion import FusionInput
from .normalization import finite_score


def batch_values(feature_order: Sequence[str], scores: Mapping[str, np.ndarray]) -> list[np.ndarray]:
    if set(scores) != set(feature_order):
        raise ValueError("Inputs disponíveis divergem de feature_order.")
    raw=[np.asarray(scores[name]) for name in feature_order]
    if any(value.dtype.kind not in "iuf" for value in raw):
        raise ValueError("Scores devem ser números reais, sem booleanos ou complexos.")
    values = [value.astype(np.float64,copy=False) for value in raw]
    if any(value.shape != values[0].shape or not np.isfinite(value).all() for value in values):
        raise ValueError("Blocos de scores devem ter shapes idênticos e valores finitos.")
    return values


class MeanFusion:
    name = "mean"

    def __init__(self, feature_order: Sequence[str]) -> None:
        if isinstance(feature_order, (str, bytes)):
            raise ValueError("feature_order deve ser uma sequência de nomes.")
        self.feature_order = tuple(feature_order)
        if (not self.feature_order or any(not isinstance(key, str) or not key.strip() for key in self.feature_order)
                or len(set(self.feature_order)) != len(self.feature_order)):
            raise ValueError("feature_order deve conter nomes únicos não vazios.")

    def _values(self, input: FusionInput) -> list[float]:
        if set(input.scores) != set(self.feature_order):
            raise ValueError("Inputs disponíveis divergem de feature_order.")
        return [input.scores[key] for key in self.feature_order]

    def fit(self, inputs: Sequence[FusionInput], labels: np.ndarray) -> None:
        # Não aprende parâmetros; valida apenas o contrato de entrada.
        labels = np.asarray(labels)
        if labels.shape != (len(inputs),) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Labels devem ser binários e corresponder aos inputs.")
        for input in inputs:
            self._values(input)

    def fit_scores(self, scores: Mapping[str, np.ndarray], labels: np.ndarray) -> None:
        values=batch_values(self.feature_order,scores)
        labels=np.asarray(labels)
        if values[0].ndim!=1 or labels.shape!=values[0].shape or not np.isin(labels,[0,1]).all():
            raise ValueError("Treino em blocos requer vetores de scores e labels binários alinhados.")

    def predict_score(self, input: FusionInput) -> float:
        values = self._values(input)
        return finite_score(math.fsum(value / len(values) for value in values))

    def predict_scores(self, scores: Mapping[str, np.ndarray]) -> np.ndarray:
        values = batch_values(self.feature_order, scores)
        return sum(value / len(values) for value in values)

    def state(self) -> dict:
        return {"strategy": self.name, "feature_order": list(self.feature_order), "parameters": {}}

    def save(self, path: Path) -> None:
        with Path(path).open("x", encoding="utf-8") as output:
            json.dump(self.state(), output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")


class WeightedMeanFusion(MeanFusion):
    """Σ w_i s_i; pesos não negativos devem somar 1 (sem ajuste implícito)."""

    name = "weighted_mean"

    def __init__(self, feature_order: Sequence[str], weights: Mapping[str, float]) -> None:
        super().__init__(feature_order)
        if not isinstance(weights, Mapping) or set(weights) != set(self.feature_order):
            raise ValueError("Pesos devem corresponder exatamente a feature_order.")
        self._weights = {key: finite_score(weights[key]) for key in self.feature_order}
        if any(value < 0 for value in self._weights.values()) or not math.isclose(math.fsum(self._weights.values()), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Pesos devem ser não negativos e somar 1.")

    def predict_score(self, input: FusionInput) -> float:
        values = self._values(input)
        return finite_score(math.fsum(self._weights[key] * value for key, value in zip(self.feature_order, values)))

    def predict_scores(self, scores: Mapping[str, np.ndarray]) -> np.ndarray:
        values = batch_values(self.feature_order, scores)
        return sum(self._weights[key] * value for key, value in zip(self.feature_order, values))

    def state(self) -> dict:
        return {**super().state(), "parameters": {"weights": dict(self._weights)}}
