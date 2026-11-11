"""Normalização por branch; toda saída usa maior = melhor.

Distâncias são orientadas por negação antes do ajuste. MinMax não recorta
valores fora da faixa de treino. Branch constante em treino produz zero.
"""

from collections.abc import Sequence
import math
from numbers import Real
from typing import Any

import numpy as np


def finite_score(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Score deve ser real finito.")
    return float(value)


class ScoreNormalizer:
    def __init__(self, method: str = "standard") -> None:
        if method not in ("identity", "standard", "minmax"):
            raise ValueError(f"Normalização desconhecida: {method}")
        self.method = method
        self._state: dict[str, Any] | None = None

    def fit(self, scores: Sequence[float], *, higher_is_better: bool) -> None:
        if type(higher_is_better) is not bool:
            raise ValueError("higher_is_better deve ser booleano.")
        values = np.array([finite_score(score) for score in scores], dtype=np.float64)
        if not len(values):
            raise ValueError("Normalização requer scores de treino.")
        direction = 1.0 if higher_is_better else -1.0
        values *= direction
        with np.errstate(over="ignore", invalid="ignore"):
            offset = float(values.mean()) if self.method == "standard" else float(values.min()) if self.method == "minmax" else 0.0
            scale = float(values.std()) if self.method == "standard" else float(values.max() - values.min()) if self.method == "minmax" else 1.0
        if not math.isfinite(offset) or not math.isfinite(scale):
            raise ValueError("Escala de treino excede a precisão numérica.")
        self._state = {"method": self.method, "direction": direction, "offset": offset,
                       "scale": scale, "training_count": len(values), "constant": scale == 0.0}

    def transform(self, score: float) -> float:
        if self._state is None:
            raise ValueError("Normalizador ainda não ajustado.")
        value = finite_score(score)
        state = self._state
        if state["constant"]:
            return 0.0
        return finite_score((state["direction"] * value - state["offset"]) / state["scale"])

    def state(self) -> dict[str, Any]:
        if self._state is None:
            raise ValueError("Normalizador ainda não ajustado.")
        return dict(self._state)

    def transform_scores(self, scores: np.ndarray) -> np.ndarray:
        if self._state is None:
            raise ValueError("Normalizador ainda não ajustado.")
        values = np.asarray(scores)
        if values.dtype.kind not in "iuf":
            raise ValueError("Scores devem ser números reais.")
        values=values.astype(np.float64,copy=False)
        if not np.isfinite(values).all():
            raise ValueError("Scores devem ser finitos.")
        state = self._state
        if state["constant"]:
            return np.zeros_like(values)
        return (state["direction"] * values - state["offset"]) / state["scale"]

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "ScoreNormalizer":
        if set(state) != {"method", "direction", "offset", "scale", "training_count", "constant"}:
            raise ValueError("Estado de normalização inválido.")
        result = cls(state["method"])
        for key in ("direction", "offset", "scale"):
            finite_score(state[key])
        if (state["direction"] not in (-1.0, 1.0) or state["scale"] < 0
                or type(state["constant"]) is not bool or state["constant"] != (state["scale"] == 0)
                or type(state["training_count"]) is not int or state["training_count"] < 1):
            raise ValueError("Parâmetros de normalização inválidos.")
        result._state = dict(state)
        return result
