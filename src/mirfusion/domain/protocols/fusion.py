"""Contratos para combinação de scores e transformação treinável."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mirfusion.domain.models.fusion import FusionInput


class ScoreTransformer(Protocol):
    def fit(self, scores: Sequence[float], *, higher_is_better: bool) -> None: ...

    def transform(self, score: float) -> float: ...

    def state(self) -> dict[str, Any]: ...


class FusionStrategy(Protocol):
    @property
    def name(self) -> str: ...

    def fit(self, inputs: Sequence[FusionInput], labels: np.ndarray) -> None: ...

    def predict_score(self, input: FusionInput) -> float: ...

    def save(self, path: Path) -> None: ...

    def state(self) -> dict[str, Any]: ...
