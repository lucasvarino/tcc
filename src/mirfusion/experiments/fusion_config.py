"""Configuração pequena e estrita para experimentos de fusão de scores."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mirfusion.fusion import FUSION_REGISTRY, NORMALIZER_REGISTRY
from .fusion import FusionExperimentRunner


@dataclass(frozen=True)
class FusionExperimentConfig:
    experiment_id: str
    branches: tuple[str, ...]
    normalization: str
    strategy: str
    params: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> "FusionExperimentConfig":
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(document, dict) or set(document) != {"experiment_id", "branches", "normalization", "fusion"}:
            raise ValueError("Configuração requer experiment_id, branches, normalization e fusion.")
        fusion = document["fusion"]
        if not isinstance(fusion, dict) or not {"strategy"} <= set(fusion) <= {"strategy", "params"}:
            raise ValueError("fusion requer strategy e params opcional.")
        if not isinstance(document["branches"], list):
            raise ValueError("branches deve ser uma lista.")
        config = cls(document["experiment_id"], tuple(document["branches"]), document["normalization"],
                     fusion["strategy"], deepcopy(fusion.get("params", {})))
        config.build()  # Falha antes de carregar Parquet ou iniciar cálculos.
        return config

    def build(self) -> FusionExperimentRunner:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id deve ser não vazio.")
        if not isinstance(self.strategy, str) or self.strategy not in FUSION_REGISTRY:
            raise ValueError(f"Estratégia de fusão desconhecida: {self.strategy}")
        if not isinstance(self.normalization, str) or self.normalization not in NORMALIZER_REGISTRY:
            raise ValueError(f"Normalização desconhecida: {self.normalization}")
        if not isinstance(self.params, dict):
            raise ValueError("params deve ser um mapeamento.")
        constructor = FUSION_REGISTRY[self.strategy]
        params = deepcopy(self.params)
        def strategy_factory():
            return constructor(feature_order=self.branches, **deepcopy(params))
        try:
            strategy_factory()
        except TypeError as error:
            raise ValueError(f"Parâmetros inválidos para {self.strategy}: {error}") from error
        return FusionExperimentRunner(self.branches, strategy_factory, NORMALIZER_REGISTRY[self.normalization])
