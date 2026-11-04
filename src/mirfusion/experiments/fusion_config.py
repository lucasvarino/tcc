"""Configuração pequena e estrita para experimentos de fusão de scores."""

from copy import deepcopy
from itertools import product
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mirfusion.fusion import FUSION_REGISTRY, NORMALIZER_REGISTRY
from .fusion import FusionExperimentRunner
from .selection import GroupedFusionSelector


@dataclass(frozen=True)
class FusionExperimentConfig:
    experiment_id: str
    branches: tuple[str, ...]
    normalization: str
    strategy: str
    params: dict[str, Any]
    selection: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: Path) -> "FusionExperimentConfig":
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(document, dict) or not {"experiment_id", "branches", "normalization", "fusion"} <= set(document) <= {"experiment_id", "branches", "normalization", "fusion", "selection"}:
            raise ValueError("Configuração requer experiment_id, branches, normalization e fusion.")
        fusion = document["fusion"]
        if not isinstance(fusion, dict) or not {"strategy"} <= set(fusion) <= {"strategy", "params"}:
            raise ValueError("fusion requer strategy e params opcional.")
        if not isinstance(document["branches"], list):
            raise ValueError("branches deve ser uma lista.")
        config = cls(document["experiment_id"], tuple(document["branches"]), document["normalization"],
                     fusion["strategy"], deepcopy(fusion.get("params", {})), deepcopy(document.get("selection")))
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
        selector = None
        if self.selection is not None:
            selection = self.selection
            if not isinstance(selection, dict) or set(selection) != {"n_splits", "seed", "param_grid"}:
                raise ValueError("selection requer n_splits, seed e param_grid.")
            grid = selection["param_grid"]
            if (not isinstance(grid, dict) or not grid or any(not isinstance(k, str) or not k.strip() for k in grid)
                    or any(not isinstance(values, list) or not values for values in grid.values())):
                raise ValueError("param_grid requer listas não vazias por parâmetro.")
            candidates = []
            for values in product(*grid.values()):
                candidate = {**params, **dict(zip(grid, values))}
                def factory(candidate=deepcopy(candidate)):
                    return constructor(feature_order=self.branches, **deepcopy(candidate))
                try:
                    factory()
                except TypeError as error:
                    raise ValueError(f"Parâmetros inválidos para {self.strategy}: {error}") from error
                candidates.append((candidate, factory))
            selector = GroupedFusionSelector(candidates, selection["n_splits"], selection["seed"])
        return FusionExperimentRunner(self.branches, strategy_factory, NORMALIZER_REGISTRY[self.normalization], selector)
