"""Plano de ablação determinístico, validado antes da obtenção dos scores."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any
import math

from mirfusion.fusion.registry import NORMALIZER_REGISTRY
from mirfusion.orchestration.checkpoints import digest
from .config import load_yaml, mapping, text
from .fusion_config import FusionExperimentConfig


@dataclass(frozen=True)
class AblationCondition:
    condition_id: str
    branches: tuple[str, ...]
    strategy: str | None
    params: dict[str, Any]
    selection: dict[str, Any] | None
    normalization: str

    def fusion_config(self, experiment_id: str) -> FusionExperimentConfig:
        if self.strategy is None:
            raise ValueError("Baseline individual não requer fusão.")
        return FusionExperimentConfig(experiment_id, self.branches, self.normalization,
                                      self.strategy, deepcopy(self.params), deepcopy(self.selection))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "branches": list(self.branches)}


@dataclass(frozen=True)
class AblationConfig:
    name: str
    source_type: str
    source_path: Path
    representations: tuple[str, ...]
    min_size: int
    max_size: int
    strategies: tuple[dict[str, Any], ...]
    normalization: str
    metrics: tuple[str, ...]
    results_dir: Path

    @classmethod
    def load(cls, path: Path) -> "AblationConfig":
        path = Path(path).resolve()
        return cls.from_dict(load_yaml(path), path.parent)

    @classmethod
    def from_dict(cls, document: dict, base_dir: Path) -> "AblationConfig":
        document = mapping(document, {"study", "source", "ablation"},
                           {"score_processing", "evaluation", "storage"}, "ablation config")
        study = mapping(document["study"], {"name"}, set(), "study")
        name = text(study["name"], "study.name")
        if name in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in name):
            raise ValueError("study.name deve conter somente letras ASCII, números, _, . ou -.")
        source = document["source"]
        if not isinstance(source, dict) or len(source) != 1 or not set(source) <= {"scores", "experiment"}:
            raise ValueError("source requer exatamente um campo: scores ou experiment.")
        source_type, source_path = next(iter(source.items()))
        base_dir = Path(base_dir).resolve()
        source_path = (base_dir / text(source_path, "source path")).resolve()
        ablation = mapping(document["ablation"], {"representations", "fusion_strategies"}, {"combinations"}, "ablation")
        representations = ablation["representations"]
        if (not isinstance(representations, list) or not representations
                or any(not isinstance(r, str) or not r.strip() or r.startswith("fusion:") for r in representations)
                or len(set(representations)) != len(representations)):
            raise ValueError("representations requer nomes únicos de branches brutas.")
        sizes = mapping(ablation.get("combinations", {}), set(), {"min_size", "max_size"}, "combinations")
        low, high = sizes.get("min_size", 1), sizes.get("max_size", len(representations))
        if type(low) is not int or type(high) is not int or not 1 <= low <= high <= len(representations):
            raise ValueError("Requer 1 <= min_size <= max_size <= número de representações.")
        strategies = ablation["fusion_strategies"]
        if not isinstance(strategies, list) or (high >= 2 and not strategies):
            raise ValueError("fusion_strategies deve ser lista; combinações múltiplas requerem fusões.")
        parsed = []
        for strategy in strategies:
            if isinstance(strategy, str):
                strategy = {"strategy": strategy}
            strategy = mapping(strategy, {"strategy"}, {"params", "selection", "subset_weights"}, "fusion strategy")
            text(strategy["strategy"], "strategy")
            if not isinstance(strategy.get("params", {}), dict):
                raise ValueError("strategy.params deve ser um objeto.")
            weights = strategy.get("subset_weights")
            if "subset_weights" in strategy:
                if not isinstance(weights, dict) or set(weights) != set(representations):
                    raise ValueError("subset_weights requer um peso para cada representação selecionada.")
                if "weights" in strategy.get("params", {}):
                    raise ValueError("Use subset_weights ou params.weights, sem combinar os dois.")
                if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0 for w in weights.values()):
                    raise ValueError("subset_weights devem ser finitos e não negativos.")
            parsed.append(deepcopy(strategy))
        if len({digest(s) for s in parsed}) != len(parsed):
            raise ValueError("Estratégias de fusão duplicadas no plano.")
        processing = mapping(document.get("score_processing", {}), set(), {"normalization"}, "score_processing")
        normalization = mapping(processing.get("normalization", {}), set(), {"type"}, "normalization").get("type", "standard")
        if not isinstance(normalization, str) or normalization not in NORMALIZER_REGISTRY:
            raise ValueError(f"Normalização desconhecida: {normalization}")
        evaluation = mapping(document.get("evaluation", {}), set(), {"metrics"}, "evaluation")
        metrics = evaluation.get("metrics", ["map", "mrr", "recall_at_1", "recall_at_5", "recall_at_10"])
        if (not isinstance(metrics, list) or not metrics or any(not isinstance(m, str) for m in metrics)
                or len(set(metrics)) != len(metrics)):
            raise ValueError("evaluation.metrics requer lista não vazia de nomes únicos.")
        storage = mapping(document.get("storage", {}), set(), {"results_dir"}, "storage")
        result = cls(name, source_type, source_path, tuple(representations), low, high, tuple(parsed), normalization,
                     tuple(metrics), (base_dir / text(storage.get("results_dir", "results"), "results_dir")).resolve())
        result.plan()  # Inclui validação dos parâmetros de todas as condições.
        return result

    def plan(self) -> tuple[AblationCondition, ...]:
        conditions, seen = [], set()
        # Valida estratégias declaradas mesmo quando o estudo contém só baselines.
        for spec in self.strategies:
            params = self._params(spec, self.representations)
            FusionExperimentConfig(self.name, self.representations, self.normalization, spec["strategy"],
                                   params, spec.get("selection")).build()
        for size in range(self.min_size, self.max_size + 1):
            for subset in combinations(self.representations, size):
                for spec in ([None] if size == 1 else self.strategies):
                    condition = AblationCondition("", subset, spec["strategy"] if spec else None,
                        self._params(spec, subset) if spec else {}, deepcopy(spec.get("selection")) if spec else None,
                        self.normalization if spec else "raw")
                    fingerprint = digest(condition.to_dict())
                    if fingerprint in seen:
                        raise ValueError("Configurações geram condições de ablação idênticas.")
                    seen.add(fingerprint)
                    condition = AblationCondition(f"condition_{len(conditions) + 1:03d}_{fingerprint[:10]}",
                        condition.branches, condition.strategy, condition.params, condition.selection, condition.normalization)
                    if spec is not None:
                        condition.fusion_config(self.name).build()
                    conditions.append(condition)
        return tuple(conditions)

    @staticmethod
    def _params(spec: dict, subset: tuple[str, ...]) -> dict:
        params = deepcopy(spec.get("params", {}))
        if "subset_weights" in spec:
            weights = spec["subset_weights"]
            # Escala primeiro para evitar overflow em pesos relativos grandes.
            scale = max(weights[name] for name in subset)
            if scale == 0:
                raise ValueError("Uma combinação possui soma de pesos zero.")
            total = math.fsum(weights[name] / scale for name in subset)
            params["weights"] = {name: weights[name] / scale / total for name in subset}
        return params

    def to_dict(self) -> dict[str, Any]:
        return {"study": {"name": self.name}, "source": {self.source_type: str(self.source_path)},
                "ablation": {"representations": list(self.representations),
                             "combinations": {"min_size": self.min_size, "max_size": self.max_size},
                             "fusion_strategies": deepcopy(list(self.strategies))},
                "score_processing": {"normalization": {"type": self.normalization}},
                "evaluation": {"metrics": list(self.metrics)}, "storage": {"results_dir": str(self.results_dir)}}
