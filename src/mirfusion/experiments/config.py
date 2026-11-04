"""Configuração declarativa estrita do experimento completo.

Caminhos relativos são resolvidos contra o diretório do YAML, nunca o cwd.
A validação de nomes e parâmetros dos plugins pertence ao PipelineBuilder.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from mirfusion.preprocessing.experiment import PreprocessingConfig


class _UniqueKeyLoader(yaml.SafeLoader):
    """Evita que uma segunda chave YAML silenciosamente substitua a primeira."""


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    keys = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, (str, int, float, bool, type(None))):
            raise ValueError("Chaves YAML devem ser escalares.")
        if key in keys:
            raise ValueError(f"Chave YAML duplicada: {key}")
        keys.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_yaml(path: Path) -> Any:
    return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)


def mapping(value: Any, required: set[str], optional: set[str], context: str) -> dict:
    if not isinstance(value, dict) or not required <= set(value) <= required | optional:
        raise ValueError(f"{context}: campos obrigatórios {sorted(required)}, opcionais {sorted(optional)}.")
    return value


def text(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} deve ser texto não vazio.")
    return value


@dataclass(frozen=True)
class ComponentConfig:
    type: str
    params: dict[str, Any]

    @classmethod
    def parse(cls, value: Any, context: str) -> "ComponentConfig":
        value = mapping(value, {"type"}, {"params"}, context)
        params = value.get("params", {})
        if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
            raise ValueError(f"{context}.params deve ser um objeto com chaves textuais.")
        return cls(text(value["type"], context + ".type"), deepcopy(params))


@dataclass(frozen=True)
class BranchConfig:
    enabled: bool
    extractor: ComponentConfig | None
    matcher: ComponentConfig | None


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    dataset_name: str
    dataset_root: Path
    dataset_params: dict[str, Any]
    preprocessing: PreprocessingConfig
    representations: dict[str, BranchConfig]
    n_splits: int
    normalization: str
    fusion: dict[str, Any] | None
    evaluation_type: str
    metrics: tuple[str, ...]
    cache_dir: Path
    results_dir: Path
    max_cache_bytes: int
    max_works: int | None
    base_dir: Path

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        path = Path(path).resolve()
        return cls.from_dict(load_yaml(path), path.parent)

    @classmethod
    def from_dict(cls, document: dict, base_dir: Path) -> "ExperimentConfig":
        document = mapping(document, {"experiment", "dataset", "representations"},
                           {"preprocessing", "protocol", "score_processing", "fusion", "evaluation", "storage"}, "experiment config")
        experiment = mapping(document["experiment"], {"name"}, {"seed"}, "experiment")
        name = text(experiment["name"], "experiment.name")
        if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in name) or name in (".", ".."):
            raise ValueError("experiment.name deve conter somente letras ASCII, números, _, . ou -.")
        seed = experiment.get("seed", 42)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("experiment.seed deve ser inteiro entre 0 e 2**32-1.")
        dataset = mapping(document["dataset"], {"name", "root"}, {"params", "max_works"}, "dataset")
        params = dataset.get("params", {})
        if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
            raise ValueError("dataset.params deve ser um objeto com chaves textuais.")
        max_works = dataset.get("max_works")
        if max_works is not None and (type(max_works) is not int or max_works < 2):
            raise ValueError("dataset.max_works deve ser inteiro >= 2 ou null.")
        preprocessing = PreprocessingConfig(**mapping(document.get("preprocessing", {}), set(),
            {"mono", "normalize_amplitude", "sample_rate", "duration_seconds"}, "preprocessing"))
        branches = document["representations"]
        if not isinstance(branches, dict) or not branches:
            raise ValueError("representations deve conter branches nomeadas.")
        parsed = {}
        for branch_name, value in branches.items():
            text(branch_name, "branch name")
            if branch_name.startswith("fusion:"):
                raise ValueError("O prefixo fusion: é reservado.")
            value = mapping(value, set(), {"enabled", "extractor", "matcher"}, f"representations.{branch_name}")
            enabled = value.get("enabled", True)
            if type(enabled) is not bool:
                raise ValueError("enabled deve ser booleano.")
            if enabled and not {"extractor", "matcher"} <= set(value):
                raise ValueError("Branch ativa requer extractor e matcher.")
            parsed[branch_name] = BranchConfig(enabled,
                ComponentConfig.parse(value["extractor"], "extractor") if "extractor" in value else None,
                ComponentConfig.parse(value["matcher"], "matcher") if "matcher" in value else None)
        if not any(branch.enabled for branch in parsed.values()):
            raise ValueError("Ative ao menos uma representação.")
        protocol = mapping(document.get("protocol", {}), set(), {"type", "n_splits"}, "protocol")
        if protocol.get("type", "grouped_kfold") != "grouped_kfold":
            raise ValueError("Este runner requer protocol.type=grouped_kfold.")
        n_splits = protocol.get("n_splits", 5)
        if type(n_splits) is not int or n_splits < 2:
            raise ValueError("protocol.n_splits deve ser inteiro >= 2.")
        processing = mapping(document.get("score_processing", {}), set(), {"normalization"}, "score_processing")
        normalization = mapping(processing.get("normalization", {}), set(), {"type"}, "normalization").get("type", "standard")
        fusion = document.get("fusion")
        if fusion is not None:
            mapping(fusion, {"strategy"}, {"params", "selection"}, "fusion")
        evaluation = mapping(document.get("evaluation", {}), set(), {"type", "metrics"}, "evaluation")
        metrics = evaluation.get("metrics", ["map", "mrr", "recall_at_1", "recall_at_5", "recall_at_10"])
        if not isinstance(metrics, list) or not metrics or any(not isinstance(m, str) for m in metrics) or len(set(metrics)) != len(metrics):
            raise ValueError("evaluation.metrics deve ser lista não vazia de nomes únicos.")
        storage = mapping(document.get("storage", {}), set(), {"cache_dir", "results_dir", "max_cache_bytes"}, "storage")
        max_cache_bytes = storage.get("max_cache_bytes", 256 * 1024**2)
        if type(max_cache_bytes) is not int or max_cache_bytes < 1:
            raise ValueError("max_cache_bytes deve ser inteiro positivo.")
        base_dir = Path(base_dir).resolve()
        def path(value: Any, context: str) -> Path:
            return (base_dir / text(value, context)).resolve()
        return cls(name, seed, text(dataset["name"], "dataset.name"), path(dataset["root"], "dataset.root"),
                   deepcopy(params), preprocessing, parsed, n_splits, text(normalization, "normalization.type"),
                   deepcopy(fusion), text(evaluation.get("type", "retrieval"), "evaluation.type"), tuple(metrics),
                   path(storage.get("cache_dir", "artifacts/representations"), "cache_dir"),
                   path(storage.get("results_dir", "results"), "results_dir"), max_cache_bytes, max_works, base_dir)

    def to_dict(self) -> dict[str, Any]:
        return {"experiment": {"name": self.name, "seed": self.seed},
                "dataset": {"name": self.dataset_name, "root": str(self.dataset_root),
                            "params": deepcopy(self.dataset_params), "max_works": self.max_works},
                "preprocessing": asdict(self.preprocessing),
                "representations": {name: {"enabled": branch.enabled,
                    **({"extractor": asdict(branch.extractor)} if branch.extractor else {}),
                    **({"matcher": asdict(branch.matcher)} if branch.matcher else {})}
                    for name, branch in self.representations.items()},
                "protocol": {"type": "grouped_kfold", "n_splits": self.n_splits},
                "score_processing": {"normalization": {"type": self.normalization}}, "fusion": deepcopy(self.fusion),
                "evaluation": {"type": self.evaluation_type, "metrics": list(self.metrics)},
                "storage": {"cache_dir": str(self.cache_dir), "results_dir": str(self.results_dir),
                            "max_cache_bytes": self.max_cache_bytes}}
