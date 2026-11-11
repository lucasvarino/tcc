"""Composition root: resolve registros e parâmetros antes de ler qualquer áudio."""

from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
import inspect
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from mirfusion.datasets.registry import DATASET_REGISTRY
from mirfusion.evaluation.registry import EVALUATOR_REGISTRY
from mirfusion.fusion.registry import NORMALIZER_REGISTRY
from mirfusion.matching.registry import MATCHER_REGISTRY, MATCHER_CONFIG_REGISTRY
from mirfusion.orchestration.checkpoints import digest, file_hash
from mirfusion.orchestration.runtime import runtime_root, package_directory
from mirfusion.orchestration.pipeline import ExperimentPipeline, RepresentationBranch
from mirfusion.preprocessing import AudioLoader
from mirfusion.preprocessing.experiment import ExperimentPreprocessor
from mirfusion.ranking import RankingBuilder
from mirfusion.representations.registry import EXTRACTOR_REGISTRY, EXTRACTOR_CONFIG_REGISTRY
from mirfusion.storage import NumpyRepresentationRepository, CachedRepresentationMapping, ParquetScoreRepository, FilesystemEvaluationRepository
from mirfusion.storage.model_repository import FilesystemModelRepository
from mirfusion.storage.experiment_repository import FilesystemExperimentRepository

from .config import ComponentConfig, ExperimentConfig
from .fusion_config import FusionExperimentConfig
from .scores import ScoreDatasetBuilder
from .splitting import grouped_kfold

if TYPE_CHECKING:
    from .runner import ExperimentRunner


def _component(spec: ComponentConfig, implementations: dict, configurations: dict,
               context: str, base_dir: Path) -> tuple[Any, dict[str, Any]]:
    if spec.type not in implementations or spec.type not in configurations:
        raise ValueError(f"{context} desconhecido: {spec.type}")
    try:
        config = configurations[spec.type](**deepcopy(spec.params))
        resolve = getattr(config, "resolve", None)
        if resolve is not None:
            config = resolve(base_dir)
        return implementations[spec.type](config), asdict(config)
    except TypeError as error:
        raise ValueError(f"Parâmetros inválidos para {context} {spec.type}: {error}") from error


class PipelineBuilder:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = deepcopy(config)

    def build(self) -> "ExperimentRunner":
        from .runner import ExperimentRunner
        config = self.config
        project = runtime_root()
        package = package_directory()
        versions = {name: version(name) for name in ("numpy", "scipy", "librosa", "numba", "soundfile", "pyarrow", "PyYAML", "scikit-learn", "joblib")}
        versions["python"] = sys.version
        if config.dataset_name not in DATASET_REGISTRY:
            raise ValueError(f"Dataset desconhecido: {config.dataset_name}")
        if config.normalization not in NORMALIZER_REGISTRY:
            raise ValueError(f"Normalização desconhecida: {config.normalization}")
        if config.evaluation_type not in EVALUATOR_REGISTRY:
            raise ValueError(f"Avaliador desconhecido: {config.evaluation_type}")
        evaluator = EVALUATOR_REGISTRY[config.evaluation_type](metrics=config.metrics)
        # Somente código de representações/preprocessing invalida o cache de features.
        feature_sources = [*sorted((package / "representations").rglob("*.py")),
                           *sorted((package / "preprocessing").rglob("*.py")),
                           package / "domain/models/audio.py", package / "domain/models/representation.py"]
        feature_code_hash = digest({str(p.relative_to(project)): file_hash(p) for p in feature_sources})
        feature_versions = {name: versions[name] for name in ("numpy", "scipy", "librosa", "numba", "soundfile", "python")}
        branches = []
        configuration = config.to_dict()
        for name, branch in config.representations.items():
            if not branch.enabled:
                continue
            extractor, params = _component(branch.extractor, EXTRACTOR_REGISTRY, EXTRACTOR_CONFIG_REGISTRY, "extractor", config.base_dir)
            matcher, matcher_params = _component(branch.matcher, MATCHER_REGISTRY, MATCHER_CONFIG_REGISTRY, "matcher", config.base_dir)
            configuration["representations"][name]["extractor"]["params"] = deepcopy(params)
            configuration["representations"][name]["matcher"]["params"] = deepcopy(matcher_params)
            source = inspect.getsourcefile(type(extractor))
            signature = {"type": branch.extractor.type, "name": extractor.name, "version": extractor.version,
                         "parameters": params, "preprocessing": asdict(config.preprocessing),
                         "implementation": f"{type(extractor).__module__}.{type(extractor).__qualname__}",
                         "implementation_sha256": file_hash(Path(source)) if source else None,
                         "feature_code_sha256": feature_code_hash, "versions": feature_versions}
            provenance = getattr(extractor, "provenance", None)
            if provenance is not None:
                signature["resources"] = deepcopy(provenance)
            # Também valida strings/valores JSON antes de construir o dataset.
            digest(signature)
            branches.append(RepresentationBranch(name, extractor, matcher, signature, matcher_params))
        fusion = None
        if config.fusion is not None:
            fusion_config = config.fusion
            fusion = FusionExperimentConfig(config.name, tuple(b.name for b in branches), config.normalization,
                fusion_config["strategy"], deepcopy(fusion_config.get("params", {})),
                deepcopy(fusion_config.get("selection"))).build()
        dataset = DATASET_REGISTRY[config.dataset_name](config.dataset_root, deepcopy(config.dataset_params), config.base_dir)
        all_tracks = tuple(dataset.tracks())
        works = sorted({t.work_id for t in all_tracks})
        if config.max_works is not None and config.max_works > len(works):
            raise ValueError("dataset.max_works excede o total de obras.")
        selected = set(works[:config.max_works])
        tracks = tuple(sorted((t for t in all_tracks if t.work_id in selected), key=lambda t: t.track_id))
        folds = grouped_kfold(tracks, config.n_splits, config.seed)
        if fusion is not None and fusion.selector is not None:
            for fold in folds:
                fusion.selector.folds(fold)
        # Todos os arquivos são identificados antes de qualquer extração.
        track_manifest = [{"track_id": t.track_id, "work_id": t.work_id,
                           "path": t.path.resolve().relative_to(config.dataset_root).as_posix(),
                           "checksum": file_hash(t.path), "metadata": deepcopy(t.metadata)} for t in tracks]
        source_metadata = deepcopy(getattr(dataset, "manifest_metadata", {}))
        manifest = {**source_metadata, "dataset": config.dataset_name,
                    "dataset_root": str(config.dataset_root), "tracks": track_manifest,
                    "exclusions": [*source_metadata.get("exclusions", []),
                        *[{"track_id": t.track_id, "work_id": t.work_id, "reason": "outside_selected_works"}
                          for t in all_tracks if t.work_id not in selected]],
                    "folds": [fold.to_dict() for fold in folds],
                    "purpose": "integration_smoke" if config.max_works is not None or config.preprocessing.duration_seconds is not None else "grouped_evaluation",
                    "full_audio": config.preprocessing.duration_seconds is None,
                    "protocol": "grouped_kfold", "source_audio_limitations": source_metadata.get("source_audio_limitations")}
        configuration["dataset"]["params"] = deepcopy(getattr(dataset, "resolved_params", config.dataset_params))
        repository = NumpyRepresentationRepository(config.cache_dir)
        pipeline = ExperimentPipeline(
            name=config.name, configuration=configuration, tracks=tracks, folds=folds, manifest=manifest,
            branches=tuple(branches), audio_reader=AudioLoader(), audio_fingerprint=lambda track: file_hash(track.path),
            preprocessor=ExperimentPreprocessor(**asdict(config.preprocessing)), representation_repository=repository,
            representation_mapping=lambda keys: CachedRepresentationMapping(keys, repository, config.max_cache_bytes),
            score_repository=ParquetScoreRepository(), evaluation_repository=FilesystemEvaluationRepository(),
            model_repository=FilesystemModelRepository(), experiment_repository=FilesystemExperimentRepository(project),
            score_builder=ScoreDatasetBuilder(), ranking_builder=RankingBuilder(), evaluator=evaluator,
            fusion=fusion, results_dir=config.results_dir, versions=versions)
        return ExperimentRunner(pipeline)
