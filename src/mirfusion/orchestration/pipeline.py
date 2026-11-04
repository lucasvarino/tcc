"""Plano de execução com dependências explícitas e componentes injetados."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mirfusion.domain.models import RepresentationArtifact, Track
from mirfusion.domain.models.retrieval import RetrievalFold
from mirfusion.domain.protocols import RepresentationExtractor, Matcher, Evaluator
from mirfusion.domain.protocols.execution import AudioReader, AudioProcessor
from mirfusion.domain.protocols.repositories import (
    RepresentationRepository, ScoreRepository, EvaluationRepository, ModelRepository, ExperimentRepository,
)
from mirfusion.experiments.fusion import FusionExperimentRunner
from mirfusion.experiments.scores import ScoreDatasetBuilder
from mirfusion.ranking import RankingBuilder


@dataclass(frozen=True)
class RepresentationBranch:
    name: str
    extractor: RepresentationExtractor
    matcher: Matcher
    extraction_signature: dict[str, Any]
    matcher_parameters: dict[str, Any]


@dataclass(frozen=True)
class ExperimentPipeline:
    name: str
    configuration: dict[str, Any]
    tracks: tuple[Track, ...]
    folds: tuple[RetrievalFold, ...]
    manifest: dict[str, Any]
    branches: tuple[RepresentationBranch, ...]
    audio_reader: AudioReader
    audio_fingerprint: Callable[[Track], str]
    preprocessor: AudioProcessor
    representation_repository: RepresentationRepository
    representation_mapping: Callable[[dict[str, str]], Mapping[str, RepresentationArtifact]]
    score_repository: ScoreRepository
    evaluation_repository: EvaluationRepository
    model_repository: ModelRepository
    experiment_repository: ExperimentRepository
    score_builder: ScoreDatasetBuilder
    ranking_builder: RankingBuilder
    evaluator: Evaluator
    fusion: FusionExperimentRunner | None
    results_dir: Path
    versions: dict[str, str]

    @property
    def dependencies(self) -> dict[str, list[str]]:
        stages = {"preprocessing": [], **{f"extract:{branch.name}": ["preprocessing"] for branch in self.branches},
                  **{f"match:{branch.name}": [f"extract:{branch.name}"] for branch in self.branches}}
        upstream = [f"match:{branch.name}" for branch in self.branches]
        if self.fusion is not None:
            stages["fusion"] = upstream
            upstream = ["fusion"]
        return {**stages, "ranking": upstream, "evaluation": ["ranking"]}
