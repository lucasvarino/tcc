"""Contratos de persistência independentes de formato e biblioteca."""

from pathlib import Path
from typing import Any, Protocol

from .execution import ScorePredictor
from mirfusion.domain.models.representation import RepresentationArtifact
from mirfusion.domain.models.evaluation import EvaluationReport
from mirfusion.domain.models.score_table import ScoreTable


class ScoreRepository(Protocol):
    def save(self, table: ScoreTable, path: Path) -> None: ...

    def load(self, path: Path) -> ScoreTable: ...


class EvaluationRepository(Protocol):
    def save(self, report: EvaluationReport, directory: Path, provenance: dict[str, Any]) -> None: ...


class RepresentationRepository(Protocol):
    def exists(self, key: str) -> bool: ...

    def save(self, key: str, artifact: RepresentationArtifact) -> None: ...

    def load(self, key: str) -> RepresentationArtifact: ...


class ModelRepository(Protocol):
    def save_fold(self, fold_id: str, state: dict[str, Any], directory: Path) -> Path: ...

    def load_fold(self, path: Path, available_features: list[str]) -> "ScorePredictor": ...


class ExperimentRepository(Protocol):
    def initialize(self, directory: Path, configuration: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]: ...

    def complete(self, directory: Path, metadata: dict[str, Any], representations: dict[str, Any]) -> None: ...

    def rollback(self, directory: Path) -> None: ...
