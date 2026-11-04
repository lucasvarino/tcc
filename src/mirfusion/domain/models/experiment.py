"""Resultado navegável de uma execução completa, sem dependências de infraestrutura."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentResult:
    experiment_id: str
    metrics: dict[str, dict[str, float]]
    config: dict[str, Any]
    output_directory: Path
    score_artifact_path: Path
    ranking_artifact_path: Path
    model_artifact_path: Path | None
