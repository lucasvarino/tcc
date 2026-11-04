"""Resultados de avaliação por query, fold e branch."""

from dataclasses import dataclass
from typing import Any

from .ranking import QueryRanking


@dataclass(frozen=True)
class QueryEvaluation:
    fold_id: int
    split: str
    branch: str
    query_id: str
    work_id: str
    gallery_size: int
    relevant_count: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class MetricSummary:
    branch: str
    split: str
    query_count: int
    metrics: dict[str, float]
    fold_id: int | None = None


@dataclass(frozen=True)
class EvaluationReport:
    experiment_id: str
    rankings: tuple[QueryRanking, ...]
    queries: tuple[QueryEvaluation, ...]
    folds: tuple[MetricSummary, ...]
    summaries: tuple[MetricSummary, ...]
    metadata: dict[str, Any]
