"""Família de experimentos sobre uma única tabela de scores brutos."""

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import sys
import logging
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from mirfusion.domain.models import FusionInput, ScoreTable
from mirfusion.domain.models.retrieval import RetrievalFold
from mirfusion.domain.protocols import Evaluator
from mirfusion.domain.protocols.repositories import ScoreRepository, ModelRepository, EvaluationRepository, ExperimentRepository
from mirfusion.ranking import RankingBuilder
from .ablation_config import AblationConfig
from .runner import ExperimentRunner


class AblationSource(Protocol):
    @property
    def folds(self) -> tuple[RetrievalFold, ...]: ...

    @property
    def manifest(self) -> dict[str, Any]: ...

    def materialize(self, directory: Path) -> ScoreTable: ...


class AblationReportRepository(Protocol):
    def save_plan(self, directory: Path, plan: dict[str, Any]) -> None: ...
    def save_condition(self, directory: Path, condition: dict[str, Any]) -> None: ...
    def save_summary(self, directory: Path, summaries: list[dict], folds: list[dict], queries: list[dict]) -> None: ...


@dataclass(frozen=True)
class TableAblationSource:
    table: ScoreTable
    provenance: dict[str, Any]

    @property
    def folds(self) -> tuple[RetrievalFold, ...]:
        return self.table.folds

    @property
    def manifest(self) -> dict[str, Any]:
        return {"source_experiment": self.table.experiment_id, "source": self.provenance,
                "source_metadata": self.table.metadata, "folds": [f.to_dict() for f in self.folds]}

    def materialize(self, directory: Path) -> ScoreTable:
        return self.table


@dataclass(frozen=True)
class ExperimentAblationSource:
    runner: ExperimentRunner
    score_repository: ScoreRepository
    provenance: dict[str, Any]

    @property
    def folds(self) -> tuple[RetrievalFold, ...]:
        return self.runner.pipeline.folds

    @property
    def manifest(self) -> dict[str, Any]:
        return {**self.runner.pipeline.manifest, "source": self.provenance,
                "source_configuration": self.runner.pipeline.configuration}

    def materialize(self, directory: Path) -> ScoreTable:
        result = self.runner.run(directory)
        return self.score_repository.load(result.score_artifact_path)


@dataclass(frozen=True)
class AblationResult:
    study_id: str
    output_directory: Path
    condition_count: int
    source_scores_path: Path
    summary_path: Path
    fold_metrics_path: Path
    query_metrics_path: Path


class AblationRunner:
    def __init__(self, config: AblationConfig, source: AblationSource, *, score_repository: ScoreRepository,
                 model_repository: ModelRepository, evaluation_repository: EvaluationRepository,
                 experiment_repository: ExperimentRepository, report_repository: AblationReportRepository,
                 evaluator: Evaluator, ranking_builder: RankingBuilder) -> None:
        self.config, self.source = config, source
        self.score_repository, self.model_repository = score_repository, model_repository
        self.evaluation_repository, self.experiment_repository = evaluation_repository, experiment_repository
        self.report_repository, self.evaluator, self.ranking_builder = report_repository, evaluator, ranking_builder
        self.conditions = config.plan()
        if not source.folds:
            raise ValueError("Ablação requer scores com folds agrupados de treino/teste; cross-list não contém treino.")
        # Valida todos os splits internos antes de extrair ou executar qualquer condição.
        for condition in self.conditions:
            if condition.strategy is not None:
                runner = condition.fusion_config(config.name).build()
                if runner.selector is not None:
                    for fold in source.folds:
                        runner.selector.folds(fold)

    def run(self, output_directory: Path | None = None) -> AblationResult:
        started = datetime.now(timezone.utc)
        study_id = f"{self.config.name}_{started.strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}"
        output = (Path(output_directory) if output_directory is not None else self.config.results_dir / study_id).resolve()
        provenance = self.experiment_repository.initialize(output, self.config.to_dict(), self.source.manifest)
        try:
            plan = {"study_id": study_id, "conditions": [c.to_dict() for c in self.conditions],
                    "folds": [fold.to_dict() for fold in self.source.folds],
                    "protocol": "shared_grouped_folds_queries_and_complete_galleries",
                    "selection": "all_predeclared_conditions_no_test_selection"}
            self.report_repository.save_plan(output, plan)
            logging.info("ablation_started id=%s conditions=%d", study_id, len(self.conditions))
            source = self.source.materialize(output / "source")
            self._validate_source(source)
            self.score_repository.save(source, output / "source_scores.parquet")
            summaries, fold_rows, query_rows = [], [], []
            for condition in self.conditions:
                condition_id = f"{study_id}:{condition.condition_id}"
                directory = output / "conditions" / condition.condition_id
                config = condition.to_dict()
                self.report_repository.save_condition(directory, config)
                if condition.strategy is None:
                    table = ScoreTable(condition_id, source.folds,
                        tuple(r for r in source.records if r.branch == condition.branches[0]),
                        {"source_experiment": source.experiment_id, "ablation_condition": config})
                    target_branch = condition.branches[0]
                else:
                    result = condition.fusion_config(condition_id).build().run(source, condition_id)
                    table = result.table
                    target_branch = "fusion:" + next(iter(result.models.values()))["fusion"]["strategy"]
                    for fold_id, state in result.models.items():
                        path = self.model_repository.save_fold(fold_id, state, directory / "models")
                        model = self.model_repository.load_fold(path, list(condition.branches))
                        for record in table.records:
                            if str(record.fold_id) == fold_id and record.branch == target_branch:
                                input = FusionInput(record.score.query_id, record.score.candidate_id,
                                                    record.score.metadata["raw_scores"])
                                if model.predict_score(input) != record.score.raw_score:
                                    raise RuntimeError("Modelo recarregado diverge da condição de ablação.")
                self.score_repository.save(table, directory / "scores.parquet")
                report = self.evaluator.evaluate(self.ranking_builder.build(table))
                self.evaluation_repository.save(report, directory / "evaluation", {"study_id": study_id, "condition": config})
                summary = next(s for s in report.summaries if s.branch == target_branch and s.split == "test")
                summaries.append({"condition_id": condition.condition_id, "branches": list(condition.branches),
                    "strategy": condition.strategy or "single", "parameters": condition.params,
                    "normalization": condition.normalization if condition.strategy else "raw", "selection": condition.selection,
                    "query_count": summary.query_count, "metrics": dict(summary.metrics),
                    "result_directory": str(directory.relative_to(output))})
                fold_rows.extend({"condition_id": condition.condition_id, "branch": target_branch, "fold_id": f.fold_id,
                    "query_count": f.query_count, **f.metrics} for f in report.folds if f.branch == target_branch and f.split == "test")
                query_rows.extend({"condition_id": condition.condition_id, "branch": target_branch, "fold_id": q.fold_id,
                    "query_id": q.query_id, "work_id": q.work_id, "gallery_size": q.gallery_size,
                    "relevant_count": q.relevant_count, **q.metrics} for q in report.queries if q.branch == target_branch and q.split == "test")
                logging.info("ablation_condition_completed condition=%s strategy=%s", condition.condition_id, condition.strategy or "single")
            self.report_repository.save_summary(output, summaries, fold_rows, query_rows)
            metadata = {**provenance, "study_id": study_id, "status": "completed", "started_at": started.isoformat(),
                        "completed_at": datetime.now(timezone.utc).isoformat(), "condition_count": len(self.conditions),
                        "source_experiment": source.experiment_id, "source_score_count": len(source.records),
                        "source_manifest": self.source.manifest,
                        "versions": {"python": sys.version, **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib", "pyarrow", "PyYAML")}}}
            self.experiment_repository.complete(output, metadata, {"source_scores": "source_scores.parquet",
                "extraction_run": "source" if self.config.source_type == "experiment" else None})
            return AblationResult(study_id, output, len(self.conditions), output / "source_scores.parquet",
                                  output / "summary.json", output / "fold_metrics.csv", output / "query_metrics.csv")
        except BaseException:
            self.experiment_repository.rollback(output)
            raise

    def _validate_source(self, table: ScoreTable) -> None:
        if table.cross_list is not None or table.folds != self.source.folds:
            raise ValueError("A fonte materializada diverge dos folds declarados no plano.")
        if {r.branch for r in table.records} != set(self.config.representations):
            raise ValueError("Scores da fonte não correspondem às representações do estudo.")
        if any(r.score.representation == "score_fusion" for r in table.records):
            raise ValueError("Ablação requer scores brutos de componentes fixos, sem fusão previamente ajustada.")
