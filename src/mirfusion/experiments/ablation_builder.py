"""Composição de fontes de scores e serviços de ablação."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile

from mirfusion.domain.models import ScoreTable
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.orchestration.checkpoints import file_hash
from mirfusion.orchestration.runtime import runtime_root
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import ParquetScoreRepository, FilesystemEvaluationRepository
from mirfusion.storage.ablation_repository import FilesystemAblationReportRepository
from mirfusion.storage.experiment_repository import FilesystemExperimentRepository
from mirfusion.storage.model_repository import FilesystemModelRepository
from .ablation import AblationRunner, TableAblationSource, ExperimentAblationSource
from .ablation_config import AblationConfig
from .builder import PipelineBuilder
from .config import ExperimentConfig


class AblationBuilder:
    def __init__(self, config: AblationConfig) -> None:
        self.config = deepcopy(config)

    def build(self) -> AblationRunner:
        config = self.config
        config.plan()
        evaluator = RetrievalEvaluator(metrics=config.metrics)
        repository = ParquetScoreRepository()
        if config.source_type == "scores":
            # Hash e leitura sobre o mesmo snapshot; não depende de mutações futuras da origem.
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = Path(temporary) / "scores.parquet"
                shutil.copyfile(config.source_path, snapshot)
                checksum = file_hash(snapshot)
                original = repository.load(snapshot)
            available = {r.branch for r in original.records}
            if not set(config.representations) <= available:
                raise ValueError(f"Branches ausentes na fonte: {sorted(set(config.representations) - available)}")
            table = ScoreTable(original.experiment_id, original.folds,
                tuple(r for r in original.records if r.branch in config.representations), original.metadata, original.cross_list)
            if any(r.score.representation == "score_fusion" for r in table.records):
                raise ValueError("Ablação requer scores brutos de componentes fixos.")
            source = TableAblationSource(table, {"path": str(config.source_path), "sha256": checksum})
        elif config.source_type == "experiment":
            experiment = ExperimentConfig.load(config.source_path)
            if not set(config.representations) <= {name for name, branch in experiment.representations.items() if branch.enabled}:
                raise ValueError("As representações do estudo devem estar ativas no experimento-base.")
            selected = {name: replace(branch, enabled=name in config.representations)
                        for name, branch in experiment.representations.items()}
            # Extração/matching da união acontece uma vez; fusões são executadas pelo estudo.
            experiment = replace(experiment, representations=selected, fusion=None)
            runner = PipelineBuilder(experiment).build()
            source = ExperimentAblationSource(runner, repository, {"path": str(config.source_path),
                "effective_configuration": runner.pipeline.configuration})
        else:
            raise ValueError(f"Fonte de ablação desconhecida: {config.source_type}")
        project = runtime_root()
        return AblationRunner(config, source, score_repository=repository, model_repository=FilesystemModelRepository(),
            evaluation_repository=FilesystemEvaluationRepository(), experiment_repository=FilesystemExperimentRepository(project),
            report_repository=FilesystemAblationReportRepository(), evaluator=evaluator, ranking_builder=RankingBuilder())
