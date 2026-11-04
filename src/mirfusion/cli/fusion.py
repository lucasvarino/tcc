"""Composição e persistência do comando de fusão sobre Parquet pronto."""

from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import shutil
import sys
import tempfile

from mirfusion.domain.models import ExperimentResult, FusionInput
from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.experiments.fusion_config import FusionExperimentConfig
from mirfusion.orchestration.checkpoints import file_hash, save_json
from mirfusion.orchestration.runtime import runtime_root
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import FilesystemEvaluationRepository, ParquetScoreRepository
from mirfusion.storage.experiment_repository import FilesystemExperimentRepository
from mirfusion.storage.model_repository import FilesystemModelRepository


def run_fusion(scores: Path, config_path: Path, output: Path) -> ExperimentResult:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"O diretório de saída já existe; escolha outro caminho: {output}")
    config = FusionExperimentConfig.load(config_path)
    runner = config.build()
    repository = ParquetScoreRepository()
    with tempfile.TemporaryDirectory() as temporary:
        snapshot = Path(temporary) / "scores.parquet"
        shutil.copyfile(scores, snapshot)
        checksum = file_hash(snapshot)
        table = repository.load(snapshot)
    configuration = {"experiment_id": config.experiment_id, "branches": list(config.branches),
        "normalization": config.normalization, "fusion": {"strategy": config.strategy, "params": config.params},
        **({"selection": config.selection} if config.selection is not None else {})}
    experiments = FilesystemExperimentRepository(runtime_root())
    provenance = experiments.initialize(output, configuration, {"source_scores": str(scores.resolve()),
        "source_scores_sha256": checksum, "folds": [fold.to_dict() for fold in table.folds]})
    try:
        result = runner.run(table, config.experiment_id)
        report = RetrievalEvaluator().evaluate(RankingBuilder().build(result.table))
        provenance.update(source_scores=str(scores.resolve()), source_scores_sha256=checksum,
            configuration=asdict(config), source_metadata=table.metadata,
            folds=[fold.to_dict() for fold in table.folds],
            versions={"python": sys.version, **{name: version(name) for name in ("numpy", "scipy", "pyarrow", "PyYAML", "scikit-learn", "joblib")}},
            created_at=datetime.now(timezone.utc).isoformat(), experiment_id=config.experiment_id, status="completed")
        save_json(output / "config.json", asdict(config))
        models = FilesystemModelRepository()
        for fold_id, state in result.models.items():
            path = models.save_fold(fold_id, state, output / "models")
            restored = models.load_fold(path, list(config.branches))
            for record in result.table.records:
                if str(record.fold_id) == fold_id and record.branch.startswith("fusion:"):
                    input = FusionInput(record.score.query_id, record.score.candidate_id, record.score.metadata["raw_scores"])
                    if restored.predict_score(input) != record.score.raw_score:
                        raise RuntimeError("Modelo recarregado diverge dos scores persistidos.")
        repository.save(result.table, output / "scores.parquet")
        if repository.load(output / "scores.parquet").records != result.table.records:
            raise RuntimeError("Scores relidos divergem da fusão.")
        FilesystemEvaluationRepository().save(report, output / "evaluation", provenance)
        experiments.complete(output, provenance, {"source_scores": str(scores.resolve())})
        return ExperimentResult(config.experiment_id, {s.branch: dict(s.metrics) for s in report.summaries},
            asdict(config), output, output / "scores.parquet", output / "evaluation/rankings.parquet", output / "models")
    except BaseException:
        experiments.rollback(output)
        raise
