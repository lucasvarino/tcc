"""Avaliação de scores persistidos, com hash e leitura do mesmo snapshot."""

import logging
from pathlib import Path
import shutil
import tempfile

from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.orchestration.checkpoints import file_hash
from mirfusion.orchestration.runtime import git_state, runtime_root
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import FilesystemEvaluationRepository, ParquetScoreRepository


def evaluate_scores(scores: Path, output: Path, *, split: str = "test") -> None:
    if output.exists():
        raise FileExistsError(f"O diretório de saída já existe; escolha outro caminho: {output}")
    with tempfile.TemporaryDirectory() as temporary:
        snapshot = Path(temporary) / "scores.parquet"
        shutil.copyfile(scores, snapshot)
        checksum = file_hash(snapshot)
        table = ParquetScoreRepository().load(snapshot)
    report = RetrievalEvaluator().evaluate(RankingBuilder().build(table, split=split))
    if table.cross_list is not None:
        report.metadata["protocol"] = table.cross_list.to_dict()
        report.metadata["fold_id_semantics"] = "evaluation_unit_0_no_cross_validation_no_training"
    FilesystemEvaluationRepository().save(report, output, provenance={
        "source_scores": str(scores.resolve()), "source_scores_sha256": checksum,
        "source_metadata": table.metadata, "folds": [fold.to_dict() for fold in table.folds],
        "cross_list_protocol": table.cross_list.to_dict() if table.cross_list is not None else None,
        "split": split, **git_state(runtime_root()),
    })
    logging.info("evaluation_completed experiment=%s split=%s queries=%d output=%s", table.experiment_id, split, len(report.queries), output)
