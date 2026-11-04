"""Avalia baselines por branch a partir de scores existentes, sem reextrair áudio."""

import argparse
import hashlib
import logging
from pathlib import Path
import subprocess

from mirfusion.evaluation import RetrievalEvaluator
from mirfusion.ranking import RankingBuilder
from mirfusion.storage import FilesystemEvaluationRepository, ParquetScoreRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Diretório novo para rankings.parquet e metrics.json")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("O diretório de saída já existe; escolha outro caminho.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with args.scores.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    table = ParquetScoreRepository().load(args.scores)
    report = RetrievalEvaluator().evaluate(RankingBuilder().build(table, split=args.split))
    if table.cross_list is not None:
        report.metadata["protocol"] = table.cross_list.to_dict()
        report.metadata["fold_id_semantics"] = "evaluation_unit_0_no_cross_validation_no_training"
    project_root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root,
                                  capture_output=True, text=True, check=False).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project_root,
                                    capture_output=True, text=True, check=False).stdout.strip())
    except OSError:
        revision, dirty = None, None
    FilesystemEvaluationRepository().save(report, args.output, provenance={
        "source_scores": str(args.scores.resolve()), "source_scores_sha256": checksum,
        "source_metadata": table.metadata, "folds": [fold.to_dict() for fold in table.folds],
        "cross_list_protocol": table.cross_list.to_dict() if table.cross_list is not None else None,
        "split": args.split, "git_commit": revision, "git_dirty": dirty,
    })
    logging.info("evaluation_completed experiment=%s split=%s queries=%d output=%s",
                 table.experiment_id, args.split, len(report.queries), args.output)


if __name__ == "__main__":
    main()
