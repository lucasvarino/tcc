"""Persistência local de rankings completos e métricas, sem sobrescrita."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from mirfusion.domain.models.evaluation import EvaluationReport


class FilesystemEvaluationRepository:
    """Cria diretório exclusivo; remove a saída incompleta se a escrita falhar.

    Assim como a tabela de scores inicial, materializa as linhas em memória.
    """

    def save(self, report: EvaluationReport, directory: Path, provenance: dict[str, Any]) -> None:
        directory = Path(directory)
        document = {
            "schema_version": 1, "experiment_id": report.experiment_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": report.metadata, "provenance": provenance,
            "queries": [asdict(query) for query in report.queries],
            "folds": [asdict(fold) for fold in report.folds],
            "summaries": [asdict(summary) for summary in report.summaries],
        }
        encoded = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        rows = []
        for ranking in report.rankings:
            for rank, record in enumerate(ranking.records, 1):
                score = record.score
                rows.append({
                    "experiment_id": report.experiment_id, "fold_id": record.fold_id,
                    "split": record.split, "branch": record.branch,
                    "query_id": score.query_id, "candidate_id": score.candidate_id,
                    "query_work_id": record.query_work_id, "candidate_work_id": record.candidate_work_id,
                    "rank": rank, "raw_score": score.raw_score, "higher_is_better": score.higher_is_better,
                    "label": record.label, "gallery_size": record.gallery_size,
                    "representation": score.representation, "matcher": score.matcher,
                    "score_metadata_json": json.dumps(score.metadata, sort_keys=True, allow_nan=False),
                })
        arrow = pa.Table.from_pylist(rows)
        header = {key: value for key, value in document.items() if key not in ("queries", "folds", "summaries")}
        arrow = arrow.replace_schema_metadata({b"mirfusion.evaluation": json.dumps(header, allow_nan=False).encode()})
        directory.mkdir(parents=True, exist_ok=False)
        try:
            pq.write_table(arrow, directory / "rankings.parquet", compression="zstd")
            (directory / "metrics.json").write_text(encoded + "\n", encoding="utf-8")
        except BaseException:
            shutil.rmtree(directory)
            raise
