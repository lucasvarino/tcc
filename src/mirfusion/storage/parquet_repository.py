"""Tabela longa e protocolo juntos em um único artefato Parquet."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from mirfusion.domain.models import SimilarityScore
from mirfusion.domain.models.cross_list import CrossListProtocol
from mirfusion.domain.models.retrieval import RetrievalFold
from mirfusion.domain.models.score_table import ScoreRecord, ScoreTable


_SCHEMA = pa.schema([
    pa.field("experiment_id", pa.string(), nullable=False),
    pa.field("fold_id", pa.int32(), nullable=False),
    pa.field("split", pa.string(), nullable=False),
    pa.field("branch", pa.string(), nullable=False),
    pa.field("query_id", pa.string(), nullable=False),
    pa.field("candidate_id", pa.string(), nullable=False),
    pa.field("query_work_id", pa.string(), nullable=False),
    pa.field("candidate_work_id", pa.string(), nullable=False),
    pa.field("representation", pa.string(), nullable=False),
    pa.field("matcher", pa.string(), nullable=False),
    pa.field("raw_score", pa.float64(), nullable=False),
    pa.field("higher_is_better", pa.bool_(), nullable=False),
    pa.field("label", pa.int8(), nullable=False),
    pa.field("gallery_size", pa.int32(), nullable=False),
    pa.field("score_metadata_json", pa.string(), nullable=False),
])
_METADATA_KEY = b"mirfusion.score_table"


def _json(document: dict) -> str:
    return json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class ParquetScoreRepository:
    """Persistência local sem sobrescrita; publicação atômica após a escrita.

    Esta implementação inicial materializa a tabela em memória. O arquivo
    inclui o protocolo completo e metadados de cada score, sem sidecar.
    CV usa schema v1 com seed/folds; cross-list usa v2 sem partição de treino.
    """

    def save(self, table: ScoreTable, path: Path) -> None:
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        # Revalida porque os metadados dos scores permanecem mutáveis.
        table = ScoreTable(table.experiment_id, table.folds, table.records, table.metadata, table.cross_list)
        document = {
            "schema_version": 2 if table.cross_list is not None else 1,
            "experiment_id": table.experiment_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pyarrow_version": pa.__version__,
            "protocol": table.cross_list.to_dict() if table.cross_list is not None else {
                "type": "grouped_kfold_full_gallery",
                "exclude_self": True, "directed_pairs": True,
                "negative_sampling": False,
                "folds": [fold.to_dict() for fold in table.folds],
            },
            "metadata": table.metadata,
        }
        rows = []
        for record in table.records:
            score = record.score
            rows.append({
                "experiment_id": table.experiment_id, "fold_id": record.fold_id,
                "split": record.split, "branch": record.branch,
                "query_id": score.query_id, "candidate_id": score.candidate_id,
                "query_work_id": record.query_work_id, "candidate_work_id": record.candidate_work_id,
                "representation": score.representation, "matcher": score.matcher,
                "raw_score": score.raw_score, "higher_is_better": score.higher_is_better,
                "label": record.label, "gallery_size": record.gallery_size,
                "score_metadata_json": _json(score.metadata),
            })
        schema = _SCHEMA.with_metadata({_METADATA_KEY: _json(document).encode("utf-8")})
        arrow_table = pa.Table.from_pylist(rows, schema=schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        os.close(descriptor)
        try:
            pq.write_table(arrow_table, temporary, compression="zstd")
            # Hard link no mesmo filesystem: publicação completa sem substituir
            # um experimento existente, inclusive em caso de gravações concorrentes.
            os.link(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def load(self, path: Path) -> ScoreTable:
        arrow_table = pq.ParquetFile(path).read()
        if not arrow_table.schema.equals(_SCHEMA, check_metadata=False):
            raise ValueError("Schema da tabela de scores incompatível.")
        if any(column.null_count for column in arrow_table.columns):
            raise ValueError("Tabela de scores contém valores nulos.")
        raw_document = (arrow_table.schema.metadata or {}).get(_METADATA_KEY)
        if raw_document is None:
            raise ValueError("Protocolo de scores ausente no Parquet.")
        document = json.loads(raw_document)
        version = document.get("schema_version")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Versão de tabela de scores não suportada.")
        protocol = document["protocol"]
        cross_list = None
        if version == 2:
            cross_list = CrossListProtocol.from_dict(protocol)
            folds = ()
        else:
            if (protocol["type"] != "grouped_kfold_full_gallery" or protocol["exclude_self"] is not True
                    or protocol["directed_pairs"] is not True or protocol["negative_sampling"] is not False):
                raise ValueError("Protocolo de retrieval não suportado.")
            folds = tuple(RetrievalFold.from_dict(item) for item in protocol["folds"])
        records = []
        for row in arrow_table.to_pylist():
            if row["experiment_id"] != document["experiment_id"]:
                raise ValueError("experiment_id diverge dos metadados.")
            score = SimilarityScore(
                row["query_id"], row["candidate_id"], row["representation"], row["matcher"],
                row["raw_score"], row["higher_is_better"], json.loads(row["score_metadata_json"]),
            )
            records.append(ScoreRecord(row["branch"], row["fold_id"], row["split"], row["query_work_id"],
                                       row["candidate_work_id"], row["label"], row["gallery_size"], score))
        return ScoreTable(document["experiment_id"], folds, tuple(records), document["metadata"], cross_list)
