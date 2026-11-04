"""Auditoria e importação estrita de scores MATLAB da referência LabROSA.

Não importa features nem implementa o algoritmo original. A orientação de R
é a documentada por coverTestLists: linhas l1, colunas l2.
"""

import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from mirfusion.domain.models.cross_list import CrossListProtocol
from mirfusion.domain.models.score import SimilarityScore
from mirfusion.domain.models.score_table import ScoreRecord, ScoreTable


def _track_ids(values) -> tuple[str, ...]:
    result = []
    for value in np.atleast_1d(values).flat:
        if not isinstance(value, str):
            raise ValueError("Listas MATLAB devem conter caminhos textuais.")
        path = Path(value.replace("\\", "/"))
        if path.suffix.lower() not in (".mat", ".mp3") or len(path.parts) < 2:
            raise ValueError("Caminho de feature não identifica pasta de obra e gravação.")
        result.append((Path(path.parts[-2]) / path.name).with_suffix(".mp3").as_posix())
    return tuple(result)


class LabrosaMatrixImporter:
    def _read(self, path: Path, protocol: CrossListProtocol) -> tuple[np.ndarray, dict]:
        path = Path(path)
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
            source.seek(0)
            document = loadmat(source, simplify_cells=True)
        if not {"R", "l1", "l2"} <= document.keys():
            raise ValueError("Arquivo de referência deve conter R, l1 e l2.")
        first, second = _track_ids(document["l1"]), _track_ids(document["l2"])
        matrix = np.asarray(document["R"])
        # simplify_cells remove eixos unitários do MATLAB.
        if matrix.ndim < 2 and (len(first) == 1 or len(second) == 1):
            matrix = matrix.reshape(len(first), len(second))
        if matrix.dtype.kind not in "fiu" or matrix.ndim != 2 or matrix.shape != (len(first), len(second)):
            raise ValueError("R deve ser matriz real com linhas l1 e colunas l2.")
        if not np.isfinite(matrix).all():
            raise ValueError("Matriz contém scores não finitos.")
        if protocol.direction == "list1_to_list2":
            queries, candidates = first, second
        else:
            queries, candidates = second, first
            matrix = matrix.T
        mismatches = []
        for role, actual, expected in (("query", queries, protocol.query_ids),
                                       ("candidate", candidates, protocol.candidate_ids)):
            if len(actual) != len(expected) or len(set(actual)) != len(actual):
                mismatches.append({"role": role, "reason": "wrong_length_or_duplicate_ids"})
            for index, (found, wanted) in enumerate(zip(actual, expected), 1):
                if found != wanted:
                    mismatches.append({"role": role, "position_1_based": index,
                                       "archived_track_id": found, "expected_track_id": wanted})
        audit = {"source_path": str(path.resolve()), "source_sha256": checksum,
                 "matrix_shape": list(matrix.shape), "scores_finite": True,
                 "source_matrix_orientation": "R_rows_l1_columns_l2",
                 "direction": protocol.direction, "lists_match": not mismatches,
                 "mismatches": mismatches, "audio_checksums_verified": False,
                 "source_execution_verified": False}
        return matrix.astype(np.float64), audit

    def audit(self, path: Path, protocol: CrossListProtocol) -> dict:
        return self._read(path, protocol)[1]

    def load(self, path: Path, protocol: CrossListProtocol, experiment_id: str) -> ScoreTable:
        matrix, audit = self._read(path, protocol)
        if not audit["lists_match"]:
            raise ValueError("Listas da matriz de referência divergem das listas oficiais; importação recusada.")
        records = []
        for row, query in enumerate(protocol.query_ids):
            for column, candidate in enumerate(protocol.candidate_ids):
                query_work, candidate_work = protocol.track_work_ids[query], protocol.track_work_ids[candidate]
                score = SimilarityScore(query, candidate, "labrosa_beat_chroma", "labrosa_imported_R",
                                        float(matrix[row, column]), True,
                                        {"source_sha256": audit["source_sha256"], "row": row, "column": column})
                records.append(ScoreRecord("labrosa_reference", 0, "test", query_work, candidate_work,
                                           int(query_work == candidate_work), len(protocol.candidate_ids), score))
        return ScoreTable(experiment_id, (), tuple(records),
                          {"reference_import": audit, "status": "imported_scores_not_independent_reexecution"}, protocol)
