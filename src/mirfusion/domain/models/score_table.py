"""Tabela longa de scores e verificação do protocolo experimental completo."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

from .cross_list import CrossListProtocol
from .retrieval import RetrievalFold, validate_folds
from .score import SimilarityScore


@dataclass(frozen=True)
class ScoreRecord:
    branch: str
    fold_id: int
    split: Literal["train", "test"]
    query_work_id: str
    candidate_work_id: str
    label: int
    gallery_size: int
    score: SimilarityScore


@dataclass(frozen=True)
class ScoreTable:
    """Scores brutos completos por branch, em CV agrupada ou protocolo cross-list.

    Não contém normalização aprendida, amostragem de negativos ou avaliação.
    Esta primeira versão mantém a tabela em memória.
    """

    experiment_id: str
    folds: tuple[RetrievalFold, ...]
    records: tuple[ScoreRecord, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    cross_list: CrossListProtocol | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id deve ser uma string não vazia.")
        folds, records = tuple(self.folds), tuple(self.records)
        if not records:
            raise ValueError("A tabela requer scores não vazios.")
        if self.cross_list is None:
            validate_folds(folds)
            assignments = dict(folds[0].track_work_ids)
            protocol_pairs = {(fold.fold_id, split):
                              (set(getattr(fold, split).track_ids), set(getattr(fold, split).track_ids))
                              for fold in folds for split in ("train", "test")}
        else:
            if folds:
                raise ValueError("Cross-list não pode conter folds de treino/teste.")
            assignments = dict(self.cross_list.track_work_ids)
            protocol_pairs = {(0, "test"): (set(self.cross_list.query_ids), set(self.cross_list.candidate_ids))}
        seen: set[tuple] = set()
        counts: Counter = Counter()
        signatures = {}
        for record in records:
            if not isinstance(record.branch, str) or not record.branch.strip():
                raise ValueError("branch deve ser uma string não vazia.")
            if type(record.fold_id) is not int or (record.fold_id, record.split) not in protocol_pairs:
                raise ValueError("Fold ou split desconhecido no score.")
            queries, candidates = protocol_pairs[record.fold_id, record.split]
            score = record.score
            if score.query_id == score.candidate_id or score.query_id not in queries or score.candidate_id not in candidates:
                raise ValueError("Par inválido: self-match ou faixa fora da partição.")
            if (record.query_work_id != assignments[score.query_id]
                    or record.candidate_work_id != assignments[score.candidate_id]):
                raise ValueError("work_id do score diverge do protocolo.")
            if type(record.label) is not int or record.label != int(record.query_work_id == record.candidate_work_id):
                raise ValueError("Label inconsistente com as obras.")
            if type(record.gallery_size) is not int or record.gallery_size != len(candidates) - int(self.cross_list is None):
                raise ValueError("gallery_size inconsistente com o protocolo.")
            key = (record.fold_id, record.split, record.branch, score.query_id, score.candidate_id)
            if key in seen:
                raise ValueError("Score duplicado para o mesmo par/branch/fold/split.")
            seen.add(key)
            counts[key[:3]] += 1
            signature = (score.representation, score.matcher, score.higher_is_better,
                         score.metadata.get("representation_version"), score.metadata.get("matcher_version"),
                         score.metadata.get("configuration"))
            if record.branch in signatures and signatures[record.branch] != signature:
                raise ValueError("Semântica de scores inconsistente na branch.")
            signatures[record.branch] = signature
        for (fold_id, split), (queries, candidates) in protocol_pairs.items():
            expected = len(queries) * (len(candidates) - int(self.cross_list is None))
            for branch in signatures:
                if counts[(fold_id, split, branch)] != expected:
                    raise ValueError("Tabela incompleta: queries/candidatos devem ser idênticos em todas as branches.")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata deve ser um dicionário.")
        object.__setattr__(self, "folds", folds)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
