"""Ranking completo de uma query, independente de extração e fusão."""

from dataclasses import dataclass

from .score_table import ScoreRecord


@dataclass(frozen=True)
class QueryRanking:
    experiment_id: str
    records: tuple[ScoreRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id deve ser não vazio.")
        records = tuple(self.records)
        if not records:
            raise ValueError("Ranking não pode ser vazio.")
        first = records[0]
        if (type(first.fold_id) is not int or first.fold_id < 0 or first.split not in ("train", "test")
                or type(first.gallery_size) is not int or first.gallery_size < 1
                or not isinstance(first.branch, str) or not first.branch.strip()):
            raise ValueError("Fold, partição, branch ou tamanho da galeria inválido.")
        identity = self._identity(first)
        candidates = set()
        for record in records:
            score = record.score
            if self._identity(record) != identity:
                raise ValueError("Ranking mistura queries, branches ou semânticas de score.")
            if score.candidate_id == score.query_id or score.candidate_id in candidates:
                raise ValueError("Self-match ou candidato duplicado no ranking.")
            if type(record.label) is not int or record.label != int(record.query_work_id == record.candidate_work_id):
                raise ValueError("Label inconsistente com work_id.")
            candidates.add(score.candidate_id)
        if len(records) != first.gallery_size or not any(record.label for record in records):
            raise ValueError("Ranking deve conter a galeria completa e ao menos um relevante.")
        if records != tuple(sorted(records, key=self.sort_key)):
            raise ValueError("Ranking fora de ordem ou com desempate inconsistente.")
        object.__setattr__(self, "records", records)

    @staticmethod
    def _identity(record: ScoreRecord) -> tuple:
        score = record.score
        return (record.fold_id, record.split, record.branch, score.query_id,
                record.query_work_id, record.gallery_size, score.representation,
                score.matcher, score.higher_is_better)

    @staticmethod
    def sort_key(record: ScoreRecord) -> tuple[float, str]:
        score = record.score
        return (-score.raw_score if score.higher_is_better else score.raw_score, score.candidate_id)
