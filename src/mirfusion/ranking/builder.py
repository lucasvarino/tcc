"""Ordenação por branch sem normalizar nem fundir scores."""

from collections import defaultdict

from mirfusion.domain.models.ranking import QueryRanking
from mirfusion.domain.models.score_table import ScoreTable


class RankingBuilder:
    def build(self, table: ScoreTable, split: str = "test") -> tuple[QueryRanking, ...]:
        if split not in ("train", "test"):
            raise ValueError("split deve ser train ou test.")
        table = ScoreTable(table.experiment_id, table.folds, table.records, table.metadata, table.cross_list)
        if table.cross_list is not None and split != "test":
            raise ValueError("Protocolo cross-list não contém treino.")
        grouped = defaultdict(list)
        for record in table.records:
            if record.split == split:
                grouped[(record.fold_id, record.branch, record.score.query_id)].append(record)
        return tuple(QueryRanking(table.experiment_id, tuple(sorted(grouped[key], key=QueryRanking.sort_key)))
                     for key in sorted(grouped))
