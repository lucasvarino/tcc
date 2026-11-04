"""Reindexa scores de componentes congelados para outro protocolo agrupado.

O chamador deve garantir que os componentes não foram ajustados nos folds de
origem: esta operação é apropriada para os descritores determinísticos atuais,
mas não para scores de fusões ou componentes aprendidos nesses dados.
"""

from dataclasses import replace
from collections.abc import Sequence

from mirfusion.domain.models import ScoreTable, RetrievalFold
from mirfusion.domain.models.retrieval import validate_folds


def project_frozen_scores(source: ScoreTable, folds: Sequence[RetrievalFold],
                          branches: Sequence[str], experiment_id: str) -> ScoreTable:
    folds = tuple(folds)
    validate_folds(folds)
    branches = tuple(branches)
    if not branches or len(set(branches)) != len(branches):
        raise ValueError("Selecione branches únicas não vazias.")
    assignments = dict(folds[0].track_work_ids)
    lookup = {}
    for record in source.records:
        score = record.score
        if record.branch not in branches or score.query_id not in assignments or score.candidate_id not in assignments:
            continue
        if record.branch.startswith("fusion:") or score.representation == "score_fusion":
            raise ValueError("Não reindexar scores de fusão entre folds.")
        if assignments[score.query_id] != record.query_work_id or assignments[score.candidate_id] != record.candidate_work_id:
            raise ValueError("work_id diverge entre os protocolos.")
        key = (record.branch, score.query_id, score.candidate_id)
        if key in lookup and lookup[key].score != score:
            raise ValueError("Scores variam entre folds; componentes podem ter sido ajustados.")
        lookup[key] = record
    records = []
    for fold in folds:
        for split in ("train", "test"):
            partition = getattr(fold, split)
            for query in partition.track_ids:
                for candidate in partition.track_ids:
                    if query == candidate:
                        continue
                    for branch in branches:
                        key = (branch, query, candidate)
                        if key not in lookup:
                            raise ValueError(f"Score congelado ausente para o novo protocolo: {key}")
                        records.append(replace(lookup[key], fold_id=fold.fold_id, split=split,
                                               gallery_size=partition.gallery_size))
    return ScoreTable(experiment_id, folds, tuple(records), {
        "source_experiment": source.experiment_id, "source_metadata": source.metadata,
        "projection": "fixed_raw_pair_scores_only_no_fitting",
    })
