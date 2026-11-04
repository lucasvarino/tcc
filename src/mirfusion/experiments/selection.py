"""Seleção de fusão por MAP em validação interna com obras disjuntas.

Consome scores brutos de componentes fixos, independentes de treinamento.
Componentes aprendidos exigem scores out-of-fold antes deste serviço.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from pathlib import Path

import numpy as np

from mirfusion.domain.models import FusionInput, Track, ScoreRecord
from mirfusion.domain.models.retrieval import RetrievalFold
from mirfusion.domain.protocols import FusionStrategy, ScoreTransformer
from mirfusion.evaluation.metrics import retrieval_metrics
from .splitting import grouped_kfold


class GroupedFusionSelector:
    def __init__(self, candidates: Sequence[tuple[dict[str, Any], Callable[[], FusionStrategy]]],
                 n_splits: int = 3, seed: int = 42) -> None:
        self.candidates = tuple(candidates)
        if not self.candidates or type(n_splits) is not int or n_splits < 2:
            raise ValueError("Seleção requer candidatos e n_splits >= 2.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed interna inválida.")
        self.n_splits, self.seed = n_splits, seed

    def folds(self, outer: RetrievalFold) -> tuple[RetrievalFold, ...]:
        tracks = [Track(track, Path(track), outer.track_work_ids[track]) for track in outer.train.track_ids]
        folds = grouped_kfold(tracks, self.n_splits, self.seed)
        if any(len({fold.track_work_ids[t] for t in fold.train.track_ids}) < 2 for fold in folds):
            raise ValueError("Cada treino interno requer ao menos duas obras para obter negativos.")
        return folds

    def select(self, outer: RetrievalFold,
               grouped: Mapping[tuple[int, str, str, str], Mapping[str, ScoreRecord]],
               features: Sequence[str], transformer_factory: Callable[[], ScoreTransformer],
               directions: Mapping[str, bool]) -> tuple[Callable[[], FusionStrategy], dict[str, Any]]:
        folds = self.folds(outer)
        # Só pares de treino externo; pares entre treino/validação internos são descartados.
        raw = [(key, records) for key, records in sorted(grouped.items())
               if key[0] == outer.fold_id and key[1] == "train"]
        if any(record.score.representation == "score_fusion" for _, records in raw for record in records.values()):
            raise ValueError("Seleção interna requer scores de componentes fixos, sem fusão previamente ajustada.")
        trials = [{"parameters": dict(params), "folds": []} for params, _ in self.candidates]
        for fold in folds:
            partitions = []
            for partition in (fold.train, fold.test):
                ids = set(partition.track_ids)
                partitions.append([(key, records) for key, records in raw if key[2] in ids and key[3] in ids])
            train, validation = partitions
            transformers = {name: transformer_factory() for name in features}
            for name, transformer in transformers.items():
                transformer.fit([records[name].score.raw_score for _, records in train], higher_is_better=directions[name])
            def prepare(rows: list) -> list[tuple[FusionInput, int]]:
                return [(FusionInput(key[2], key[3], {name: transformers[name].transform(records[name].score.raw_score)
                                                     for name in features}), records[features[0]].label) for key, records in rows]
            train_inputs, validation_inputs = prepare(train), prepare(validation)
            for trial, (_, factory) in zip(trials, self.candidates):
                strategy = factory()
                strategy.fit([input for input, _ in train_inputs], np.array([label for _, label in train_inputs]))
                rankings = defaultdict(list)
                for input, label in validation_inputs:
                    rankings[input.query_id].append((strategy.predict_score(input), input.candidate_id, label))
                aps = [retrieval_metrics([label for _, _, label in sorted(rows, key=lambda r: (-r[0], r[1]))])["ap"]
                       for rows in rankings.values()]
                trial["folds"].append({"fold_id": fold.fold_id, "map": float(np.mean(aps)), "query_count": len(aps)})
            # O estado é compartilhado entre candidatos, mas registrado para auditoria de cada split.
            fold_state = {"protocol": fold.to_dict(), "training_pair_count": len(train),
                             "validation_pair_count": len(validation), "gallery_size": fold.test.gallery_size,
                             "normalizers": {name: transformer.state() for name, transformer in transformers.items()}}
            for trial in trials:
                trial["folds"][-1].update(fold_state)
        for trial in trials:
            trial["map"] = sum(f["map"] * f["query_count"] for f in trial["folds"]) / sum(f["query_count"] for f in trial["folds"])
        # Empate: primeiro candidato na ordem declarada do YAML.
        best = max(range(len(trials)), key=lambda i: trials[i]["map"])
        return self.candidates[best][1], {"metric": "map", "seed": self.seed, "n_splits": self.n_splits,
                                        "tie_break": "first_declared_candidate", "selected_index": best,
                                        "selected_parameters": trials[best]["parameters"], "trials": trials}
