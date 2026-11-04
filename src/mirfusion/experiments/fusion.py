"""Experimento de fusão sobre tabela pronta; nenhum acesso a áudio.

Cada fold recebe instâncias novas dos transformadores e da estratégia. O
contrato atual exige CV agrupada e recusa cross-list sem treino explícito.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import logging
from typing import Any

import numpy as np

from mirfusion.domain.models import FusionInput, ScoreTable, SimilarityScore
from mirfusion.domain.protocols import FusionStrategy, ScoreTransformer
from .selection import GroupedFusionSelector


@dataclass(frozen=True)
class FusionRun:
    table: ScoreTable
    models: dict[str, Any]


class FusionExperimentRunner:
    def __init__(self, feature_order: Sequence[str], strategy_factory: Callable[[], FusionStrategy],
                 transformer_factory: Callable[[], ScoreTransformer], selector: GroupedFusionSelector | None = None) -> None:
        self.feature_order = tuple(feature_order)
        if (not self.feature_order or any(not isinstance(key, str) or not key.strip() for key in self.feature_order)
                or len(set(self.feature_order)) != len(self.feature_order)):
            raise ValueError("Selecione branches únicas não vazias.")
        self.strategy_factory = strategy_factory
        self.transformer_factory = transformer_factory
        self.selector = selector

    def run(self, table: ScoreTable, experiment_id: str) -> FusionRun:
        table = ScoreTable(table.experiment_id, table.folds, table.records, table.metadata, table.cross_list)
        if table.cross_list is not None:
            raise ValueError("Fusão requer folds agrupados com treino; cross-list não contém treino.")
        available = {record.branch for record in table.records}
        if not set(self.feature_order) <= available:
            raise ValueError(f"Branches ausentes: {sorted(set(self.feature_order) - available)}")
        selected = tuple(record for record in table.records if record.branch in self.feature_order)
        grouped = defaultdict(dict)
        training = defaultdict(list)
        directions = {}
        for record in selected:
            key = (record.fold_id, record.split, record.score.query_id, record.score.candidate_id)
            grouped[key][record.branch] = record
            directions[record.branch] = record.score.higher_is_better
            if record.split == "train":
                training[record.fold_id, record.branch].append(record.score.raw_score)
        if self.selector is not None:
            for fold in table.folds:
                self.selector.folds(fold)  # Falhar antes de qualquer ajuste.
        output = list(selected)
        states = {}
        strategy_name = None
        for fold in table.folds:
            transformers = {name: self.transformer_factory() for name in self.feature_order}
            for name, transformer in transformers.items():
                transformer.fit(sorted(training[fold.fold_id, name]), higher_is_better=directions[name])
            factory, selection = self.strategy_factory, None
            if self.selector is not None:
                factory, selection = self.selector.select(fold, grouped, self.feature_order,
                                                          self.transformer_factory, directions)
            strategy = factory()
            if strategy_name is not None and strategy_name != strategy.name:
                raise ValueError("Fábrica retornou estratégias inconsistentes entre folds.")
            strategy_name = strategy.name
            output_branch = f"fusion:{strategy.name}"
            if output_branch in available:
                raise ValueError("Nome da branch de fusão já existe na origem.")
            prepared = []
            for key in sorted(key for key in grouped if key[0] == fold.fold_id):
                records = grouped[key]
                input = FusionInput(key[2], key[3], {name: transformers[name].transform(records[name].score.raw_score)
                                                     for name in self.feature_order})
                prepared.append((key, records, input))
            train = [(input, next(iter(records.values())).label) for key, records, input in prepared if key[1] == "train"]
            strategy.fit([input for input, _ in train], np.array([label for _, label in train], dtype=np.int64))
            states[str(fold.fold_id)] = {
                "fusion": strategy.state(), "normalizers": {name: value.state() for name, value in transformers.items()},
                "train_work_ids": sorted({fold.track_work_ids[track] for track in fold.train.track_ids}),
                "test_work_ids": sorted({fold.track_work_ids[track] for track in fold.test.track_ids}),
                "training_pair_count": len(train), "random_seed": fold.seed,
                "training_experiment": experiment_id, "source_experiment": table.experiment_id,
            }
            if selection is not None:
                states[str(fold.fold_id)]["selection"] = selection
            for key, records, input in prepared:
                source = records[self.feature_order[0]]
                score = SimilarityScore(input.query_id, input.candidate_id, "score_fusion", strategy.name,
                                        strategy.predict_score(input), True, {
                    "feature_order": list(self.feature_order), "normalized_scores": dict(input.scores),
                    "raw_scores": {name: records[name].score.raw_score for name in self.feature_order},
                    "source_experiment": table.experiment_id, "model_fold_id": fold.fold_id,
                })
                output.append(replace(source, branch=output_branch, score=score))
            logging.info("fusion_fold_completed fold=%d strategy=%s training_pairs=%d", fold.fold_id, strategy.name, len(train))
        metadata = {**table.metadata, "source_experiment": table.experiment_id, "fusion_models": states,
                    "feature_order": list(self.feature_order), "fit_partition": "train_only_per_fold",
                    "weight_selection": "nested_grouped_validation" if self.selector is not None else "fixed_configuration_no_test_tuning"}
        return FusionRun(ScoreTable(experiment_id, table.folds, tuple(output), metadata), states)
