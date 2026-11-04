"""Protocolo de retrieval com galerias completas e obras isoladas por fold."""

from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RetrievalPartition:
    """Todas as faixas são queries e candidatos; cada query exclui a si mesma."""

    track_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.track_ids, (str, bytes)):
            raise ValueError("track_ids deve ser uma sequência de IDs, não uma string.")
        ids = tuple(self.track_ids)
        if not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("A partição deve conter IDs não vazios.")
        if len(set(ids)) != len(ids):
            raise ValueError("IDs duplicados na partição.")
        object.__setattr__(self, "track_ids", ids)

    @property
    def gallery_size(self) -> int:
        return len(self.track_ids) - 1


@dataclass(frozen=True)
class RetrievalFold:
    fold_id: int
    seed: int
    track_work_ids: Mapping[str, str]
    train: RetrievalPartition
    test: RetrievalPartition

    def __post_init__(self) -> None:
        if type(self.fold_id) is not int or self.fold_id < 0:
            raise ValueError("fold_id deve ser inteiro não negativo.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed deve ser inteiro não negativo.")
        assignments = dict(self.track_work_ids)
        if any(not isinstance(value, str) or not value.strip()
               for pair in assignments.items() for value in pair):
            raise ValueError("track_id e work_id devem ser strings não vazias.")
        train_ids, test_ids = set(self.train.track_ids), set(self.test.track_ids)
        if train_ids & test_ids or train_ids | test_ids != set(assignments):
            raise ValueError("Treino/teste devem particionar todas as faixas sem sobreposição.")
        train_works = {assignments[item] for item in train_ids}
        test_works = {assignments[item] for item in test_ids}
        if train_works & test_works:
            raise ValueError("Uma obra não pode aparecer em treino e teste.")
        for partition in (self.train, self.test):
            counts = Counter(assignments[item] for item in partition.track_ids)
            if any(count < 2 for count in counts.values()):
                raise ValueError("Cada query deve ter outra versão relevante em sua galeria.")
        object.__setattr__(self, "track_work_ids", MappingProxyType(assignments))

    def to_dict(self) -> dict:
        return {
            "fold_id": self.fold_id, "seed": self.seed,
            "track_work_ids": dict(self.track_work_ids),
            "train": list(self.train.track_ids), "test": list(self.test.track_ids),
        }

    @classmethod
    def from_dict(cls, document: dict) -> "RetrievalFold":
        return cls(document["fold_id"], document["seed"], document["track_work_ids"],
                   RetrievalPartition(document["train"]), RetrievalPartition(document["test"]))


def validate_folds(folds: Sequence[RetrievalFold]) -> None:
    """Valida uma rodada completa de CV antes de qualquer matching."""
    if len(folds) < 2:
        raise ValueError("Forneça pelo menos dois folds.")
    if len({fold.fold_id for fold in folds}) != len(folds):
        raise ValueError("fold_id duplicado.")
    assignments = dict(folds[0].track_work_ids)
    tested: Counter = Counter()
    for fold in folds:
        if dict(fold.track_work_ids) != assignments or fold.seed != folds[0].seed:
            raise ValueError("Folds devem compartilhar dataset e seed.")
        tested.update({fold.track_work_ids[item] for item in fold.test.track_ids})
    if set(tested) != set(assignments.values()) or any(count != 1 for count in tested.values()):
        raise ValueError("Cada obra deve aparecer exatamente uma vez no teste da validação cruzada.")
