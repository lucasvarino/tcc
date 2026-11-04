"""Protocolo de avaliação entre duas listas, sem treinamento ou folds de CV."""

from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class CrossListProtocol:
    query_ids: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    track_work_ids: Mapping[str, str]
    direction: str = "list1_to_list2"

    def __post_init__(self) -> None:
        if self.direction not in ("list1_to_list2", "list2_to_list1"):
            raise ValueError("Direção deve ser list1_to_list2 ou list2_to_list1.")
        assignments = dict(self.track_work_ids)
        if any(not isinstance(value, str) or not value.strip() for pair in assignments.items() for value in pair):
            raise ValueError("IDs de faixas e obras devem ser strings não vazias.")
        for name in ("query_ids", "candidate_ids"):
            values = getattr(self, name)
            if isinstance(values, (str, bytes)):
                raise ValueError("Listas devem ser sequências de IDs.")
            values = tuple(values)
            if (not values or any(not isinstance(value, str) or not value.strip() for value in values)
                    or len(set(values)) != len(values)):
                raise ValueError("Listas devem conter IDs únicos e não vazios.")
            object.__setattr__(self, name, values)
        queries, candidates = set(self.query_ids), set(self.candidate_ids)
        if queries & candidates or queries | candidates != set(assignments):
            raise ValueError("Listas devem particionar todas as faixas, sem sobreposição.")
        query_works = Counter(assignments[item] for item in self.query_ids)
        candidate_works = Counter(assignments[item] for item in self.candidate_ids)
        if (query_works != candidate_works or any(count != 1 for count in query_works.values())
                or any(assignments[q] != assignments[c] for q, c in zip(self.query_ids, self.candidate_ids))):
            raise ValueError("As listas devem ter uma versão por obra, correspondentes na mesma posição.")
        object.__setattr__(self, "track_work_ids", MappingProxyType(assignments))

    def to_dict(self) -> dict:
        return {"type": "cross_list", "direction": self.direction,
                "query_ids": list(self.query_ids), "candidate_ids": list(self.candidate_ids),
                "track_work_ids": dict(self.track_work_ids), "training": False,
                "evaluation_unit_id": 0}

    @classmethod
    def from_dict(cls, document: dict) -> "CrossListProtocol":
        if (document.get("type") != "cross_list" or document.get("training") is not False
                or type(document.get("evaluation_unit_id")) is not int or document["evaluation_unit_id"] != 0):
            raise ValueError("Protocolo cross-list inválido.")
        return cls(document["query_ids"], document["candidate_ids"],
                   document["track_work_ids"], document["direction"])
