"""Métricas para relevâncias binárias em uma galeria completa e ordenada."""

from collections.abc import Sequence
from numbers import Integral


def retrieval_metrics(relevance: Sequence[int], ks: Sequence[int] = (1, 5, 10)) -> dict[str, float]:
    labels = tuple(relevance)
    ks = tuple(ks)
    if not labels or any(not isinstance(label, Integral) or label not in (0, 1) for label in labels):
        raise ValueError("Forneça relevâncias binárias não vazias.")
    if any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("Os valores de k devem ser inteiros positivos e únicos.")
    positives = sum(labels)
    if not positives:
        raise ValueError("A query deve ter ao menos um relevante na galeria.")
    relevant_ranks = [rank for rank, label in enumerate(labels, 1) if label]
    return {
        "ap": sum(hit / rank for hit, rank in enumerate(relevant_ranks, 1)) / positives,
        "rr": 1.0 / relevant_ranks[0],
        **{f"recall_at_{k}": sum(labels[:k]) / positives for k in ks},
    }
