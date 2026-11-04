"""Validação cruzada determinística, agrupada por obra, sem dependência sklearn."""

from collections.abc import Iterable
from collections import Counter

import numpy as np

from mirfusion.domain.models import Track
from mirfusion.domain.models.retrieval import RetrievalFold, RetrievalPartition


def grouped_kfold(tracks: Iterable[Track], n_splits: int = 5, seed: int = 42) -> tuple[RetrievalFold, ...]:
    """Distribui obras embaralhadas em folds com números de obras equilibrados.

    A ordem de entrada não influencia o resultado. Não balanceia o número de
    gravações quando as obras têm tamanhos diferentes. Singletons são rejeitados.
    """
    tracks = tuple(tracks)
    if type(n_splits) is not int or n_splits < 2:
        raise ValueError("n_splits deve ser inteiro >= 2.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed deve ser inteiro não negativo.")
    assignments = {}
    for track in tracks:
        if any(not isinstance(value, str) or not value.strip() for value in (track.track_id, track.work_id)):
            raise ValueError("track_id e work_id devem ser strings não vazias.")
        if track.track_id in assignments:
            raise ValueError(f"track_id duplicado: {track.track_id}")
        assignments[track.track_id] = track.work_id
    works = sorted(set(assignments.values()))
    if n_splits > len(works):
        raise ValueError("n_splits não pode exceder o número de obras.")
    if any(count < 2 for count in Counter(assignments.values()).values()):
        raise ValueError("Cada obra precisa de pelo menos duas gravações.")
    shuffled = np.random.default_rng(seed).permutation(works)
    folds = []
    for fold_id, test_works in enumerate(np.array_split(shuffled, n_splits)):
        test_works = set(test_works)
        train = tuple(sorted(item for item, work in assignments.items() if work not in test_works))
        test = tuple(sorted(item for item, work in assignments.items() if work in test_works))
        folds.append(RetrievalFold(fold_id, seed, assignments, RetrievalPartition(train), RetrievalPartition(test)))
    return tuple(folds)
