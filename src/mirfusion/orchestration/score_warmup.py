"""Pré-cálculo de pares únicos por processos, separado dos algoritmos MIR."""

from concurrent.futures import ProcessPoolExecutor
import logging
import multiprocessing
from collections.abc import Sequence

from mirfusion.domain.models import RetrievalFold
from mirfusion.experiments.scores import ScoreBranch


_branches: Sequence[ScoreBranch] = ()


def _initialize(branches: Sequence[ScoreBranch]) -> None:
    global _branches
    _branches = branches


def _compute(task: tuple[int, str, str]) -> None:
    index, query, candidate = task
    branch = _branches[index]
    branch.matcher.score(branch.artifacts[query], branch.artifacts[candidate])


def warm_score_cache(branches: Sequence[ScoreBranch], folds: Sequence[RetrievalFold], workers: int) -> dict:
    if type(workers) is not int or workers < 1:
        raise ValueError("workers deve ser inteiro positivo.")
    pairs = sorted({(query, candidate) for fold in folds for split in ("train", "test")
                    for query in getattr(fold, split).track_ids
                    for candidate in getattr(fold, split).track_ids if query != candidate})
    tasks = [(index, query, candidate) for index, branch in enumerate(branches) for query, candidate in pairs
             if not branch.matcher.path_for(query, candidate).exists()]
    logging.info("score_warmup_started pairs=%d missing=%d workers=%d", len(pairs) * len(branches), len(tasks), workers)
    if workers == 1:
        _initialize(branches)
        for count, task in enumerate(tasks, 1):
            _compute(task)
            if count % 100 == 0:
                logging.info("score_warmup_progress completed=%d total=%d", count, len(tasks))
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_initialize, initargs=(branches,)) as pool:
            for count, _ in enumerate(pool.map(_compute, tasks, chunksize=4), 1):
                if count % 100 == 0:
                    logging.info("score_warmup_progress completed=%d total=%d", count, len(tasks))
    return {"unique_directed_pairs_per_branch": len(pairs), "new_scores": len(tasks), "workers": workers}
