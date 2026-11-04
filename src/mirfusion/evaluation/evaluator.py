"""Avaliação macro por query, separada por branch e partição."""

from collections import defaultdict
from collections.abc import Sequence
from statistics import fmean

from mirfusion.domain.models.evaluation import EvaluationReport, MetricSummary, QueryEvaluation
from mirfusion.domain.models.ranking import QueryRanking

from .metrics import retrieval_metrics


class RetrievalEvaluator:
    def __init__(self, metrics: Sequence[str] | None = None) -> None:
        names = {"map": "ap", "mrr": "rr", **{f"recall_at_{k}": f"recall_at_{k}" for k in (1, 5, 10)}}
        requested = tuple(names) if metrics is None else tuple(metrics)
        if not requested or len(set(requested)) != len(requested) or any(m not in names for m in requested):
            raise ValueError("Métricas disponíveis: map, mrr, recall_at_1, recall_at_5, recall_at_10.")
        self.query_metric_names = tuple(names[m] for m in requested)

    def evaluate(self, rankings: Sequence[QueryRanking]) -> EvaluationReport:
        rankings = tuple(rankings)
        if not rankings:
            raise ValueError("Forneça ao menos um ranking.")
        experiment_id = rankings[0].experiment_id
        queries = []
        seen = set()
        galleries = {}
        semantics = {}
        for original in rankings:
            ranking = QueryRanking(original.experiment_id, original.records)
            record = ranking.records[0]
            score = record.score
            key = (record.fold_id, record.split, record.branch, score.query_id)
            if ranking.experiment_id != experiment_id or key in seen:
                raise ValueError("Experimentos misturados ou query duplicada na mesma branch/fold/split.")
            seen.add(key)
            gallery_key = (record.fold_id, record.split, score.query_id)
            gallery = (record.query_work_id, frozenset((r.score.candidate_id, r.candidate_work_id) for r in ranking.records))
            if gallery_key in galleries and galleries[gallery_key] != gallery:
                raise ValueError("Branches devem usar as mesmas galerias e obras.")
            galleries[gallery_key] = gallery
            signature = (score.representation, score.matcher, score.higher_is_better)
            if record.branch in semantics and semantics[record.branch] != signature:
                raise ValueError("Semântica inconsistente na branch.")
            semantics[record.branch] = signature
            labels = [r.label for r in ranking.records]
            queries.append(QueryEvaluation(record.fold_id, record.split, record.branch, score.query_id,
                                           record.query_work_id, record.gallery_size, sum(labels),
                                           {name: value for name, value in retrieval_metrics(labels).items()
                                            if name in self.query_metric_names}))
        # Cada branch precisa avaliar o mesmo conjunto de queries/folds/partições.
        populations = defaultdict(set)
        for query in queries:
            populations[query.branch].add((query.fold_id, query.split, query.query_id))
        if any(population != next(iter(populations.values())) for population in populations.values()):
            raise ValueError("Branches devem avaliar as mesmas queries e folds.")
        queries.sort(key=lambda q: (q.fold_id, q.split, q.branch, q.query_id))
        by_fold, by_branch = defaultdict(list), defaultdict(list)
        for query in queries:
            by_fold[(query.branch, query.split, query.fold_id)].append(query)
            by_branch[(query.branch, query.split)].append(query)

        def summarize(branch, split, items, fold_id=None):
            names = {"ap": "map", "rr": "mrr"}
            metrics = {names.get(name, name): fmean(item.metrics[name] for item in items)
                       for name in items[0].metrics}
            return MetricSummary(branch, split, len(items), metrics, fold_id)

        return EvaluationReport(
            experiment_id, rankings, tuple(queries),
            tuple(summarize(branch, split, items, fold_id) for (branch, split, fold_id), items in sorted(by_fold.items())),
            tuple(summarize(branch, split, items) for (branch, split), items in sorted(by_branch.items())),
            {"evaluator": "retrieval", "evaluator_version": "1.0.0", "tie_break": "candidate_id_ascending",
             "aggregation": "macro_over_queries", "recall_definition": "relevant_in_top_k / total_relevant",
             "k_above_gallery": "use_all_candidates", "zero_relevant_policy": "reject",
             "branches": {name: {"representation": value[0], "matcher": value[1], "higher_is_better": value[2]}
                          for name, value in sorted(semantics.items())}},
        )
