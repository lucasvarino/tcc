"""Confere scores e métricas por fórmulas independentes do executor de fusão."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mirfusion.orchestration.checkpoints import file_hash, save_json


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit(root: Path) -> dict:
    summary = json.loads((root / "summary.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    score_columns = ["fold_id", "split", "branch", "query_id", "candidate_id", "raw_score", "higher_is_better", "label",
                     "query_work_id", "candidate_work_id", "gallery_size"]
    raw_rows = pq.read_table(root / "scores.parquet", columns=score_columns).to_pylist()
    raw = {(r["fold_id"], r["split"], r["branch"], r["query_id"], r["candidate_id"]): r for r in raw_rows}
    train = defaultdict(list)
    directions = {}
    for r in raw_rows:
        directions[r["branch"]] = 1 if r["higher_is_better"] else -1
        if r["split"] == "train":
            train[r["fold_id"], r["branch"]].append(r["raw_score"] * (1 if r["higher_is_better"] else -1))
    stats = {key: (float(np.mean(values)), float(np.std(values))) for key, values in train.items()}
    checked_scores, checked_queries, checked_models = 0, 0, 0
    expected_queries = {(fold["fold_id"], query): frozenset(candidate for candidate in fold["test"] if candidate != query)
                        for fold in plan["folds"] for query in fold["test"]}
    assignments = plan["folds"][0]["track_work_ids"]
    for condition in summary["conditions"]:
        directory = root / condition["result_directory"]
        evaluation = directory if condition["strategy"] == "single" else directory / "evaluation"
        report = json.loads((evaluation / "metrics.json").read_text())
        fused_test_scores = {}
        if condition["strategy"] == "single":
            branch = condition["branches"][0]
        else:
            branch = "fusion:" + condition["strategy"]
            metadata = json.loads((directory / "metadata.json").read_text())
            require(metadata["source_scores_sha256"] == file_hash(root / "scores.parquet"), "Origem da fusão diverge.")
            for fold in plan["folds"]:
                model = json.loads((directory / "models" / f"fold_{fold['fold_id']}.json").read_text())
                assignments = fold["track_work_ids"]
                train_works = {assignments[track] for track in fold["train"]}
                test_works = {assignments[track] for track in fold["test"]}
                require(not train_works & test_works, "Obras de treino/teste sobrepostas.")
                require(set(model["train_work_ids"]) == train_works and set(model["test_work_ids"]) == test_works,
                        "Modelo diverge das obras do fold.")
                require(model["fusion"]["feature_order"] == condition["branches"], "feature_order divergente.")
                require(model["random_seed"] == plan["seed"], "Seed divergente.")
                require(model["fusion"]["parameters"] == ({"weights": condition["weights"]} if condition["weights"] else {}),
                        "Pesos do modelo divergem do plano.")
                require(set(model["normalizers"]) == set(condition["branches"]), "Normalizadores divergentes.")
                for name, normalizer in model["normalizers"].items():
                    mean, std = stats[fold["fold_id"], name]
                    require(normalizer["method"] == "standard", "Método de normalização divergente.")
                    require(normalizer["direction"] == directions[name] and normalizer["constant"] == (std == 0),
                            "Direção ou neutralização de branch constante diverge.")
                    require(normalizer["training_count"] == len(train[fold["fold_id"], name]), "Contagem de treino divergente.")
                    require(math.isclose(normalizer["offset"], mean, rel_tol=1e-12, abs_tol=1e-12)
                            and math.isclose(normalizer["scale"], std, rel_tol=1e-12, abs_tol=1e-12),
                            "Parâmetros salvos não correspondem exclusivamente ao treino.")
                checked_models += 1
            for r in pq.read_table(directory / "scores.parquet", columns=score_columns).to_pylist():
                if r["branch"] != branch:
                    continue
                expected = 0.0
                for name in condition["branches"]:
                    original = raw[r["fold_id"], r["split"], name, r["query_id"], r["candidate_id"]]
                    mean, std = stats[r["fold_id"], name]
                    value = original["raw_score"] * (1 if original["higher_is_better"] else -1)
                    normalized = (value - mean) / std if std else 0.0
                    weight = condition["weights"][name] if condition["weights"] else 1 / len(condition["branches"])
                    expected += weight * normalized
                require(math.isclose(expected, r["raw_score"], abs_tol=1e-12, rel_tol=1e-12), "Score fundido diverge da fórmula.")
                if r["split"] == "test":
                    fused_test_scores[r["fold_id"], r["query_id"], r["candidate_id"]] = r["raw_score"]
                checked_scores += 1
        groups = defaultdict(list)
        for r in pq.read_table(evaluation / "rankings.parquet", columns=score_columns + ["rank"]).to_pylist():
            if r["branch"] == branch:
                groups[r["fold_id"], r["query_id"]].append(r)
        population = {key: frozenset(r["candidate_id"] for r in rows) for key, rows in groups.items()}
        require(expected_queries == population, "Queries ou galerias divergentes entre condições.")
        reported = {(q["fold_id"], q["query_id"]): q for q in report["queries"] if q["branch"] == branch}
        metrics = []
        metrics_by_fold = defaultdict(list)
        for key, rows in groups.items():
            require(len(rows) == summary["gallery_size"], "Galeria incompleta.")
            for row in rows:
                require(row["query_id"] != row["candidate_id"] and row["label"] == int(row["query_work_id"] == row["candidate_work_id"]),
                        "Self-match ou label divergente das obras.")
                require(row["query_work_id"] == assignments[row["query_id"]]
                        and row["candidate_work_id"] == assignments[row["candidate_id"]], "Obra diverge do protocolo.")
                if condition["strategy"] == "single":
                    original = raw[row["fold_id"], row["split"], branch, row["query_id"], row["candidate_id"]]
                    require(row["raw_score"] == original["raw_score"] and row["higher_is_better"] == original["higher_is_better"],
                            "Ranking baseline diverge do score bruto.")
                else:
                    require(row["higher_is_better"] is True
                            and row["raw_score"] == fused_test_scores[row["fold_id"], row["query_id"], row["candidate_id"]],
                            "Ranking fundido diverge da tabela de scores.")
            rows.sort(key=lambda r: (-r["raw_score"] if r["higher_is_better"] else r["raw_score"], r["candidate_id"]))
            require([r["rank"] for r in rows] == list(range(1, len(rows) + 1)), "Ranking diverge dos scores.")
            ranks = [i for i, r in enumerate(rows, 1) if r["label"]]
            require(bool(ranks), "Query sem relevante.")
            values = {"ap": sum(i / rank for i, rank in enumerate(ranks, 1)) / len(ranks), "rr": 1 / ranks[0]}
            values.update({f"recall_at_{k}": sum(rank <= k for rank in ranks) / len(ranks) for k in (1, 5, 10)})
            for name, value in values.items():
                require(math.isclose(value, reported[key]["metrics"][name], abs_tol=1e-12), "Métrica por query diverge.")
            metrics.append(values)
            metrics_by_fold[key[0]].append(values)
            checked_queries += 1
        for name in ("map", "mrr", "recall_at_1", "recall_at_5", "recall_at_10"):
            field = {"map": "ap", "mrr": "rr"}.get(name, name)
            require(math.isclose(condition[name], sum(v[field] for v in metrics) / len(metrics), abs_tol=1e-12), "Resumo diverge.")
        for fold in report["folds"]:
            if fold["branch"] != branch:
                continue
            values = metrics_by_fold[fold["fold_id"]]
            for name, value in fold["metrics"].items():
                field = {"map": "ap", "mrr": "rr"}.get(name, name)
                require(math.isclose(value, sum(q[field] for q in values) / len(values), abs_tol=1e-12), "Métrica por fold diverge.")
    return {"status": "passed", "conditions": len(summary["conditions"]), "fused_scores_checked": checked_scores,
            "fold_models_checked": checked_models, "train_test_works_disjoint": True,
            "query_rankings_checked": checked_queries, "same_queries_and_galleries": True,
            "normalization": "independent train-only population mean/std", "summary_sha256": file_hash(root / "summary.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="Novo arquivo para auditoria, sem sobrescrita.")
    args = parser.parse_args()
    output = args.output or args.directory / "independent_validation.json"
    if output.exists():
        parser.error("Arquivo de auditoria já existe; use --output com um novo caminho.")
    report = audit(args.directory)
    save_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
