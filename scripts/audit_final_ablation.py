"""Audita o estudo final do Covers80 sem recalcular features ou fusões."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


METRICS = {
    "map": "ap",
    "mrr": "rr",
    "recall_at_1": "recall_at_1",
    "recall_at_5": "recall_at_5",
    "recall_at_10": "recall_at_10",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_close(actual: float, expected: float, label: str, errors: list[float]) -> None:
    difference = abs(actual - expected)
    errors.append(difference)
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(f"{label}: {actual} != {expected}")


def audit(study: Path) -> dict:
    summary = json.loads((study / "summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((study / "metadata.json").read_text(encoding="utf-8"))
    conditions = summary["conditions"]
    if metadata["status"] != "completed" or len(conditions) != 15:
        raise AssertionError("O estudo não contém as 15 condições concluídas.")

    query_rows = _read_csv(study / "query_metrics.csv")
    fold_rows = _read_csv(study / "fold_metrics.csv")
    queries_by_condition: dict[str, list[dict[str, str]]] = defaultdict(list)
    folds_by_condition: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in query_rows:
        queries_by_condition[row["condition_id"]].append(row)
    for row in fold_rows:
        folds_by_condition[row["condition_id"]].append(row)

    errors: list[float] = []
    reference_protocol = None
    reference_folds = None
    tested_works: set[str] = set()
    model_json_count = 0
    model_joblib_count = 0
    logistic_model_count = 0

    for condition in conditions:
        condition_id = condition["condition_id"]
        rows = queries_by_condition[condition_id]
        if len(rows) != 160 or len({row["query_id"] for row in rows}) != 160:
            raise AssertionError(f"{condition_id}: queries incompletas ou duplicadas.")
        if {int(row["gallery_size"]) for row in rows} != {31}:
            raise AssertionError(f"{condition_id}: galeria diferente de 31.")
        if {int(row["relevant_count"]) for row in rows} != {1}:
            raise AssertionError(f"{condition_id}: relevante por query diferente de 1.")
        if len({row["work_id"] for row in rows}) != 80:
            raise AssertionError(f"{condition_id}: não cobre exatamente 80 obras.")

        protocol = {(int(row["fold_id"]), row["query_id"], row["work_id"],
                     int(row["gallery_size"]), int(row["relevant_count"])) for row in rows}
        fold_protocol = {(int(row["fold_id"]), row["work_id"]) for row in rows}
        if reference_protocol is None:
            reference_protocol, reference_folds = protocol, fold_protocol
        elif protocol != reference_protocol or fold_protocol != reference_folds:
            raise AssertionError(f"{condition_id}: protocolo diverge das demais condições.")

        for metric, column in METRICS.items():
            actual = sum(float(row[column]) for row in rows) / len(rows)
            _assert_close(actual, float(condition["metrics"][metric]),
                          f"{condition_id}/{metric}", errors)

        per_fold = {int(row["fold_id"]): row for row in folds_by_condition[condition_id]}
        if set(per_fold) != set(range(5)):
            raise AssertionError(f"{condition_id}: folds externos incompletos.")
        for fold_id, aggregate in per_fold.items():
            selected = [row for row in rows if int(row["fold_id"]) == fold_id]
            if len(selected) != 32 or int(aggregate["query_count"]) != 32:
                raise AssertionError(f"{condition_id}/fold_{fold_id}: contagem inválida.")
            for metric, column in METRICS.items():
                actual = sum(float(row[column]) for row in selected) / len(selected)
                _assert_close(actual, float(aggregate[metric]),
                              f"{condition_id}/fold_{fold_id}/{metric}", errors)

        condition_directory = study / condition["result_directory"]
        saved_condition = json.loads((condition_directory / "condition.json").read_text(encoding="utf-8"))
        if saved_condition["branches"] != condition["branches"]:
            raise AssertionError(f"{condition_id}: feature_order do plano diverge do resumo.")

        if condition["strategy"] == "single":
            if (condition_directory / "models").exists():
                raise AssertionError(f"{condition_id}: baseline individual não deveria ter modelos.")
            continue

        model_paths = sorted((condition_directory / "models").glob("fold_*.json"))
        if len(model_paths) != 5:
            raise AssertionError(f"{condition_id}: esperados cinco modelos por fold.")
        model_json_count += len(model_paths)
        joblib_paths = list((condition_directory / "models").glob("fold_*.joblib"))
        expected_joblib = 5 if condition["strategy"] == "logistic_regression" else 0
        if len(joblib_paths) != expected_joblib:
            raise AssertionError(f"{condition_id}: quantidade incorreta de modelos joblib.")
        model_joblib_count += len(joblib_paths)

        for model_path in model_paths:
            state = json.loads(model_path.read_text(encoding="utf-8"))
            if state["fusion"]["feature_order"] != condition["branches"]:
                raise AssertionError(f"{model_path}: feature_order incorreta.")
            train_works, test_works = set(state["train_work_ids"]), set(state["test_work_ids"])
            if train_works & test_works or len(train_works) != 64 or len(test_works) != 16:
                raise AssertionError(f"{model_path}: vazamento ou tamanho incorreto no fold externo.")
            tested_works.update(test_works)
            if set(state["normalizers"]) != set(condition["branches"]):
                raise AssertionError(f"{model_path}: normalizadores incompatíveis.")
            if {item["training_count"] for item in state["normalizers"].values()} != {16256}:
                raise AssertionError(f"{model_path}: normalizador não foi ajustado no treino externo esperado.")
            if state["training_pair_count"] != 16256:
                raise AssertionError(f"{model_path}: número de pares de treino incorreto.")

            if condition["strategy"] == "logistic_regression":
                logistic_model_count += 1
                selection = state["selection"]
                if selection["n_splits"] != 3 or selection["selected_parameters"]["C"] not in {0.01, 0.1, 1.0, 10.0}:
                    raise AssertionError(f"{model_path}: seleção interna fora do protocolo.")
                if len(selection["trials"]) != 4:
                    raise AssertionError(f"{model_path}: grade interna incompleta.")
                for trial in selection["trials"]:
                    if len(trial["folds"]) != 3:
                        raise AssertionError(f"{model_path}: folds internos incompletos.")
                    for inner in trial["folds"]:
                        protocol = inner["protocol"]
                        work_ids = protocol["track_work_ids"]
                        inner_train = {work_ids[track] for track in protocol["train"]}
                        inner_test = {work_ids[track] for track in protocol["test"]}
                        if inner_train & inner_test:
                            raise AssertionError(f"{model_path}: vazamento no fold interno.")

    if len(tested_works) != 80:
        raise AssertionError("Os folds externos não cobrem as 80 obras.")
    if metadata["source_score_count"] != 258720:
        raise AssertionError("Contagem inesperada de scores de origem.")

    for filename in ("summary.tex", "fold_metrics.tex", "query_metrics.tex"):
        latex = (study / filename).read_text(encoding="utf-8")
        if latex.count("\\begin{longtable}") != 1 or latex.count("\\end{longtable}") != 1:
            raise AssertionError(f"{filename}: fragmento LaTeX inválido.")

    source_path = study.parent / "covers80-final-source-scores.parquet"
    source_hash = _sha256(source_path)
    expected_hash = metadata["source_manifest"]["source"]["sha256"]
    if source_hash != expected_hash:
        raise AssertionError("O Parquet de origem diverge do hash registrado.")

    return {
        "status": "passed",
        "study": str(study),
        "condition_count": len(conditions),
        "query_metric_rows": len(query_rows),
        "fold_metric_rows": len(fold_rows),
        "queries_per_condition": 160,
        "works": 80,
        "outer_folds": 5,
        "gallery_size": 31,
        "relevant_per_query": 1,
        "source_score_count": metadata["source_score_count"],
        "source_sha256": source_hash,
        "model_json_count": model_json_count,
        "model_joblib_count": model_joblib_count,
        "logistic_model_count": logistic_model_count,
        "max_metric_absolute_error": max(errors),
        "checks": [
            "global_and_fold_metrics_recomputed_from_query_rows",
            "identical_queries_folds_and_galleries_across_conditions",
            "outer_train_test_works_disjoint",
            "inner_logistic_selection_works_disjoint",
            "feature_order_and_normalizers_match_condition",
            "source_parquet_sha256_matches_manifest",
            "latex_fragments_present_and_balanced",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.study.resolve())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
