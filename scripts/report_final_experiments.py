"""Consolida experimentos finais, estatística pareada e tabelas LaTeX."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.stats import wilcoxon

from mirfusion.storage.ablation_repository import _save_latex


LABELS = {"mfcc_ssm": "MFCC-SSM", "beat_chroma": "Chroma temporal", "neural": "MOVE",
          "mfcc_htk": "MFCC-HTK", "chroma_cens": "Chroma-CENS", "move": "MOVE"}


def write_csv_tex(output: Path, name: str, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Tabela vazia: {name}")
    with (output / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _save_latex(output / f"{name}.tex", rows)


def condition_rows(summary: dict) -> list[dict]:
    return [{"condition_id": row["condition_id"],
             "representations": " + ".join(LABELS.get(name, name) for name in row["branches"]),
             "strategy": row["strategy"], "queries": row["query_count"],
             **{name: value for name, value in row["metrics"].items()}}
            for row in summary["conditions"]]


def read_query_metrics(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[row["condition_id"]][row["work_id"]].append({
                "ap": float(row["ap"]), "recall_at_1": float(row["recall_at_1"])})
    return {condition: {work: {metric: float(np.mean([row[metric] for row in rows]))
                               for metric in ("ap", "recall_at_1")}
                        for work, rows in works.items()}
            for condition, works in grouped.items()}


def paired_comparisons(summary: dict, queries: dict, *, samples: int = 20_000, seed: int = 42) -> list[dict]:
    all_branches = {"mfcc_ssm", "beat_chroma", "neural"}
    neural = next(row for row in summary["conditions"] if row["branches"] == ["neural"])
    targets = [row for row in summary["conditions"]
               if set(row["branches"]) == all_branches and row["strategy"] in
               ("mean", "weighted_mean", "logistic_regression")]
    if len(targets) != 3:
        raise ValueError("Esperadas três fusões completas para as comparações predefinidas.")
    result = []
    for index, target in enumerate(targets):
        works = sorted(queries[neural["condition_id"]])
        if works != sorted(queries[target["condition_id"]]):
            raise ValueError("Comparação pareada requer as mesmas obras.")
        row = {"comparison": f"{target['strategy']} (3 reps) - MOVE", "works": len(works),
               "primary": target["strategy"] == "logistic_regression"}
        rng = np.random.default_rng(seed + index)
        bootstrap = rng.integers(0, len(works), size=(samples, len(works)))
        p_values = []
        for metric, label in (("ap", "map"), ("recall_at_1", "recall_at_1")):
            differences = np.array([queries[target["condition_id"]][work][metric]
                                    - queries[neural["condition_id"]][work][metric] for work in works])
            replicates = differences[bootstrap].mean(axis=1)
            row[f"delta_{label}"] = float(differences.mean())
            row[f"ci95_low_{label}"], row[f"ci95_high_{label}"] = (
                float(value) for value in np.quantile(replicates, [.025, .975]))
            p = 1.0 if np.all(differences == 0) else float(wilcoxon(differences, zero_method="pratt").pvalue)
            row[f"wilcoxon_p_{label}"] = p
            p_values.append(p)
        result.append(row)
    # Holm separadamente para as três comparações de cada métrica.
    for label in ("map", "recall_at_1"):
        order = sorted(range(len(result)), key=lambda i: result[i][f"wilcoxon_p_{label}"])
        running = 0.0
        for rank, index in enumerate(order):
            adjusted = min(1.0, result[index][f"wilcoxon_p_{label}"] * (len(result) - rank))
            running = max(running, adjusted)
            result[index][f"holm_p_{label}"] = running
    return result


def datacos_rows(path: Path) -> list[dict]:
    conditions = json.loads(path.read_text())["conditions"]
    return [{"condition": name,
             "representations": " + ".join(LABELS.get(branch, branch) for branch in row["branches"]),
             "strategy": row["strategy"], "queries": row["query_count"], **row["metrics"]}
            for name, row in conditions.items()]


def main(covers80: Path, datacos: Path, reproduction: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((covers80 / "summary.json").read_text())
    covers_rows = condition_rows(summary)
    write_csv_tex(output, "covers80_conditions", covers_rows)
    with (covers80 / "fold_metrics.csv").open(newline="", encoding="utf-8") as stream:
        fold_rows = list(csv.DictReader(stream))
    write_csv_tex(output, "covers80_fold_metrics", fold_rows)
    queries = read_query_metrics(covers80 / "query_metrics.csv")
    comparisons = paired_comparisons(summary, queries)
    write_csv_tex(output, "covers80_paired_comparisons", comparisons)
    da_rows = datacos_rows(datacos / "summary.json")
    write_csv_tex(output, "datacos_conditions", da_rows)
    move = json.loads((reproduction / "metrics.json").read_text())
    reproduction_rows = [
        {"result": "Reprodução local", "queries": move["query_count"], "candidates": move["candidate_count"],
         "map": move["metrics"]["map"], "mr1": move["metrics"]["mr1"]},
        {"result": "Referência publicada", "queries": "--", "candidates": "--",
         "map": move["reference"]["map"], "mr1": move["reference"]["mr1"]}]
    write_csv_tex(output, "move_reproduction", reproduction_rows)
    gallery_sizes = [int(row["gallery_size"]) for row in csv.DictReader(
        (datacos / "query_metrics.csv").open(newline="", encoding="utf-8"))]
    protocol_rows = [
        {"experiment": "Covers80 final", "tracks": 160, "queries": 160,
         "gallery": "31 por fold", "relevant_per_query": 1, "outer_folds": 5},
        {"experiment": "Da-TACOS fusão", "tracks": 15000, "queries": 13000,
         "gallery": f"{min(gallery_sizes)}--{max(gallery_sizes)} por fold", "relevant_per_query": 12,
         "outer_folds": 5},
        {"experiment": "Da-TACOS reprodução MOVE", "tracks": 15000, "queries": 13000,
         "gallery": 14999, "relevant_per_query": 12, "outer_folds": "--"}]
    write_csv_tex(output, "protocols", protocol_rows)
    neural = next(row for row in covers_rows if row["representations"] == "MOVE")
    full = [row for row in covers_rows if row["representations"] == "MFCC-SSM + Chroma temporal + MOVE"]
    best = max(covers_rows, key=lambda row: row["map"])
    primary = next(row for row in comparisons if row["primary"])
    lines = ["# Relatório consolidado dos experimentos finais", "",
        "## Protocolo principal", "",
        "O Covers80 foi avaliado com cinco folds externos agrupados por obra. MFCC-SSM, Chroma temporal e MOVE "
        "usaram exatamente as mesmas queries e galerias. Normalizadores e modelos de fusão foram ajustados apenas "
        "no treino externo; a regressão logística selecionou C em validação interna agrupada.", "",
        "A comparação principal foi definida como regressão logística nas três representações versus MOVE isolado. "
        "Média e média ponderada são comparações secundárias. Os intervalos de 95% usam bootstrap pareado por obra "
        "e os p-valores de Wilcoxon das três comparações foram corrigidos por Holm.", "",
        "## Resultado principal", "",
        f"MOVE isolado: MAP {neural['map']:.6f}, Recall@1 {neural['recall_at_1']:.6f}. ",
        f"Melhor condição observada: {best['representations']} / {best['strategy']}, MAP {best['map']:.6f}. ",
        f"Regressão nas três representações versus MOVE: delta MAP {primary['delta_map']:+.6f} "
        f"(IC95% [{primary['ci95_low_map']:+.6f}, {primary['ci95_high_map']:+.6f}]), "
        f"p de Wilcoxon corrigido por Holm {primary['holm_p_map']:.6g}.", "",
        "## Evidência complementar", "",
        "O benchmark externo Da-TACOS com features crema oficiais reproduziu o MAP publicado do MOVE. O estudo "
        "complementar de fusão usa outro protocolo e resumos temporais das representações tradicionais; seus valores "
        "não são diretamente comparáveis aos do Covers80 nem ao benchmark global de 15.000 candidatos.", "",
        "## Tabelas", "",
        "Cada CSV deste diretório possui uma versão `.tex` homônima. Os arquivos LaTeX usam `booktabs` e "
        "`longtable` e podem ser incluídos diretamente com `\\input{caminho/arquivo.tex}`.", "",
        "## Auditoria", "",
        "Execute `scripts/audit_final_ablation.py` após gerar o relatório. O arquivo `audit.json` verifica "
        "métricas por query/fold, isolamento por obra, modelos, normalizadores, ordem das features e o hash "
        "dos scores de origem.", "",
        "## Limitações", "",
        "Covers80 é pequeno e foi usado durante o desenvolvimento das representações tradicionais. O frontend de "
        "áudio do MOVE é moderno e o áudio de origem é MP3 mono a 16 kHz; a execução não demonstra equivalência ao "
        "frontend histórico nem exclui sobreposição com o pré-treinamento do encoder."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"covers80_best": best,
        "covers80_full_fusions": full, "paired_comparisons": comparisons,
        "move_reproduction": reproduction_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("covers80", type=Path)
    parser.add_argument("--datacos", type=Path, default=Path("results/datacos-fusion-2026-11-05"))
    parser.add_argument("--reproduction", type=Path, default=Path("results/move-datacos-official-2026-11-04"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.covers80.resolve(), args.datacos.resolve(), args.reproduction.resolve(), args.output.resolve())
