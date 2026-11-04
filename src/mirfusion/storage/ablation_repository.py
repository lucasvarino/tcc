"""Exportações consolidadas de estudos de ablação, sem seleção pelo teste."""

import csv
import json
from pathlib import Path
from typing import Any

from mirfusion.orchestration.checkpoints import save_json


class FilesystemAblationReportRepository:
    def save_plan(self, directory: Path, plan: dict[str, Any]) -> None:
        save_json(directory / "plan.json", plan)

    def save_condition(self, directory: Path, condition: dict[str, Any]) -> None:
        save_json(directory / "condition.json", condition)

    def save_summary(self, directory: Path, summaries: list[dict], folds: list[dict], queries: list[dict]) -> None:
        save_json(directory / "summary.json", {"status": "completed", "conditions": summaries,
            "interpretation": "Predeclared combinations; descriptive comparisons, no condition selected using test metrics."})
        for filename, rows in (("summary.csv", summaries), ("fold_metrics.csv", folds), ("query_metrics.csv", queries)):
            rows = [{**{key: value for key, value in row.items() if key != "metrics"}, **row.get("metrics", {})} for row in rows]
            exported = [{key: (json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value)
                         for key, value in row.items()} for row in rows]
            with (directory / filename).open("x", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(exported[0]))
                writer.writeheader()
                writer.writerows(exported)
        metric_names = list(summaries[0]["metrics"])
        lines = ["# Estudo de ablação", "",
                 "Condições declaradas antes da execução, com os mesmos folds, queries e galerias. "
                 "Baselines individuais usam scores brutos e sua direção original. "
                 "Normalizadores e fusões são ajustados apenas no treino apropriado.", "",
                 "| Condição | Representações | Estratégia | " + " | ".join(metric_names) + " |",
                 "|---|---|---|" + "---:|" * len(metric_names)]
        for row in summaries:
            label = " + ".join(row["branches"]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {row['condition_id']} | {label} | {row['strategy']} | "
                         + " | ".join(f"{row['metrics'][name]:.6f}" for name in metric_names) + " |")
        lines += ["", "`summary.csv` contém parâmetros, contagem de queries e métricas globais; "
                  "`fold_metrics.csv` e `query_metrics.csv` preservam os resultados detalhados. "
                  "O plano e os modelos por fold permitem reconstruir cada condição.", "",
                  "O maior resultado observado é descritivo. Esta execução não seleciona combinações no teste, "
                  "não corrige comparações múltiplas nem elimina exposição prévia ao dataset."]
        (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
