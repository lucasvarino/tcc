"""Exporta tabelas e comparação pareada por obra de uma execução concluída."""

import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path

import numpy as np


NAMES = {"mfcc": "MFCC", "chroma": "Chroma", "mfcc_ssm": "MFCC SSM", "beat_chroma": "Chroma temporal"}


def paired_by_work(first: list[dict], second: list[dict], metric: str, seed: int = 42) -> dict:
    lookup = {(q["fold_id"], q["query_id"]): q for q in second}
    if len(lookup) != len(second) or set(lookup) != {(q["fold_id"], q["query_id"]) for q in first}:
        raise ValueError("Comparação pareada requer as mesmas queries.")
    groups = defaultdict(list)
    for query in first:
        other = lookup[query["fold_id"], query["query_id"]]
        if query["work_id"] != other["work_id"]:
            raise ValueError("Obras divergentes na comparação pareada.")
        groups[query["work_id"]].append(query["metrics"][metric] - other["metrics"][metric])
    if len({len(values) for values in groups.values()}) != 1:
        raise ValueError("Este relatório exige igual número de queries por obra.")
    differences = np.array([np.mean(groups[work]) for work in sorted(groups)])
    rng = np.random.default_rng(seed)
    samples = differences[rng.integers(0, len(differences), size=(10000, len(differences)))].mean(axis=1)
    low, high = np.quantile(samples, [.025, .975])
    return {"metric": metric, "works": len(groups), "query_count": len(first), "delta": float(differences.mean()),
            "bootstrap_95_interval": [float(low), float(high)], "bootstrap_samples": 10000, "seed": seed,
            "work_wins": int(np.sum(differences > 0)), "work_losses": int(np.sum(differences < 0)),
            "work_ties": int(np.sum(differences == 0)), "unit": "work_id; both recordings resampled together",
            "interpretation": "Conditional on saved scores and folds; no refitting per bootstrap, no adjustment for multiple comparisons or prior development exposure."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    for name in ("summary.csv", "fold_metrics.csv", "paired_comparisons.json", "report.md", "comparison.html"):
        if (root / name).exists():
            parser.error(f"Artefato já existe: {name}")
    summary = json.loads((root / "summary.json").read_text())
    conditions = summary["conditions"]
    query_count = summary["tracks"]
    with (root / "summary.csv").open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(conditions[0]))
        writer.writeheader()
        for condition in conditions:
            writer.writerow({**condition, "branches": " + ".join(condition["branches"]),
                             "weights": json.dumps(condition["weights"], sort_keys=True)})
    baseline = json.loads((root / "baselines/metrics.json").read_text())
    fold_rows = []
    for condition in conditions:
        if condition["strategy"] == "single":
            report, branch = baseline, condition["branches"][0]
        else:
            report = json.loads((root / condition["result_directory"] / "evaluation/metrics.json").read_text())
            branch = "fusion:" + condition["strategy"]
        fold_rows.extend({"condition": condition["condition"], "fold_id": fold["fold_id"], "query_count": fold["query_count"],
                          **fold["metrics"]} for fold in report["folds"] if fold["branch"] == branch)
    with (root / "fold_metrics.csv").open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    primary = next(c for c in conditions if c["strategy"] == "mean" and c["branches"] == ["mfcc_ssm", "beat_chroma"])
    primary_report = json.loads((root / primary["result_directory"] / "evaluation/metrics.json").read_text())
    primary_queries = [q for q in primary_report["queries"] if q["branch"] == "fusion:mean"]
    comparisons = [{"fusion": primary["condition"], "baseline": branch,
                    **paired_by_work(primary_queries, [q for q in baseline["queries"] if q["branch"] == branch], metric)}
                   for branch in ("mfcc_ssm", "beat_chroma") for metric in ("recall_at_1", "ap")]
    (root / "paired_comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    lines = [f"# Experimento de combinações — {summary['works']} obras", "",
        f"Áudio completo de {query_count} gravações, {summary['folds']} folds agrupados por obra, seed 42. "
        f"Cada condição avalia as mesmas {query_count} queries, com {summary['gallery_size']} candidatos por query e sem self-match.", "",
        "MFCC e Chroma: média temporal + cosseno. MFCC SSM: autossimilaridade + alinhamento local. "
        "Chroma temporal: blocos por batida + OTI + alinhamento local. Os métodos diferem tanto em representação quanto em matching.", "",
        "Normalização standard ajustada somente no treino de cada fold. Plano mantido do teste anterior: quatro baselines, "
        "11 médias e 28 ponderações predefinidas (70% para uma branch, 30% repartidos entre as demais). Nenhum peso foi escolhido usando os resultados desta execução.", ""]
    for strategy, title in (("single", "Baselines"), ("mean", "Fusão por média"), ("weighted_mean", "Ponderações predefinidas")):
        lines += ["## " + title, "", "| Representações | Pesos | Top-1 | MAP/MRR | Recall@5 | Recall@10 |",
                  "|---|---|---:|---:|---:|---:|"]
        for condition in conditions:
            if condition["strategy"] != strategy:
                continue
            label = " + ".join(NAMES[name] for name in condition["branches"])
            weights = ", ".join(f"{NAMES[key]}={value:.2f}" for key, value in (condition["weights"] or {}).items()) or "—"
            lines.append(f"| {label} | {weights} | {round(condition['recall_at_1'] * query_count)}/{query_count} "
                         f"({condition['recall_at_1']:.2%}) | {condition['map']:.6f} | {condition['recall_at_5']:.2%} | {condition['recall_at_10']:.2%} |")
        lines.append("")
    lines += ["## Comparação pareada por obra", "",
              "Contraste fixo: média MFCC SSM + Chroma temporal contra cada componente. Bootstrap de 10.000 reamostragens "
              "por obra, mantendo juntas as duas gravações. Intervalos condicionados aos scores e folds salvos, sem reajustar "
              "modelos em cada reamostragem; não incluem toda a variabilidade do procedimento de treinamento.", ""]
    for comparison in comparisons:
        low, high = comparison["bootstrap_95_interval"]
        lines.append(f"- Contra {NAMES[comparison['baseline']]}, {comparison['metric']}: "
                     f"delta {comparison['delta']:+.4f}; intervalo bootstrap 95% [{low:+.4f}, {high:+.4f}].")
    lines += ["", "## Limites e verificações", "",
              "O teste completo usa todas as obras, mas cada galeria contém somente as faixas do fold de teste. "
              "Não equivale ao protocolo entre listas 80×80 nem a comparar cada query com todas as outras 159 gravações.", "",
              "MAP e MRR coincidem porque existe uma outra versão relevante por query. O maior resultado entre 43 condições "
              "é descritivo: não estabelece pesos ótimos, significância após seleção ou generalização. Houve desenvolvimento "
              "prévio no Covers80 e inspeção do subconjunto de 20 obras; esta avaliação não é um teste inteiramente novo.", "",
              "Consultar independent_validation.json para a auditoria por fórmula independente de scores, modelos por fold, "
              "rankings e métricas. summary.csv contém todas as condições e fold_metrics.csv os resultados por fold."]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    groups = [("Branches isoladas", [c for c in conditions if c["strategy"] == "single"]),
              ("Média de duas branches", [c for c in conditions if c["strategy"] == "mean" and len(c["branches"]) == 2]),
              ("Média de três ou quatro branches", [c for c in conditions if c["strategy"] == "mean" and len(c["branches"]) > 2])]
    rows = []
    for title, items in groups:
        rows.append(f'<div class="group">{title}</div>')
        for condition in items:
            label = html.escape(" + ".join(NAMES[name] for name in condition["branches"]))
            percentage = condition["recall_at_1"] * 100
            rows.append(f'<div class="row"><div class="label">{label}</div><div class="track"><div class="bar" '
                        f'style="width:{percentage}%;background:var(--chart-{2 if condition["strategy"] == "single" else 1})"></div></div>'
                        f'<div class="value">{percentage:.2f}%</div></div>')
    document = '<!doctype html><html lang="pt-BR"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>' \
        'html,body{margin:0;background:transparent;color:var(--foreground);font:14px var(--font-sans)}figure{margin:0}figcaption{font-weight:500;margin-bottom:8px}' \
        '.context{color:var(--muted-foreground);font-size:12px}.group{margin:18px 0 10px;font-size:13px;font-weight:500}' \
        '.row{display:grid;grid-template-columns:minmax(130px,1fr) minmax(90px,1.1fr) 65px;gap:10px;align-items:center;margin:9px 0;min-height:28px}' \
        '.label,.value{font-size:12px}.value{text-align:right;font-variant-numeric:tabular-nums}.track,.bar{height:12px}.track{background:var(--muted)}' \
        '@media(max-width:420px){.row{grid-template-columns:minmax(105px,1fr) minmax(75px,1fr) 58px;gap:6px}.label{font-size:11px}}</style></head><body>' \
        f'<figure aria-label="Recall no primeiro resultado para baselines e todas as médias"><figcaption>Recall@1 · Covers80</figcaption><div class="context">' \
        f'{summary["works"]} obras · {query_count} queries · {summary["folds"]} folds · {summary["gallery_size"]} candidatos por query</div>' \
        + ''.join(rows) + '</figure></body></html>'
    (root / "comparison.html").write_text(document, encoding="utf-8")
    print(root / "report.md")


if __name__ == "__main__":
    main()
