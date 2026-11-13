"""Consolida benchmarks de recursos em CSV, LaTeX, Markdown e figuras."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np

from mirfusion.storage.ablation_repository import _save_latex


LABELS = {"mfcc_ssm": "MFCC-SSM", "beat_chroma": "Chroma temporal", "neural": "MOVE"}
COLORS = {"mfcc_ssm": "#4C78A8", "beat_chroma": "#F58518", "neural": "#54A24B"}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_table(output: Path, name: str, rows: list[dict]) -> None:
    with (output / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _save_latex(output / f"{name}.tex", rows)


def referenced_cache_bytes(root: Path, branch: str) -> int:
    specs = {
        "mfcc_ssm": (root / "results/mfcc-ssm-tralie2015-2026-11-04-resume/representation_manifest.json",
                     root / "artifacts/mfcc_ssm/representations"),
        "beat_chroma": (root / "results/chroma-alignment-full-2026-11-04/representation_manifest.json",
                        root / "artifacts/chroma_alignment/representations"),
        "neural": (root / "results/covers80-move-full-2026-11-12/representation_manifest.json",
                   root / "artifacts/experiment-representations"),
    }
    manifest_path, cache = specs[branch]
    manifest = read(manifest_path)
    keys = ([row["cache_key"] for row in manifest["tracks"]] if branch != "neural"
            else [row["cache_key"] for row in manifest["neural"].values()])
    return sum(file.stat().st_size for key in keys for file in (cache / key).rglob("*") if file.is_file())


def markdown_table(rows: list[dict], columns: list[tuple[str, str]], decimals: dict[str, int]) -> list[str]:
    lines = ["| " + " | ".join(label for _, label in columns) + " |",
             "|" + "|".join("---:" if key in decimals else "---" for key, _ in columns) + "|"]
    for row in rows:
        values = []
        for key, _ in columns:
            value = row[key]
            values.append(f"{value:.{decimals[key]}f}" if key in decimals else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def main(raw: Path, output: Path, hardware: str) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    raw_output = output / "raw"
    raw_output.mkdir()
    for path in raw.glob("*.json"):
        shutil.copy2(path, raw_output / path.name)
    root = Path(__file__).resolve().parents[1]
    branches = tuple(LABELS)
    extraction, matching = {}, {}
    extraction_rows, matching_rows, storage_rows = [], [], []
    for branch in branches:
        extraction[branch] = read(raw / f"extract_{branch}.json")
        matching[branch] = read(raw / f"match_{branch}.json")
        ex = extraction[branch]
        result = ex["result"]
        warm_passes = result["passes"][1:]
        warm_extract = statistics.mean(row["extract_seconds"] for row in warm_passes)
        warm_rtf = statistics.mean(result["real_time_factor_by_pass"][1:])
        warm_tracks = [row["extract_seconds"] for row in result["tracks"] if row["pass"] > 0]
        extraction_rows.append({
            "representation": LABELS[branch], "tracks": ex["track_count"], "passes": ex["passes"],
            "audio_seconds_per_pass": result["audio_seconds_per_pass"],
            "first_pass_seconds": result["passes"][0]["extract_seconds"],
            "warm_pass_mean_seconds": warm_extract, "warm_rtf": warm_rtf,
            "warm_median_seconds_per_track": statistics.median(warm_tracks),
            "warm_p95_seconds_per_track": float(np.quantile(warm_tracks, .95)),
            "peak_rss_mib": ex["peak_rss_bytes"] / 2**20,
            "artifact_mib_six_tracks": result["artifact_bytes_per_pass"] / 2**20,
        })
        ma = matching[branch]
        mr = ma["result"]
        warm_match_passes = mr["passes"][1:]
        warm_scores = [row["seconds"] for row in mr["scores"] if row["pass"] > 0]
        warm_match_seconds = statistics.mean(row["wall_seconds"] for row in warm_match_passes)
        matching_rows.append({
            "representation": LABELS[branch], "pairs_per_pass": mr["pairs_per_pass"], "passes": ma["passes"],
            "first_pass_seconds": mr["passes"][0]["wall_seconds"],
            "warm_pass_mean_seconds": warm_match_seconds,
            "warm_pairs_per_second": mr["pairs_per_pass"] / warm_match_seconds,
            "warm_median_ms_per_pair": statistics.median(warm_scores) * 1000,
            "warm_p95_ms_per_pair": float(np.quantile(warm_scores, .95)) * 1000,
            "median_cache_load_ms_per_track": mr["cache_load_seconds"]["median"] * 1000,
            "peak_rss_mib": ma["peak_rss_bytes"] / 2**20,
        })
        actual = referenced_cache_bytes(root, branch)
        projected = result["artifact_bytes_per_pass"] / ex["track_count"] * 160
        storage_rows.append({"representation": LABELS[branch],
                             "sample_artifact_mib_per_track": result["artifact_bytes_per_pass"] / ex["track_count"] / 2**20,
                             "projected_160_tracks_mib": projected / 2**20,
                             "actual_160_track_cache_mib": actual / 2**20})

    ablation = read(raw / "ablation.json")
    pipeline_rows = [{"stage": "Ablação final completa", "conditions": 15, "outer_folds": 5,
                      "wall_seconds": ablation["wall_seconds"],
                      "user_cpu_seconds": ablation["user_cpu_seconds"],
                      "system_cpu_seconds": ablation["system_cpu_seconds"],
                      "peak_rss_mib": ablation["peak_rss_bytes"] / 2**20,
                      "output_mib": ablation["output_bytes"] / 2**20}]
    save_table(output, "extraction_resources", extraction_rows)
    save_table(output, "matching_resources", matching_rows)
    save_table(output, "artifact_storage", storage_rows)
    save_table(output, "pipeline_resources", pipeline_rows)

    names = [LABELS[branch] for branch in branches]
    colors = [COLORS[branch] for branch in branches]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    axes[0, 0].bar(names, [row["warm_rtf"] for row in extraction_rows], color=colors)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Fator de tempo real (menor é melhor)")
    axes[0, 0].set_title("Extração aquecida")
    axes[0, 1].bar(names, [row["warm_median_ms_per_pair"] for row in matching_rows], color=colors)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylabel("ms por par (mediana)")
    axes[0, 1].set_title("Matching aquecido")
    x = np.arange(len(names)); width = .36
    axes[1, 0].bar(x - width/2, [row["peak_rss_mib"] for row in extraction_rows], width,
                   label="Extração", color="#72B7B2")
    axes[1, 0].bar(x + width/2, [row["peak_rss_mib"] for row in matching_rows], width,
                   label="Matching", color="#E45756")
    axes[1, 0].set_xticks(x, names)
    axes[1, 0].set_ylabel("Pico de RSS (MiB)")
    axes[1, 0].set_title("Memória do processo")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].bar(names, [row["actual_160_track_cache_mib"] for row in storage_rows], color=colors)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylabel("Cache das 160 faixas (MiB)")
    axes[1, 1].set_title("Armazenamento persistente")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.25)
    figure.suptitle("Custo computacional das representações no Covers80", fontsize=15)
    figure.savefig(output / "resource_benchmark.png", dpi=180)
    figure.savefig(output / "resource_benchmark.pdf")
    plt.close(figure)

    ex_columns = [("representation", "Representação"), ("first_pass_seconds", "1ª passagem (s)"),
                  ("warm_pass_mean_seconds", "Aquecida (s)"), ("warm_rtf", "RTF aquecido"),
                  ("warm_median_seconds_per_track", "Mediana/faixa (s)"), ("peak_rss_mib", "Pico RSS (MiB)")]
    ma_columns = [("representation", "Representação"), ("warm_median_ms_per_pair", "Mediana/par (ms)"),
                  ("warm_p95_ms_per_pair", "P95/par (ms)"), ("warm_pairs_per_second", "Pares/s"),
                  ("median_cache_load_ms_per_track", "Cache/faixa (ms)"), ("peak_rss_mib", "Pico RSS (MiB)")]
    st_columns = [("representation", "Representação"), ("sample_artifact_mib_per_track", "MiB/faixa"),
                  ("actual_160_track_cache_mib", "Cache 160 faixas (MiB)")]
    lines = ["# Benchmark de tempo e recursos", "", f"Hardware: **{hardware}**. Execuções em CPU, "
             "com limites de um thread para BLAS/OpenMP/Accelerate.", "",
             "A amostra contém as duas gravações de três obras selecionadas pelos quantis 10%, 50% e 90% "
             "da duração média: 6 faixas e 1.523,556 segundos de áudio por passagem. Cada extração e "
             "matching foi repetido três vezes no mesmo processo; a primeira passagem é reportada separadamente "
             "das duas passagens aquecidas.", "", "![Resumo do benchmark](resource_benchmark.png)", "",
             "## Extração", ""]
    lines += markdown_table(extraction_rows, ex_columns, {key: 4 if key == "warm_rtf" else 2 for key, _ in ex_columns if key != "representation"})
    lines += ["", "O RTF é tempo de processamento dividido pela duração do áudio. Todos os valores ficaram "
              "abaixo de 1, portanto mais rápidos que tempo real. O MFCC-SSM foi substancialmente mais lento e "
              "ficou mais lento nas passagens sucessivas, comportamento compatível com pressão térmica em um "
              "MacBook Air sem ventoinha. Isso deve ser tratado como medição desta máquina, não constante universal.", "",
              "Arquivos: [CSV](extraction_resources.csv) e [LaTeX](extraction_resources.tex).", "",
              "## Matching e leitura do cache", ""]
    lines += markdown_table(matching_rows, ma_columns, {key: 3 for key, _ in ma_columns if key != "representation"})
    lines += ["", "O matching do MOVE opera sobre vetores fixos de 16.000 dimensões e foi ordens de grandeza "
              "mais rápido que os alinhamentos temporais. Os valores de cache medem a leitura de um artefato já "
              "persistido; não incluem extração.", "", "Arquivos: [CSV](matching_resources.csv) e "
              "[LaTeX](matching_resources.tex).", "", "## Armazenamento", ""]
    lines += markdown_table(storage_rows, st_columns, {key: 2 for key, _ in st_columns if key != "representation"})
    lines += ["", "O valor por faixa vem da amostra; o cache de 160 faixas é a soma exata dos artefatos "
              "referenciados pelos manifestos finais.", "", "Arquivos: [CSV](artifact_storage.csv) e "
              "[LaTeX](artifact_storage.tex).", "", "## Ablação completa", "",
              f"As 15 condições, cinco folds externos e seleções internas foram reexecutadas em "
              f"**{ablation['wall_seconds']:.2f} s**, com pico de **{ablation['peak_rss_bytes']/2**20:.2f} MiB** "
              f"e **{ablation['output_bytes']/2**20:.2f} MiB** de saída. A cópia temporária dessa medição foi removida.", "",
              "Arquivos: [CSV](pipeline_resources.csv) e [LaTeX](pipeline_resources.tex).", "",
              "## Limitações", "", "- Uma única máquina e uma amostra determinística de seis faixas.",
              "- As repetições compartilham caches do sistema operacional e o mesmo processo.",
              "- Pico de RSS inclui runtime Python e bibliotecas nativas; não é apenas o array da representação.",
              "- Matching cresce com o número de pares; alinhamentos temporais também dependem da duração.",
              "- Tempos não devem ser extrapolados linearmente para outro hardware ou dataset.", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps({"hardware": hardware,
        "selection": extraction["mfcc_ssm"]["selected_works"],
        "source_files": sorted(path.name for path in raw.glob("*.json"))}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hardware", default="Apple M1, 8 núcleos (4 desempenho + 4 eficiência), 8 GB RAM")
    args = parser.parse_args()
    main(args.raw.resolve(), args.output.resolve(), args.hardware)
