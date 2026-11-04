"""Gera PNG de Recall@1 no formato do gráfico de combinações tradicionais.

Matplotlib é uma ferramenta de exportação opcional; não integra o runtime MIR.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

NAMES = {"mfcc": "MFCC", "chroma": "Chroma", "mfcc_ssm": "MFCC SSM", "beat_chroma": "Chroma temporal"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("results/combinations-full-2026-11-04/baselines/metrics.json"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads((args.directory / "summary.json").read_text())
    if summary["completed"] != summary["total"] or summary["total"] != 11:
        raise ValueError("São necessárias as 11 combinações concluídas.")
    baseline = json.loads(args.baseline.read_text())
    singles = {s["branch"]: s for s in baseline["summaries"]}
    groups = [("Branches isoladas", [(NAMES[name], singles[name]["metrics"]["recall_at_1"], "#23c4b3")
                                     for name in ("beat_chroma", "chroma", "mfcc", "mfcc_ssm")]),
              ("Regressão logística de duas branches", []), ("Regressão logística de três ou quatro branches", [])]
    for condition in summary["conditions"]:
        row = (" + ".join(NAMES[name] for name in condition["branches"]), condition["metrics"]["recall_at_1"], "#3468ed")
        groups[1 if len(condition["branches"]) == 2 else 2][1].append(row)
    fig = plt.figure(figsize=(17.28, 14.68), dpi=100, facecolor="#111111")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1728)
    ax.set_ylim(1468, 0)
    ax.axis("off")
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    font = FontProperties(fname=str(font_path)) if font_path.exists() else FontProperties(family="DejaVu Sans")
    def text(x: float, y: float, value: str, size: float = 15, color: str = "#eeeeee", align: str = "left") -> None:
        ax.text(x, y, value, fontsize=size, fontproperties=font, color=color, ha=align, va="center")
    text(48, 62, "Recall@1 · Covers80 · Regressão logística", 18)
    text(48, 102, "80 obras · 160 queries · 5 folds · 31 candidatos por query", 15, "#aaaaaa")
    y = 160
    for title, rows in groups:
        text(48, y, title, 16)
        y += 54
        for label, value, color in rows:
            text(48, y, label)
            ax.add_patch(Rectangle((772, y - 10), 778, 20, color="#222222", linewidth=0))
            ax.add_patch(Rectangle((772, y - 10), 778 * value, 20, color=color, linewidth=0))
            text(1680, y, f"{value:.2%}", align="right")
            y += 64
        y += 4
    text(48, 1340, "Normalização e ajuste no treino · C selecionado por MAP em 3 folds internos agrupados por obra", 12, "#aaaaaa")
    text(48, 1374, "Mesmas queries e galerias dos baselines · combinações descritivas; houve exploração prévia do Covers80", 12, "#aaaaaa")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
